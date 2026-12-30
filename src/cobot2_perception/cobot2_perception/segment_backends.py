"""순수 Python 단발성 세그멘테이션 백엔드 전략 및 마스크-점군 역투영 모듈.

원칙:
  - `rclpy`를 전혀 import하지 않습니다.
  - 무거운 ML 라이브러리(`ultralytics`, `torch`)는 해당 백엔드를 생성할 때만 지연 import합니다.
  - `mock` 백엔드는 GPU 없는 환경 및 Cancel/Timeout/격리 회귀 테스트에 사용합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class SegmentRequest:
    """단발성 픽셀 기준 세그멘테이션 입력."""

    rgb_bgr: np.ndarray
    u: int
    v: int
    mode: str = "point_prompt"          # point_prompt | auto_mask_nearest
    class_hint: str = ""


@dataclass(frozen=True)
class SegmentOutput:
    """단발성 세그멘테이션 결과 (마스크: uint8 0/255)."""

    success: bool
    mask: np.ndarray
    label: str = "object"
    score: float = 0.0
    error_code: str = ""
    message: str = ""


class BaseSegmentBackend:
    """백엔드 공통 인터페이스."""

    def segment(
        self,
        req: SegmentRequest,
        *,
        is_canceled: Optional[Callable[[], bool]] = None,
    ) -> SegmentOutput:
        raise NotImplementedError

    def segment_all(
        self,
        rgb_bgr: np.ndarray,
        *,
        is_canceled: Optional[Callable[[], bool]] = None,
    ) -> List[np.ndarray]:
        """사진 전체를 나눈 조각들 (각각 uint8 0/255, 입력과 같은 크기)."""
        raise NotImplementedError(f"{type(self).__name__}는 전체 나누기를 지원하지 않습니다.")


class MockSegmentBackend(BaseSegmentBackend):
    """결정론적 테스트용 백엔드 (지연 시간 주입으로 Cancel/Timeout 경로 검증 가능)."""

    def __init__(self, *, radius_px: int = 24, delay_s: float = 0.0, label: str = "mock_object") -> None:
        self.radius_px = max(2, int(radius_px))
        self.delay_s = max(0.0, float(delay_s))
        self.label = str(label)

    def segment(
        self,
        req: SegmentRequest,
        *,
        is_canceled: Optional[Callable[[], bool]] = None,
    ) -> SegmentOutput:
        h, w = req.rgb_bgr.shape[:2]
        if self.delay_s > 0.0:
            deadline = time.monotonic() + self.delay_s
            while time.monotonic() < deadline:
                if is_canceled is not None and is_canceled():
                    return SegmentOutput(
                        success=False,
                        mask=np.zeros((h, w), dtype=np.uint8),
                        error_code="CANCELED",
                        message="요청 취소로 mock 세그멘테이션을 중단했습니다.",
                    )
                time.sleep(min(0.02, max(0.001, deadline - time.monotonic())))

        u = max(0, min(w - 1, int(req.u)))
        v = max(0, min(h - 1, int(req.v)))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (u, v), self.radius_px, 255, thickness=-1)
        return SegmentOutput(
            success=True,
            mask=mask,
            label=req.class_hint.strip() or self.label,
            score=0.95,
            message="mock segment ok",
        )

    def segment_all(
        self,
        rgb_bgr: np.ndarray,
        *,
        is_canceled: Optional[Callable[[], bool]] = None,
    ) -> List[np.ndarray]:
        h, w = rgb_bgr.shape[:2]
        points = ((w // 4, h // 2), (3 * w // 4, h // 2))
        outs = [self.segment(SegmentRequest(rgb_bgr, u, v), is_canceled=is_canceled) for u, v in points]
        return [o.mask for o in outs if o.success]


class Sam2SegmentBackend(BaseSegmentBackend):
    """Ultralytics SAM 2 백엔드 (`point_prompt` 단일 점 / `auto_mask_nearest` 자동 분할).

    GPU를 다른 프로그램(시선 추적 등)과 나눠 쓰도록 추론할 때만 모델을 GPU에 올리고, 끝나면 CPU로 내린다.
    """

    POINTS_BATCH = 16  # 전체 나누기에서 한 번에 처리할 점 수 (기본값 64는 최대 6.5 GB, 16은 약 2 GB)
    GPU_WAIT_S = 2.5   # GPU 메모리가 부족할 때 기다리는 최대 시간 (요청 측 remote_seg_timeout_s 4.0보다 짧게)

    def __init__(self, *, model_path: str = "sam2.1_s.pt", device: str = "cuda:0") -> None:
        import torch
        from ultralytics import SAM

        self._torch = torch
        self._model = SAM(str(model_path))
        batch = self.POINTS_BATCH

        class SmallBatchPredictor(self._model.task_map["segment"]["predictor"]):
            def generate(self, im, *args, **kwargs):
                kwargs.setdefault("points_batch_size", batch)
                return super().generate(im, *args, **kwargs)

        self._predictor_type = SmallBatchPredictor
        self._device = str(device)
        self._share_gpu = self._device.startswith("cuda") or self._device.isdigit()

    def _release_gpu(self) -> None:
        if self._model.predictor is not None:
            self._model.predictor.reset_image()
        self._model.model.to("cpu")
        self._torch.cuda.empty_cache()

    def _predict(self, image: np.ndarray, is_canceled: Optional[Callable[[], bool]], **prompt):
        prompt["predictor"] = self._predictor_type
        if not self._share_gpu:
            return self._model.predict(image, device=self._device, verbose=False, **prompt)
        device = f"cuda:{self._device}" if self._device.isdigit() else self._device
        deadline = time.monotonic() + self.GPU_WAIT_S
        while True:
            results = None
            try:
                self._model.model.to(device)
                results = [r.cpu() for r in self._model.predict(image, device=self._device, verbose=False, **prompt)]
            except self._torch.cuda.OutOfMemoryError:
                pass
            finally:
                self._release_gpu()
            if results is not None:
                return results
            if time.monotonic() > deadline or (is_canceled is not None and is_canceled()):
                raise RuntimeError("GPU 메모리 부족: 다른 프로그램이 GPU를 사용 중입니다.")
            time.sleep(0.25)

    def segment(
        self,
        req: SegmentRequest,
        *,
        is_canceled: Optional[Callable[[], bool]] = None,
    ) -> SegmentOutput:
        h, w = req.rgb_bgr.shape[:2]
        if is_canceled is not None and is_canceled():
            return SegmentOutput(
                success=False,
                mask=np.zeros((h, w), dtype=np.uint8),
                error_code="CANCELED",
                message="추론 시작 전 취소됨",
            )

        u = max(0, min(w - 1, int(req.u)))
        v = max(0, min(h - 1, int(req.v)))

        if req.mode == "auto_mask_nearest":
            results = self._predict(req.rgb_bgr, is_canceled)
        else:
            # 포인트 프롬프트(클릭 1점) 기본 모드: 전체 자동 분할보다 훨씬 빠름
            results = self._predict(req.rgb_bgr, is_canceled, points=[[u, v]], labels=[1])

        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            return SegmentOutput(
                success=False,
                mask=np.zeros((h, w), dtype=np.uint8),
                error_code="TARGET_NOT_FOUND",
                message="SAM 2에서 마스크를 찾지 못했습니다.",
            )

        masks_np = results[0].masks.data.detach().cpu().numpy()
        best_mask = None
        best_score = 0.0
        best_dist = float("inf")
        for m_raw in masks_np:
            m = (m_raw > 0.5).astype(np.uint8)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            area = int(m.sum())
            if area < 16:
                continue
            contains = m[v, u] > 0
            ys, xs = np.nonzero(m)
            dist = float(np.hypot(xs.mean() - u, ys.mean() - v))
            # (u, v)를 직접 포함하는 마스크를 최우선 선택하고, 없으면 중심 거리 최소 마스크 선택
            rank_dist = 0.0 if contains else (1e5 + dist)
            if rank_dist < best_dist or (rank_dist == best_dist and area > 0):
                best_dist = rank_dist
                best_mask = (m * 255).astype(np.uint8)
                best_score = 0.90 if contains else 0.70

        if best_mask is None:
            return SegmentOutput(
                success=False,
                mask=np.zeros((h, w), dtype=np.uint8),
                error_code="TARGET_NOT_FOUND",
                message="유효한 크기의 마스크가 없습니다.",
            )
        return SegmentOutput(
            success=True,
            mask=best_mask,
            label=req.class_hint.strip() or "object",
            score=best_score,
            message=f"SAM 2 {req.mode} 완료",
        )

    def segment_all(
        self,
        rgb_bgr: np.ndarray,
        *,
        is_canceled: Optional[Callable[[], bool]] = None,
    ) -> List[np.ndarray]:
        results = self._predict(rgb_bgr, is_canceled)
        if not results or results[0].masks is None:
            return []
        return [(m > 0.5).astype(np.uint8) * 255 for m in results[0].masks.data.numpy()]


class YoloeSegmentBackend(BaseSegmentBackend):
    """Ultralytics YOLOE 백엔드 (`point_prompt`/`auto_mask_nearest` 모두 클릭 최근접 인스턴스 선택)."""

    def __init__(self, *, model_path: str = "yoloe-11s-seg-pf.pt", device: str = "cuda:0", conf: float = 0.25) -> None:
        from ultralytics import YOLOE

        self._model = YOLOE(str(model_path))
        self._device = str(device)
        self._conf = float(conf)

    def segment(
        self,
        req: SegmentRequest,
        *,
        is_canceled: Optional[Callable[[], bool]] = None,
    ) -> SegmentOutput:
        h, w = req.rgb_bgr.shape[:2]
        if is_canceled is not None and is_canceled():
            return SegmentOutput(
                success=False,
                mask=np.zeros((h, w), dtype=np.uint8),
                error_code="CANCELED",
                message="추론 시작 전 취소됨",
            )
        u = max(0, min(w - 1, int(req.u)))
        v = max(0, min(h - 1, int(req.v)))

        if req.class_hint.strip():
            classes = [c.strip() for c in req.class_hint.split(",") if c.strip()]
            if classes and hasattr(self._model, "set_classes"):
                self._model.set_classes(classes, self._model.get_text_pe(classes))

        results = self._model.predict(req.rgb_bgr, device=self._device, conf=self._conf, verbose=False)
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            return SegmentOutput(
                success=False,
                mask=np.zeros((h, w), dtype=np.uint8),
                error_code="TARGET_NOT_FOUND",
                message="YOLOE에서 마스크를 찾지 못했습니다.",
            )

        res0 = results[0]
        masks_np = res0.masks.data.detach().cpu().numpy()
        boxes = res0.boxes
        names = getattr(res0, "names", {}) or {}

        best_idx = -1
        best_rank = float("inf")
        best_mask = None
        for idx, m_raw in enumerate(masks_np):
            m = (m_raw > 0.5).astype(np.uint8)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            if int(m.sum()) < 16:
                continue
            contains = m[v, u] > 0
            ys, xs = np.nonzero(m)
            dist = float(np.hypot(xs.mean() - u, ys.mean() - v))
            rank = dist if contains else (1e5 + dist)
            if rank < best_rank:
                best_rank = rank
                best_idx = idx
                best_mask = (m * 255).astype(np.uint8)

        if best_mask is None or best_idx < 0:
            return SegmentOutput(
                success=False,
                mask=np.zeros((h, w), dtype=np.uint8),
                error_code="TARGET_NOT_FOUND",
                message="클릭 위치 주변에 유효 마스크가 없습니다.",
            )
        cls_id = int(boxes.cls[best_idx].item()) if boxes is not None and len(boxes) > best_idx else -1
        score = float(boxes.conf[best_idx].item()) if boxes is not None and len(boxes) > best_idx else 0.5
        label = str(names.get(cls_id, req.class_hint.strip() or "object"))
        return SegmentOutput(success=True, mask=best_mask, label=label, score=score, message="YOLOE 완료")


def create_segment_backend(
    name: str,
    *,
    model_path: str = "",
    device: str = "cuda:0",
    conf: float = 0.25,
    mock_delay_s: float = 0.0,
) -> BaseSegmentBackend:
    """백엔드 이름으로 세그멘테이션 전략 인스턴스 생성."""
    key = str(name or "mock").strip().lower()
    if key == "mock":
        return MockSegmentBackend(delay_s=mock_delay_s)
    if key == "sam2":
        return Sam2SegmentBackend(model_path=model_path or "sam2.1_s.pt", device=device)
    if key == "yoloe":
        return YoloeSegmentBackend(model_path=model_path or "yoloe-11s-seg-pf.pt", device=device, conf=conf)
    raise ValueError(f"지원하지 않는 세그멘테이션 백엔드입니다: {name!r} (mock | sam2 | yoloe)")


def backproject_mask_to_cloud_xyz(
    mask_u8: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    *,
    erode_px: int = 2,
    min_depth_m: float = 0.12,
    max_depth_m: float = 3.5,
    max_points: int = 4096,
) -> np.ndarray:
    """이진 마스크와 정렬 깊이(m)를 카메라 optical frame 3D 점군 (N, 3) float32로 역투영."""
    if mask_u8.shape != depth_m.shape:
        mask_u8 = cv2.resize(mask_u8, (depth_m.shape[1], depth_m.shape[0]), interpolation=cv2.INTER_NEAREST)
    work = (mask_u8 > 0).astype(np.uint8)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        eroded = cv2.erode(work, k)
        if int(eroded.sum()) >= 16:
            work = eroded

    ys, xs = np.nonzero((work > 0) & np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m))
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    fx, fy, cx, cy = intrinsics
    z = depth_m[ys, xs].astype(np.float32)
    x = ((xs.astype(np.float32) - float(cx)) * z) / float(fx)
    y = ((ys.astype(np.float32) - float(cy)) * z) / float(fy)
    pts = np.stack([x, y, z], axis=1)
    if max_points > 0 and pts.shape[0] > max_points:
        step = max(1, pts.shape[0] // max_points)
        pts = pts[::step][:max_points]
    return pts.astype(np.float32, copy=False)
