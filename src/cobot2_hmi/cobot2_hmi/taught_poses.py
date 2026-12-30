"""개발/테스트용 티칭 포즈(관절각·TCP·그리퍼 폭) 저장·불러오기·삭제 순수 Python 유틸."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence


HOME_JOINTS_DEG: tuple[float, float, float, float, float, float] = (0.0, 0.0, 90.0, 0.0, 90.0, 0.0)


@dataclass(frozen=True)
class TaughtPose:
    """저장된 단일 티칭 포즈 (`joints_deg` 6축 + `tcp_pose_mm` 6D ZYZ + 선택적 그리퍼 폭)."""

    name: str
    joints_deg: List[float]
    tcp_pose_mm: List[float]
    gripper_width_mm: Optional[float] = None


def default_taught_poses_path() -> Path:
    """XDG 설정 경로 기준 티칭 포즈 JSON 경로를 반환합니다(저장소 작업 트리 비오염)."""
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
    return base / "cobot2" / "taught_poses.json"


def _parse_pose_entry(name: str, raw: object) -> Optional[TaughtPose]:
    if not isinstance(raw, dict):
        return None
    j_raw = raw.get("joints_deg")
    p_raw = raw.get("tcp_pose_mm")
    if not isinstance(j_raw, list) or len(j_raw) != 6:
        return None
    if not isinstance(p_raw, list) or len(p_raw) != 6:
        return None
    try:
        joints = [round(float(v), 2) for v in j_raw]
        pose = [round(float(v), 2) for v in p_raw]
        gw_raw = raw.get("gripper_width_mm")
        gw = None if gw_raw is None else round(float(gw_raw), 1)
    except (TypeError, ValueError):
        return None
    return TaughtPose(name=name, joints_deg=joints, tcp_pose_mm=pose, gripper_width_mm=gw)


def load_taught_poses(path: Optional[Path] = None) -> Dict[str, TaughtPose]:
    """티칭 포즈 목록을 JSON 파일에서 읽습니다(없거나 손상 시 빈 딕셔너리 반환)."""
    target = Path(path) if path is not None else default_taught_poses_path()
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: Dict[str, TaughtPose] = {}
    for k, v in data.items():
        clean = str(k).strip()
        if not clean:
            continue
        parsed = _parse_pose_entry(clean, v)
        if parsed is not None:
            out[clean] = parsed
    return out


def _write_taught_poses(poses: Dict[str, TaughtPose], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: asdict(entry) for name, entry in poses.items()}
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)


def save_taught_pose(
    name: str,
    joints_deg: Sequence[float],
    tcp_pose_mm: Sequence[float],
    *,
    gripper_width_mm: Optional[float] = None,
    path: Optional[Path] = None,
) -> Dict[str, TaughtPose]:
    """이름으로 티칭 포즈를 저장(동일 이름 덮어쓰기)하고 갱신된 전체 목록을 반환합니다."""
    clean = str(name).strip()
    if not clean:
        raise ValueError("포즈 이름이 비어 있습니다.")
    if len(joints_deg) != 6 or len(tcp_pose_mm) != 6:
        raise ValueError("joints_deg와 tcp_pose_mm는 모두 길이 6이어야 합니다.")
    target = Path(path) if path is not None else default_taught_poses_path()
    poses = load_taught_poses(target)
    poses[clean] = TaughtPose(
        name=clean,
        joints_deg=[round(float(v), 2) for v in joints_deg],
        tcp_pose_mm=[round(float(v), 2) for v in tcp_pose_mm],
        gripper_width_mm=None if gripper_width_mm is None else round(float(gripper_width_mm), 1),
    )
    _write_taught_poses(poses, target)
    return poses


def delete_taught_pose(name: str, *, path: Optional[Path] = None) -> Dict[str, TaughtPose]:
    """지정한 이름의 티칭 포즈를 삭제하고 갱신된 전체 목록을 반환합니다."""
    clean = str(name).strip()
    target = Path(path) if path is not None else default_taught_poses_path()
    poses = load_taught_poses(target)
    if clean in poses:
        del poses[clean]
        _write_taught_poses(poses, target)
    return poses
