"""시선 자료 폴더를 읽고 쓰는 곳. 사람과 이 자리의 스캔 자료는 저장소가 아니라 이 폴더에만 둔다.

폴더 구성: scans/ (스캔), results/ (사람별 보정과 확정 기록), models/, face_landmarker.task,
설정 파일(workspace.json, live_table_setup.npz, live_table_clutter.npz)은 폴더 바로 아래나 robot_scan/ 아래.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

GOOD = {"table": 0.9, "wall": 0.35}      # 스캔 사진이 테이블, 벽을 이만큼은 담아야 쓴다
GLASSES = {None: "", True: "+glasses", False: "-glasses"}


def default_folder() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "cobot2" / "gaze"


def fits(owner, who) -> bool:
    """owner의 보정을 who가 써도 되는지. 안경 여부를 적지 않은 것은 둘 다에 쓰고, 주인이 없으면 P01의 것이다."""
    owner = owner or "P01"
    return owner == who or owner == who[:3]


@dataclass
class Maps:
    """웹캠 위치와 테이블, 벽의 스캔 사진 (mm, base_link)."""

    session: str
    session_dir: Path
    T_base_webcam: np.ndarray
    hfov: float
    size: tuple
    table_z: float
    picture_box: tuple          # 테이블 사진이 담은 범위 x0, x1, y0, y1
    table_box: tuple            # 그중 테이블
    wall_x: Optional[float]
    wall_box: tuple             # y0, y1, z0, z1
    table_img: np.ndarray
    wall_img: Optional[np.ndarray]
    height: Optional[np.ndarray]
    px_mm: float
    old_webcam: bool            # 더 새로운 스캔에서 웹캠 위치를 찾지 못했다


class DataStore:
    def __init__(self, folder=""):
        self.root = Path(folder).expanduser() if folder else default_folder()
        if not self.root.is_dir():
            raise FileNotFoundError(f"시선 자료 폴더가 없습니다: {self.root}  (data_dir로 알려 주세요)")
        self.results = self.root / "results"
        self.calibrations = self.results / "gaze_table_test"

    def setting(self, name) -> Path:
        near = self.root / name
        return near if near.exists() else self.root / "robot_scan" / name

    # ------------------------------------------------------------ 사람 ---
    def user(self) -> str:
        """누가 보는지: P01, P01+glasses 같은 번호. 이름은 쓰지 않는다."""
        try:
            d = json.loads((self.results / "gaze_person.json").read_text())
        except (OSError, ValueError):
            d = {}
        return d.get("code", "P01") + GLASSES[d.get("glasses")]

    def shifts(self) -> dict:
        f = self.results / "gaze_shift.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def save_shift(self, user, value):
        self.results.mkdir(exist_ok=True)
        self._write(self.results / "gaze_shift.json", json.dumps({**self.shifts(), user: value}, indent=1) + "\n")

    def latest_calibration(self, user) -> Optional[Path]:
        """이 사람의 가장 새로운 렌즈 보정."""
        for f in sorted(self.calibrations.glob("*.json"), reverse=True):
            d = json.loads(f.read_text())
            if d.get("kind") == "lens" and fits(d.get("user"), user):
                return f
        return None

    def log_confirmed(self, **d):
        """확정한 곳을 숫자로만 남긴다."""
        self._log("gaze_confirmed.jsonl", d)

    def log_lens(self, **d):
        """렌즈를 본 기록. 맞지 않은 보정도 이유를 알 수 있게 남긴다."""
        self._log("gaze_zero_looks.jsonl", d)

    def _log(self, name, d):
        self.results.mkdir(exist_ok=True)
        with (self.results / name).open("a") as f:
            f.write(json.dumps(dict(t=round(time.time(), 2), **d), ensure_ascii=False) + "\n")

    @staticmethod
    def _write(path, text):
        part = path.with_suffix(".tmp")
        part.write_text(text)
        part.replace(path)

    # --------------------------------------------- 로봇 카메라가 본 것 ---
    def seen(self, name) -> dict:
        """전에 본 점들 {자세 이름: (n, 3)}. name: around(길 검사), surfaces(어느 쪽을 봤는지)"""
        f = self.setting(name + ".npz")
        if not f.exists():
            return {}
        with np.load(f) as s:
            return {k: s[k] for k in s.files}

    def save_seen(self, name, clouds):
        f = self.setting(name + ".npz")
        f = f if f.exists() else self.root / f.name
        part = f.with_name(name + "_part.npz")           # 쓰는 도중에 꺼져도 예전 파일이 남는다
        np.savez_compressed(part, **clouds)
        part.replace(f)

    # ------------------------------------------------------------ 스캔 ---
    def scans(self):
        return sorted((self.root / "scans").glob("*_sweep"), reverse=True)

    @staticmethod
    def _mosaic(scan) -> dict:
        f = scan / "mosaic" / "mosaic.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def _picture(self, kind):
        return next((s for s in self.scans() if (self._mosaic(s).get(kind) or {}).get("covered", 0.0) >= GOOD[kind]), None)

    def maps(self) -> Maps:
        scans = self.scans()
        session = next((s for s in scans if (s / "webcam_calib" / "webcam_calib.json").exists()), None)
        table_scan, wall_scan = self._picture("table"), self._picture("wall")
        if session is None or table_scan is None:
            raise FileNotFoundError(f"웹캠 위치나 테이블 사진이 있는 스캔이 없습니다: {self.root / 'scans'}")
        cal = json.loads((session / "webcam_calib" / "webcam_calib.json").read_text())
        width, height = cal.get("image_size") or (1280, 720)
        mosaic = self._mosaic(table_scan)
        wall = (self._mosaic(wall_scan) if wall_scan else mosaic).get("wall") or {}
        f = self.setting("workspace.json")
        fixed = json.loads(f.read_text()) if f.exists() else {}
        box = (*mosaic["table"]["x_mm"], *mosaic["table"]["y_mm"])
        t = fixed.get("table_box_mm", box)
        heights = table_scan / "mosaic" / "table_height.npy"
        return Maps(
            session=session.name, session_dir=session, T_base_webcam=np.array(cal["T_base_webcam"]),
            hfov=math.degrees(2 * math.atan(width / 2 / cal["K"][0][0])), size=(width, height), table_z=mosaic.get("table_z_mm", 0.0),
            picture_box=box, table_box=(max(t[0], box[0]), min(t[1], box[1]), max(t[2], box[2]), min(t[3], box[3])),
            wall_x=fixed.get("wall_x_mm", wall.get("x_mm")), wall_box=(*wall.get("y_mm", (-770, 560)), *wall.get("z_mm", (-21, 670))),
            table_img=cv2.imread(str(table_scan / "mosaic" / "table_raw.png")),
            wall_img=cv2.imread(str(wall_scan / "mosaic" / "wall_raw.png")) if wall_scan else None,
            height=np.load(heights) if heights.exists() else None, px_mm=mosaic["px_mm"],
            old_webcam=any(s.name > session.name and any(s.glob("snaps/*look_user*")) for s in scans))

    def table_setup(self) -> dict:
        """빈 테이블의 높이, 그리퍼가 가리는 화소, 손목에서 카메라까지의 위치, 늘 놓여 있는 전선."""
        with np.load(self.setting("live_table_setup.npz")) as s:
            out = {k: s[k] for k in ("empty", "mask", "T_tool0_camera", "box")}
        f = self.setting("live_table_clutter.npz")
        out["clutter"] = np.load(f)["clutter"] if f.exists() else None
        return out
