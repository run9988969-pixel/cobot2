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
import re
import time
from typing import Optional

import cv2
import numpy as np

GOOD = {"table": 0.9, "wall": 0.35}      # 스캔 사진이 테이블, 벽을 이만큼은 담아야 쓴다
GLASSES = {None: "", True: "+glasses", False: "-glasses"}


def read_json(path):
    """파일이 없거나 깨졌으면 None"""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def in_korean(who) -> str:
    return who[:3] + {"+glasses": ", 안경 씀", "-glasses": ", 안경 안 씀"}.get(who[3:], "")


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
        self.training = self.root / "data" / "gaze_train"       # 얼굴 사진이 든다: 이 PC에만 둔다

    def setting(self, name) -> Path:
        near = self.root / name
        return near if near.exists() else self.root / "robot_scan" / name

    # ------------------------------------------------------------ 사람 ---
    def person(self) -> dict:
        """code, glasses(True, False, None = 아직 안 고름), codes(지금까지의 번호). 이름은 쓰지 않는다."""
        d = read_json(self.results / "gaze_person.json") or {}
        code = d.get("code", "P01")
        return dict(code=code, glasses=d.get("glasses"), codes=sorted({"P01", code, *d.get("codes", [])}))

    def user(self) -> str:
        """누가 보는지: P01, P01+glasses, P01-glasses"""
        d = self.person()
        return d["code"] + GLASSES[d["glasses"]]

    def set_person(self, code, glasses):
        if not re.fullmatch(r"P\d\d", code):
            raise ValueError("P03 같은 번호만 씁니다. 이름은 쓰지 않습니다")
        self.results.mkdir(exist_ok=True)
        self._write(self.results / "gaze_person.json", json.dumps(dict(code=code, glasses=glasses, codes=sorted({*self.person()["codes"], code}))) + "\n")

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

    def save_test(self, d, picture=None) -> str:
        """정확도 검사 결과. 렌즈 보정과 같은 폴더에 두지만 보정으로 쓰이지 않는다."""
        self.calibrations.mkdir(parents=True, exist_ok=True)
        f = self.calibrations / (time.strftime("%Y%m%d_%H%M%S") + ".json")
        self._write(f, json.dumps(d, default=float))
        if picture is not None:
            cv2.imwrite(str(f.with_suffix(".png")), picture)
        return f.name

    def tested_bias(self, user):
        """이 사람의 마지막 정확도 검사에서 잰 치우침 (좌우, 상하 도). 렌즈 보정이 없을 때만 쓴다. 없으면 None"""
        for f in sorted(self.calibrations.glob("*.json"), reverse=True):
            d = read_json(f) or {}
            r = d.get("result")
            if d.get("kind") == "test" and r and fits(d.get("user"), user):
                return r["bias_yaw_deg"], r["bias_pitch_deg"]
        return None

    def log_robot(self, **d):
        """로봇이 보러 간 일의 결과. 하루 정리(daily_report)에 쓴다."""
        self._log("robot_looks.jsonl", d)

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
        self.save_npz(name + ".npz", **clouds)

    def save_npz(self, name, **arrays):
        f = self.setting(name)
        f = f if f.exists() else self.root / f.name
        part = f.with_name(f.stem + "_part.npz")         # 쓰는 도중에 꺼져도 예전 파일이 남는다
        np.savez_compressed(part, **arrays)
        part.replace(f)

    # ------------------------------------------------------------ 스캔 ---
    def scans(self):
        return sorted((self.root / "scans").glob("*_sweep"), reverse=True)

    def scan(self, name) -> Path:
        folder = self.root / "scans" / name
        if not re.fullmatch(r"[\w-]+", name) or not folder.is_dir():
            raise FileNotFoundError(f"스캔이 없습니다: {name}")
        return folder

    def workspace(self) -> dict:
        return read_json(self.setting("workspace.json")) or {}

    def webcam_places(self) -> list:
        """웹캠이 있을 만한 곳 (mm): 전에 구한 위치를 새것부터, 끝에 처음 짐작"""
        found = [read_json(s / "webcam_calib" / "webcam_calib.json") for s in self.scans()]
        prior = read_json(self.setting("webcam_prior.json"))
        prior = prior.get("position_mm") if isinstance(prior, dict) else prior
        return [np.array(d["T_base_webcam"], float)[:3, 3] for d in found if d] + ([np.array(prior, float)] if prior else [])

    def confirm_webcam(self, session):
        """사람이 사진에서 웹캠 자리가 맞다고 했다."""
        f = self.scan(session) / "webcam_calib" / "webcam_calib.json"
        self._write(f, json.dumps(dict(json.loads(f.read_text()), confirmed=True), indent=1))

    def status(self) -> dict:
        """무엇이 보정되어 있는지. table, wall, webcam: 쓰고 있는 스캔 이름. failed: 그보다 새로 했지만 실패한 스캔.
        unconfirmed: 사진 확인이 남은 스캔. gaze: 이 사람의 시선 보정 dict(file, session, lens, mean, shift)"""
        s = dict.fromkeys(("table", "wall", "webcam", "failed", "unconfirmed", "gaze"))
        for d in self.scans():
            good = read_json(d / "webcam_calib" / "webcam_calib.json")
            if s["webcam"] is None and good:
                s["webcam"] = d.name
                if (d / "webcam_calib" / "where.json").exists() and not good.get("confirmed"):
                    s["unconfirmed"] = d.name
            elif s["webcam"] is None and s["failed"] is None and (any(d.glob("snaps/*look_user*")) or (d / "face" / "failed.txt").exists()):
                s["failed"] = d.name
            for k in GOOD:
                if s[k] is None and self.covered(d.name, k) >= GOOD[k]:
                    s[k] = d.name
        user = self.user()
        for f in sorted(self.calibrations.glob("*.json"), reverse=True):
            d = read_json(f) or {}
            r = d.get("result") or {}
            if r.get("model") and fits(d.get("user"), user):        # 정확도 검사 기록에는 model이 없다
                s["gaze"] = dict(file=f.name, session=d.get("session"), lens=d.get("kind") == "lens", mean=r.get("deg_mean"), shift=d.get("shift"))
                break
        return s

    def covered(self, session, kind) -> float:
        """그 스캔의 사진이 테이블이나 벽을 담은 비율"""
        return (self._mosaic(self.root / "scans" / session).get(kind) or {}).get("covered", 0.0)

    @staticmethod
    def _mosaic(scan) -> dict:
        return read_json(scan / "mosaic" / "mosaic.json") or {}

    def _picture(self, kind, scans):
        return next((s for s in scans if self.covered(s.name, kind) >= GOOD[kind]), None)

    def maps(self, only="") -> Maps:
        """only: 이 스캔만 쓴다 (비우면 항목마다 가장 새로운 것)"""
        scans = [self.scan(only)] if only else self.scans()
        session = next((s for s in scans if (s / "webcam_calib" / "webcam_calib.json").exists()), None)
        table_scan, wall_scan = self._picture("table", scans), self._picture("wall", scans)
        if session is None or table_scan is None:
            raise FileNotFoundError(f"웹캠 위치나 테이블 사진이 있는 스캔이 없습니다: {self.root / 'scans'}")
        cal = json.loads((session / "webcam_calib" / "webcam_calib.json").read_text())
        width, height = cal.get("image_size") or (1280, 720)
        mosaic = self._mosaic(table_scan)
        wall = (self._mosaic(wall_scan) if wall_scan else mosaic).get("wall") or {}
        fixed = self.workspace()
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
