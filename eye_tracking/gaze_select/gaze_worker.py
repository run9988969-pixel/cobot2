"""시선 계산 담당. follow_surface.py가 자동으로 켜므로 직접 실행하지 않음 (gaze_config.py의 GAZE_PYTHON으로 돌아감)

한 줄에 하나씩 요청(JSON)을 받고 답(JSON)을 돌려준다.
  {"calib": 녹화 폴더}   → 자세별 녹화로 보정에 쓸 점 만들기
  {"gaze": [사진 경로]}  → 웹캠 기준 시선 방향과 눈 위치
"""
import csv
import json
import os
import sys
from pathlib import Path

answers = os.fdopen(os.dup(1), "w")     # 답을 보낼 통로. 다른 글자가 섞이지 않게 따로 둠
os.dup2(2, 1)

import cv2                              # noqa: E402
import numpy as np                      # noqa: E402

from arm import HAND_EYE, pose_matrix   # noqa: E402
from calib import unit                  # noqa: E402
from gaze_config import WEB_HFOV        # noqa: E402
from score_lens import EYES, UniGazeAdapter, analyse, pitchyaw_to_vec      # noqa: E402


class Webcam:
    def __init__(self):
        self.model, self.now = UniGazeAdapter(WEB_HFOV), 0

    def look(self, path):
        """사진 한 장에서 시선 방향과 눈 위치 (웹캠 기준). 얼굴이 없으면 None"""
        self.now += 100
        angle = self.model.features(cv2.imread(str(path)), self.now)
        if angle is None:
            return None
        norm = self.model.norm
        eye = (cv2.Rodrigues(norm.rvec)[0] @ norm.model3d[EYES].T + norm.tvec).mean(axis=1)
        return unit(pitchyaw_to_vec(angle[1], angle[0])), eye


def gaze(webcam, paths):
    seen = [s for s in map(webcam.look, paths) if s]
    if len(seen) < max(5, len(paths) / 2):
        return dict(error=f"웹캠에서 얼굴을 {len(paths)}장 중 {len(seen)}장만 찾았습니다.")
    ways = np.array([s[0] for s in seen])
    way = unit(np.median(ways, axis=0))
    shake = float(np.degrees(np.median(np.arccos(np.clip(ways @ way, -1, 1)))))
    return dict(way=way.tolist(), eye=np.median([s[1] for s in seen], axis=0).tolist(), shake=shake,
                used=len(seen))


def calibrate(webcam, folder):
    folder = Path(folder)
    k = json.loads((folder / "meta.json").read_text())["k"]
    robot = UniGazeAdapter()
    robot.norm.K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]], float)
    data, now = {}, 0
    rows = list(csv.DictReader(open(folder / "frames.csv")))
    for row in rows:
        now += 100
        name = row["file"]
        face = analyse(robot, cv2.imread(f"{folder}/color/{name}.jpg"),
                       cv2.imread(f"{folder}/depth/{name}.png", cv2.IMREAD_UNCHANGED), k, now)
        look = webcam.look(f"{folder}/webcam/{name}.jpg")
        if not face or not face["mm"] or not look:
            continue
        camera = pose_matrix([float(row[c]) for c in "xyzabc"]) @ HAND_EYE
        eye = -face["lens"] * face["mm"] / -face["lens"][2]             # 눈 위치 (로봇 카메라 기준)
        part = data.setdefault(row["step"], [[], [], [], []])
        for values, value in zip(part, (look[0], look[1], camera[:3, :3] @ face["lens"],
                                        (camera @ np.append(eye, 1))[:3])):
            values.append(value)
    good = {s: [np.median(v, axis=0) for v in p] for s, p in data.items() if len(p[0]) >= 5}
    missing = [s for s in dict.fromkeys(r["step"] for r in rows) if s not in good]
    if len(good) < 3:
        return dict(error=f"보정에 쓸 수 있는 자세가 {len(good)}곳뿐입니다. 얼굴이 잘 보이는지 확인하세요.")
    ways, web_eyes, truth, eyes = [np.array([p[i] for p in good.values()]) for i in range(4)]
    ways, truth = [np.array([unit(v) for v in table]) for table in (ways, truth)]
    return dict(names=list(good), ways=ways.tolist(), truth=truth.tolist(), eye=eyes.mean(0).tolist(),
                web_eye=web_eyes.mean(0).tolist(), missing=missing)


def main():
    webcam = Webcam()
    print(json.dumps(dict(ready=True)), file=answers, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            answer = calibrate(webcam, request["calib"]) if "calib" in request else gaze(webcam, request["gaze"])
        except Exception as reason:     # 시선 담당이 죽으면 로봇 쪽이 기다리게 되므로 이유를 돌려줌
            answer = dict(error=f"시선 계산 오류: {reason!r}")
        print(json.dumps(answer), file=answers, flush=True)


if __name__ == "__main__":
    main()
