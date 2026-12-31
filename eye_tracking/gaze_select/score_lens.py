"""렌즈를 바라본 녹화를 채점하기: 시선이 렌즈에서 몇 도 빗나갔는지

실행:  ~/eyetrack/.venv/bin/python score_lens.py [녹화 폴더]     (폴더를 안 쓰면 가장 최근 녹화)
결과:  녹화 폴더 안에  result.csv(사진별), summary.csv(동작별), result.jpg, result.mp4

정답: 렌즈를 보고 있으면 시선은 눈에서 카메라 원점으로 향한다.
"""
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
import cv2
import numpy as np

from gaze_config import EYETRACK

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(EYETRACK))
from adapters_gpu import UniGazeAdapter, pitchyaw_to_vec     # noqa: E402

EYES = [33, 133, 362, 263]                  # 두 눈의 양 끝 점
YELLOW, GREEN = (0, 220, 255), (80, 220, 80)


def angles(v):
    """방향을 좌우, 위아래 각도로 (사진의 오른쪽 +, 아래쪽 +)"""
    return np.degrees([np.arctan2(v[0], -v[2]), np.arctan2(v[1], -v[2])])


def between(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def face_distance(depth, x, y):
    """미간 주변의 깊이 (mm). 못 재면 None"""
    patch = depth[max(0, y - 6):y + 7, max(0, x - 6):x + 7]
    good = patch[patch > 0]
    return float(np.median(good)) if len(good) > 20 else None


def arrow(image, start, direction, color):
    end = start + 160 * np.array([direction[0], direction[1]])
    cv2.arrowedLine(image, tuple(start.astype(int)), tuple(end.astype(int)), color, 3, cv2.LINE_AA, tipLength=0.2)
    cv2.circle(image, tuple(start.astype(int)), 5, color, -1, cv2.LINE_AA)


def analyse(model, image, depth, k, t_ms):
    """사진 한 장에서 시선, 정답 방향, 고개 각도 구하기"""
    angle = model.features(image, t_ms)
    if angle is None:
        return None
    norm = model.norm
    gaze = pitchyaw_to_vec(angle[1], angle[0])              # 카메라 좌표의 시선 방향
    turn = cv2.Rodrigues(norm.rvec)[0]
    eye = (turn @ norm.model3d[EYES].T + norm.tvec).mean(axis=1)     # 두 눈의 가운데 (mm, 크기는 추정)
    pixel = np.array([k[0] * eye[0] / eye[2] + k[2], k[1] * eye[1] / eye[2] + k[3]])
    lens = -eye / np.linalg.norm(eye)                       # 정답: 눈에서 렌즈로
    return dict(gaze=gaze / np.linalg.norm(gaze), lens=lens, pixel=pixel, head=-turn[:, 2],
                mm=face_distance(depth, int(pixel[0]), int(pixel[1])))


def main():
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
    else:
        found = sorted((BASE / "recordings").glob("*/meta.json"))
        if not found:
            raise SystemExit("녹화가 없습니다. record_lens.py를 먼저 실행하세요.")
        folder = found[-1].parent
    meta = json.loads((folder / "meta.json").read_text())
    rows = list(csv.DictReader(open(folder / "frames.csv")))
    k = meta["k"]
    model = UniGazeAdapter()
    model.norm.K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]], float)   # 실제 카메라 값 사용

    results, previews, video, now = [], {}, None, 0
    for row in rows:
        image = cv2.imread(str(folder / "color" / f"{row['file']}.jpg"))
        depth = cv2.imread(str(folder / "depth" / f"{row['file']}.png"), cv2.IMREAD_UNCHANGED)
        now = max(now + 1, int((float(row["stamp"]) - float(rows[0]["stamp"])) * 1000))
        found = analyse(model, image, depth, k, now)
        if video is None:
            size = image.shape[1::-1]
            video = cv2.VideoWriter(str(folder / "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
        label = f"{row['step']}: no face"
        if found:
            error = angles(found["gaze"]) - angles(found["lens"])
            head = angles(found["head"]) - angles(found["lens"])
            total = between(found["gaze"], found["lens"])
            results.append(dict(file=row["file"], step=row["step"], lens=int(row["lens"]), error_deg=total,
                                error_x=error[0], error_y=error[1], head_x=head[0], head_y=head[1],
                                distance_mm=found["mm"]))
            arrow(image, found["pixel"], found["lens"], GREEN)
            arrow(image, found["pixel"], found["gaze"], YELLOW)
            label = f"{row['step']}: {total:.1f} deg from lens"
        cv2.putText(image, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(image, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        video.write(image)
        previews.setdefault(row["step"], []).append(image)
    if video is not None:
        video.release()
    if not results:
        raise SystemExit("얼굴을 찾은 사진이 없습니다. 얼굴이 화면에 크게 나오는지 확인하세요.")

    # 정면에서 렌즈를 본 값으로 개인 차이를 빼 보기
    front = [r for r in results if r["step"] == "front"]
    shift = np.median([[r["error_x"], r["error_y"]] for r in front], axis=0) if front else np.zeros(2)
    for r in results:
        r["fixed_deg"] = float(np.hypot(r["error_x"] - shift[0], r["error_y"] - shift[1]))

    summary = []
    for step in dict.fromkeys(row["step"] for row in rows):
        part = [r for r in results if r["step"] == step]
        total = sum(row["step"] == step for row in rows)
        if not part:
            summary.append(dict(step=step, faces=f"0/{total}"))
            continue
        mid = lambda key: float(np.median([r[key] for r in part if r[key] is not None] or [np.nan]))
        shake = float(np.mean(np.std([[r["error_x"], r["error_y"]] for r in part], axis=0)))
        summary.append(dict(step=step, lens=part[0]["lens"], faces=f"{len(part)}/{total}",
                            error_deg=mid("error_deg"), error_x=mid("error_x"), error_y=mid("error_y"),
                            fixed_deg=mid("fixed_deg"), shake_deg=shake, head_x=mid("head_x"),
                            head_y=mid("head_y"), distance_mm=mid("distance_mm")))

    for name, table in (("result.csv", results), ("summary.csv", summary)):
        keys = list(dict.fromkeys(key for r in table for key in r))
        with open(folder / name, "w", newline="") as f:
            writer = csv.DictWriter(f, keys)
            writer.writeheader()
            writer.writerows([{a: round(b, 2) if isinstance(b, float) else b for a, b in r.items()} for r in table])
    tiles = [cv2.resize(images[len(images) // 2], (640, 640 * images[0].shape[0] // images[0].shape[1]))
             for images in previews.values()]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    cv2.imwrite(str(folder / "result.jpg"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))

    print("\n동작          얼굴     오차    좌우   위아래  보정뒤  떨림   고개좌우 고개위아래  거리")
    for r in summary:
        if "error_deg" not in r:
            print(f"{r['step']:<12} {r['faces']:>6}   얼굴을 못 찾음")
            continue
        print(f"{r['step']:<12} {r['faces']:>6} {r['error_deg']:6.1f}° {r['error_x']:+6.1f} {r['error_y']:+6.1f}"
              f" {r['fixed_deg']:6.1f}° {r['shake_deg']:5.1f} {r['head_x']:+8.1f} {r['head_y']:+8.1f}"
              f" {r['distance_mm'] / 10:7.0f} cm")
    print("\n오차 = 시선이 렌즈에서 빗나간 각도 / 보정뒤 = 정면 동작의 치우침을 뺀 값")
    print("렌즈를 본 동작은 작아야 하고, away 동작은 커야 정상입니다.")
    print(f"저장: {folder}")


if __name__ == "__main__":
    main()
