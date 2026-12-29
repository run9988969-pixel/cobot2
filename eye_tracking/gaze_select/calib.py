"""보정 계산: 웹캠이 본 시선 방향을 로봇 기준 방향으로 바꾸기

점 하나 = (웹캠 기준 시선 방향, 로봇 기준 정답 방향). 렌즈를 본 자세와, 시험 중 클릭해 알려 준 곳을 함께 쓴다.
"""
import numpy as np

SOFT = 100.0            # 늘림 보정을 얼마나 조심스럽게 할지. 클수록 약하게 (2026-12-28 시험으로 정함)
ENOUGH = 8              # 실제 장소를 본 점이 이만큼 있어야 늘림 보정을 시도
LENS = 0.1              # 치우침을 모를 때 렌즈를 본 점의 비중 (실제 장소를 본 점은 1)
LENS_ODD = 3.0          # 렌즈를 본 자세 하나가 나머지와 이보다 어긋나면 딴 곳을 본 것 (도)


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


def between(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))


def to_angles(v):
    """로봇 기준 방향을 좌우, 위아래 각도로"""
    return np.degrees([np.arctan2(v[0], v[1]), np.arctan2(v[2], np.hypot(v[0], v[1]))])


def to_way(angles):
    side, up = np.radians(angles)
    return np.array([np.sin(side) * np.cos(up), np.cos(side) * np.cos(up), np.sin(up)])


def solve(ways, truth, weights, stretch):
    """회전으로 맞추고, stretch가 True면 좌우와 위아래로 조금 늘리거나 줄여 더 맞추기"""
    ways, truth, weights = np.asarray(ways), np.asarray(truth), np.asarray(weights, float)
    u, _, vt = np.linalg.svd((truth * weights[:, None]).T @ ways)
    turn = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    seen = np.array([to_angles(turn @ w) for w in ways])
    middle, more = np.average(seen, axis=0, weights=weights), np.zeros((3, 2))
    if stretch:
        table = np.c_[np.ones(len(seen)), seen - middle]
        left = np.array([to_angles(t) for t in truth]) - seen
        heavy = (table * weights[:, None]).T
        more = np.linalg.solve(heavy @ table + np.diag([1e-6, SOFT, SOFT]), heavy @ left)
    return dict(turn=turn.tolist(), middle=middle.tolist(), more=more.tolist())


def apply(model, way):
    """웹캠 기준 시선 → 로봇 기준 시선"""
    angles = to_angles(np.array(model["turn"]) @ np.asarray(way))
    return to_way(angles + np.r_[1, angles - model["middle"]] @ np.array(model["more"]))


def check(ways, truth, weights, stretch):
    """점을 하나씩 빼고 보정해, 뺀 점을 맞혀 본 오차 (도)"""
    errors = []
    for i in range(len(ways)):
        model = solve(np.delete(ways, i, 0), np.delete(truth, i, 0), np.delete(weights, i), stretch)
        errors.append(between(apply(model, ways[i]), truth[i]))
    return errors


def fit(ways, truth, lens, shift=None):
    """보정하기. lens: 점마다 로봇 카메라 렌즈를 본 점이면 True, 실제 장소를 본 점이면 False. (보정값, 점마다의 오차)
    렌즈를 볼 때와 실제 장소를 볼 때 시선이 1~3도 다르게 나온다. 그 차이(shift)를 알면 렌즈 점에 더해서 똑같이 믿고,
    모르면 렌즈 점을 약하게만 쓴다."""
    lens = np.asarray(lens, bool)
    if shift is not None:
        truth = np.array([to_way(to_angles(t) + shift) if at else t for t, at in zip(truth, lens)])
        weights = np.ones(len(lens))
        return dict(solve(ways, truth, weights, False), stretch=False), check(ways, truth, weights, False)
    weights = np.where(lens, LENS, 1.0)
    stretch, errors = False, check(ways, truth, weights, False)
    if (~lens).sum() >= ENOUGH:
        other = check(ways, truth, weights, True)
        if np.average(other, weights=weights) < np.average(errors, weights=weights):
            stretch, errors = True, other
    return dict(solve(ways, truth, weights, stretch), stretch=stretch), errors


def measure_shift(ways, truth, lens):
    """렌즈로만 보정했을 때, 실제 장소를 보면 평균 몇 도 치우치는지 (좌우, 위아래)"""
    ways, truth, lens = np.asarray(ways), np.asarray(truth), np.asarray(lens, bool)
    model = solve(ways[lens], truth[lens], np.ones(lens.sum()), False)
    return np.mean([to_angles(t) - to_angles(apply(model, w)) for w, t in zip(ways[~lens], truth[~lens])], axis=0)


def odd_lens(ways, truth):
    """렌즈를 본 자세 중 나머지와 혼자 어긋나는 것의 번호. 모두 비슷하면 None"""
    errors = check(np.asarray(ways), np.asarray(truth), np.ones(len(ways)), False)
    worst = int(np.argmax(errors))
    return worst if errors[worst] > LENS_ODD else None
