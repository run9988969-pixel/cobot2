"""빈 테이블을 찍은 스캔에서 늘 있는 것을 배운다. 순수 Python, mm.

전선: 물체로 잘못 보지 않게 자리를 기억한다 (캘리브레이션 창이 쓴다).
빈 테이블의 높이와 그리퍼가 가리는 화소: 테이블이나 카메라 해상도를 바꿨을 때만 다시 배운다.
    python3 -m cobot2_gaze.table_learning <시선 자료 폴더> <스캔 이름>
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

from .data_store import DataStore
from .mosaic import gripper_mask
from .scan_files import load_snaps
from .table_map import Table

HIGH, CABLE_MAX = 7.0, 60.0     # 이만큼 솟으면 무언가 있는 것이고, 이보다 높으면 전선이 아니라 물체다
SEEN = 0.05                     # 테이블이 이보다 적게 보인 사진은 쓰지 않는다


def heights(table, snaps, mask):
    found = [table.measure(p.depth, p.K, p.T, mask) for p in snaps]
    found = [h for h in found if np.isfinite(h).mean() > SEEN]
    if not found:
        raise ValueError("테이블이 보이는 사진이 없습니다")
    return np.array(found)


def find_cables(table, snaps, mask):
    """칸마다 전선의 높이, 없으면 0"""
    up = heights(table, snaps, mask) - table.empty
    n = np.isfinite(up).sum(0)
    # 그 자리가 보인 사진의 절반 이상에서 솟아 있어야 한다. 한 장만으로는 깊이 오차와 구별되지 않는다
    high = (np.nan_to_num(up, nan=0.0) > HIGH).sum(0) >= np.maximum(1, 0.5 * n)
    c = np.where((n > 0) & high & ~table.ignore, np.where(np.isfinite(up), up, 0).max(0), 0).astype(np.float32)
    k, label, stats, _ = cv2.connectedComponentsWithStats((c > 0).astype(np.uint8), connectivity=8)
    for i in range(1, k):
        m = label == i
        if stats[i, cv2.CC_STAT_AREA] < 4 or np.percentile(c[m], 90) > CABLE_MAX:
            c[m] = 0
    return c


def learn_cables(store, session) -> str:
    setup = store.table_setup()
    cables = find_cables(Table(setup["box"], empty=setup["empty"]), load_snaps(store.scan(session)), setup["mask"])
    store.save_npz("live_table_clutter.npz", clutter=cables, session=session)
    return f"전선 {(cables > 0).sum() * 25 / 100:.0f}cm², 가장 높은 곳 {cables.max():.0f}mm"


def learn_empty(store, session) -> str:
    setup, snaps = store.table_setup(), load_snaps(store.scan(session))
    mask = gripper_mask(snaps)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")                 # 아무 사진에도 안 보인 칸
        empty = np.nanmedian(heights(Table(setup["box"]), snaps, mask), axis=0).astype(np.float32)
    store.save_npz("live_table_setup.npz", empty=empty, mask=mask, T_tool0_camera=setup["T_tool0_camera"], box=setup["box"], session=session)
    return f"빈 테이블 {np.isfinite(empty).mean():.0%}를 새로 기억했습니다"


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(learn_empty(DataStore(sys.argv[1]), sys.argv[2]))


if __name__ == "__main__":
    main()
