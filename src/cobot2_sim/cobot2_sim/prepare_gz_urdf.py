#!/usr/bin/env python3
"""Gazebo Harmonic M0609 URDF 전처리기.

외부 벤더 패키지(`dsr_description2`)의 `macro.m0609.white.xacro`를 복제하거나 수정하지 않고,
`xacro` 확장 결과 XML의 `joint_1..joint_6`에 물리 감쇠(`<dynamics damping friction/>`)를
주입한다.

배경:
  - `dsr_description2` 기본 `joint_1..joint_6`은 `<dynamics friction="0"/>`(점성 감쇠 없음)으로
    정의되어 있으며, `gz_ros2_control 1.2.20` + `gz-sim8 DART` 환경에서 위치 명령이 속도
    한계(±2.618 / ±3.1416 rad/s)에 포화될 때 `J1`/`J3`가 목표 각도를 지나쳐 상한(+360°/+150°)까지
    폭주하거나 역방향 전환에 실패하는 현상이 재현되었다.
  - `sdformat` URDF 파서는 `<gazebo reference="joint_i"><dynamics>` 태그를 무시하므로,
    반드시 URDF `<joint><dynamics>` 요소를 직접 보강해야 SDF에 반영된다.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Iterable, List, Tuple

TARGET_JOINTS: Tuple[str, ...] = tuple(f"joint_{i}" for i in range(1, 7))


def inject_joint_dynamics(
    urdf_xml: str,
    *,
    damping: float,
    friction: float,
    joints: Iterable[str] = TARGET_JOINTS,
) -> str:
    """URDF XML 문자열에서 지정된 관절들의 `<dynamics>` 속성을 안전하게 보강한다."""
    if damping < 0.0 or friction < 0.0:
        raise ValueError(f"관절 감쇠/마찰은 0 이상이어야 합니다: damping={damping}, friction={friction}")

    target_set = set(joints)
    root = ET.fromstring(urdf_xml)
    patched = 0
    for joint_el in root.findall("joint"):
        name = joint_el.attrib.get("name", "")
        if name not in target_set:
            continue
        dyn_el = joint_el.find("dynamics")
        if dyn_el is None:
            dyn_el = ET.SubElement(joint_el, "dynamics")
        dyn_el.set("damping", f"{float(damping):g}")
        dyn_el.set("friction", f"{float(friction):g}")
        patched += 1

    if patched != len(target_set):
        raise RuntimeError(
            f"대상 관절 {len(target_set)}개 중 {patched}개만 보강되었습니다 (대상: {sorted(target_set)})."
        )
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="xacro 확장 후 M0609 관절 감쇠를 주입해 URDF를 stdout으로 출력")
    parser.add_argument("xacro_file", help="입력 xacro 파일 경로")
    parser.add_argument("--damping", type=float, default=5.0, help="joint_1..6 점성 감쇠 (N*m*s/rad)")
    parser.add_argument("--friction", type=float, default=0.1, help="joint_1..6 쿨롱 마찰 (N*m)")
    parser.add_argument("xacro_args", nargs=argparse.REMAINDER, help="xacro에 그대로 전달할 key:=value 인자")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    extra = [a for a in args.xacro_args if a != "--"]
    cmd = ["xacro", args.xacro_file, *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode
    patched = inject_joint_dynamics(proc.stdout, damping=args.damping, friction=args.friction)
    sys.stdout.write(patched)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
