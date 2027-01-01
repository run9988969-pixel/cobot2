"""Canonical URDF STL Mesh + tf2 3D Robot Self-Filter for OnRobot RG2 (zero external mesh libs).

Loads the exact URDF collision STL meshes from `onrobot_rg_description` via `ament_index` once at startup,
builds exact 3D convex hulls (`scipy.spatial.ConvexHull`), and masks out any 3D point inside an inflated
link hull (`n . p_local + d <= padding_m`) using live `tf2` transforms (`base_link <- rg2_*`).

Works identically for:
  - Gazebo Harmonic (`m0609_rg2_camera_gz.urdf.xacro`)
  - Real hardware (`m0609_rg2_bringup/urdf/m0609_with_rg2_camera.urdf.xacro`)
  - Any 6-DoF approach direction (top-down, tilted, horizontal side-grasp)
  - Offline Python benchmarks via exact URDF 4-bar FK (`compute_rg2_link_transforms`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

# Exact link name -> collision STL relative path inside `onrobot_rg_description`
RG2_LINK_STL_MAP: Dict[str, str] = {
    "rg2_base_link": "meshes/rg2/collision/base_link.stl",
    "rg2_left_outer_knuckle": "meshes/rg2/collision/outer_knuckle.stl",
    "rg2_right_outer_knuckle": "meshes/rg2/collision/outer_knuckle.stl",
    "rg2_left_inner_knuckle": "meshes/rg2/collision/inner_knuckle.stl",
    "rg2_right_inner_knuckle": "meshes/rg2/collision/inner_knuckle.stl",
    "rg2_left_inner_finger": "meshes/rg2/collision/inner_finger.stl",
    "rg2_right_inner_finger": "meshes/rg2/collision/inner_finger.stl",
}

RG2_LINK_NAMES: Tuple[str, ...] = tuple(RG2_LINK_STL_MAP.keys())


@dataclass(frozen=True)
class LinkMeshHull:
    """Precomputed 3D convex hull and AABB of a single URDF link collision STL mesh in link-local frame."""

    link_name: str
    stl_path: str
    num_stl_triangles: int
    hull_vertices: np.ndarray    # (V, 3) float64
    hull_simplices: np.ndarray   # (F, 3) int32 triangle indices into hull_vertices
    hull_A: np.ndarray           # (H, 3) float64 outward unit face normals
    hull_b: np.ndarray           # (H,) float64 plane offsets (A @ p + b <= 0 inside hull)
    aabb_min: np.ndarray         # (3,) float64
    aabb_max: np.ndarray         # (3,) float64


def load_stl_vertices(path: Path) -> Tuple[np.ndarray, int]:
    """Read binary or ASCII STL file into `(N_verts, 3)` float64 vertex coordinates + triangle count."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) >= 84:
        n_tri = struct.unpack("<I", raw_bytes[80:84])[0]
        if len(raw_bytes) == 84 + n_tri * 50:
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            arr = np.frombuffer(raw_bytes, dtype=dt, count=n_tri, offset=84)
            verts = arr["v"].reshape(-1, 3).astype(np.float64)
            return verts, int(n_tri)

    # ASCII STL fallback
    verts_list: List[List[float]] = []
    for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts_list:
        raise ValueError(f"STL 파일에서 정점을 읽지 못했습니다: {path}")
    arr = np.asarray(verts_list, dtype=np.float64)
    return arr, int(arr.shape[0] // 3)


def build_link_mesh_hull(link_name: str, stl_path: Path) -> LinkMeshHull:
    """Build an exact 3D ConvexHull halfspace representation from a URDF link STL file."""
    raw_verts, n_tri = load_stl_vertices(stl_path)
    # Deduplicate vertices to keep QHull fast and numerically clean
    uniq = np.unique(np.round(raw_verts, 6), axis=0)
    hull = ConvexHull(uniq)
    # Deduplicate coplanar halfspace equations (n, d)
    eq = hull.equations  # (F, 4), rows are [nx, ny, nz, d] with ||n||=1
    eq_uniq = np.unique(np.round(eq, 5), axis=0)
    hull_A = eq_uniq[:, :3].astype(np.float64)
    hull_b = eq_uniq[:, 3].astype(np.float64)

    # Extract only vertices belonging to the hull surface and remap simplices
    v_idx = hull.vertices
    remap = np.full(uniq.shape[0], -1, dtype=np.int32)
    remap[v_idx] = np.arange(v_idx.size, dtype=np.int32)
    hull_verts = uniq[v_idx].astype(np.float64)
    hull_simplices = remap[hull.simplices].astype(np.int32)

    return LinkMeshHull(
        link_name=link_name,
        stl_path=str(stl_path),
        num_stl_triangles=n_tri,
        hull_vertices=hull_verts,
        hull_simplices=hull_simplices,
        hull_A=hull_A,
        hull_b=hull_b,
        aabb_min=hull_verts.min(axis=0),
        aabb_max=hull_verts.max(axis=0),
    )


def resolve_rg2_mesh_dir() -> Optional[Path]:
    """Resolve `onrobot_rg_description` share directory via `ament_index`."""
    try:
        from ament_index_python.packages import get_package_share_directory

        cand = Path(get_package_share_directory("onrobot_rg_description"))
        if (cand / "meshes" / "rg2" / "collision" / "base_link.stl").is_file():
            return cand
    except Exception:
        pass
    return None


class UrdfMeshSelfFilter:
    """Vectorized 3D self-filter using real URDF STL collision convex hulls + live `tf2` poses."""

    def __init__(
        self,
        hulls: Dict[str, LinkMeshHull],
        *,
        default_padding_m: float = 0.008,
    ) -> None:
        self.hulls = dict(hulls)
        self.default_padding_m = float(default_padding_m)

    @classmethod
    def from_rg2_urdf(
        cls,
        *,
        mesh_pkg_dir: Optional[Path] = None,
        default_padding_m: float = 0.008,
    ) -> "UrdfMeshSelfFilter":
        """Load all 7 RG2 collision STL meshes from `onrobot_rg_description`."""
        base_dir = Path(mesh_pkg_dir) if mesh_pkg_dir is not None else resolve_rg2_mesh_dir()
        if base_dir is None:
            raise FileNotFoundError(
                "onrobot_rg_description 패키지의 RG2 collision STL을 찾을 수 없습니다 (브링업 워크스페이스 source 확인)."
            )
        # Cache parsed STL hulls by file path (left/right fingers share identical STL geometry)
        stl_cache: Dict[Path, LinkMeshHull] = {}
        hulls: Dict[str, LinkMeshHull] = {}
        for link_name, rel_stl in RG2_LINK_STL_MAP.items():
            p = base_dir / rel_stl
            if p not in stl_cache:
                stl_cache[p] = build_link_mesh_hull(link_name, p)
            base_hull = stl_cache[p]
            hulls[link_name] = LinkMeshHull(
                link_name=link_name,
                stl_path=base_hull.stl_path,
                num_stl_triangles=base_hull.num_stl_triangles,
                hull_vertices=base_hull.hull_vertices,
                hull_simplices=base_hull.hull_simplices,
                hull_A=base_hull.hull_A,
                hull_b=base_hull.hull_b,
                aabb_min=base_hull.aabb_min,
                aabb_max=base_hull.aabb_max,
            )
        return cls(hulls, default_padding_m=default_padding_m)

    @property
    def link_names(self) -> Tuple[str, ...]:
        return tuple(self.hulls.keys())

    def filter_points_base(
        self,
        pts_base: np.ndarray,
        link_transforms_base: Dict[str, np.ndarray],
        *,
        padding_m: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """Identify points in `base_link` that fall inside any inflated URDF link mesh hull.

        Args:
            pts_base: `(N, 3)` float64 points in `base_link` [m].
            link_transforms_base: `{link_name: T_base_link (4x4)}` from live `tf2`.
            padding_m: outward safety inflation [m] for depth sensor noise (default 8 mm).

        Returns:
            `(is_robot_mask (N,) bool, per_link_removed_counts)`
        """
        pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
        n_pts = pts.shape[0]
        is_robot = np.zeros(n_pts, dtype=bool)
        per_link: Dict[str, int] = {}
        if n_pts == 0:
            return is_robot, per_link

        pad = self.default_padding_m if padding_m is None else float(padding_m)
        for link_name, T_bl in link_transforms_base.items():
            hull = self.hulls.get(link_name)
            if hull is None:
                continue
            T = np.asarray(T_bl, dtype=np.float64)
            R_bl = T[:3, :3]
            t_bl = T[:3, 3]
            # Fast rigid inverse: p_local = R_bl^T @ (p_base - t_bl)
            # Only test points not already marked as robot
            rem_idx = np.flatnonzero(~is_robot)
            if rem_idx.size == 0:
                per_link[link_name] = 0
                continue
            p_loc = (pts[rem_idx] - t_bl) @ R_bl

            # Stage 1: Vectorized padded AABB rejection (~0.05 ms)
            in_aabb = np.all((p_loc >= (hull.aabb_min - pad)) & (p_loc <= (hull.aabb_max + pad)), axis=1)
            cand_rel = np.flatnonzero(in_aabb)
            if cand_rel.size == 0:
                per_link[link_name] = 0
                continue

            # Stage 2: Exact STL ConvexHull halfspace test (A @ p + b <= pad)
            signed_d = p_loc[cand_rel] @ hull.hull_A.T + hull.hull_b[None, :]
            inside = np.all(signed_d <= pad, axis=1)
            hit_global = rem_idx[cand_rel[inside]]
            is_robot[hit_global] = True
            per_link[link_name] = int(hit_global.size)

        return is_robot, per_link

    def has_hit_base(
        self,
        pts_base: np.ndarray,
        link_transforms_base: Dict[str, np.ndarray],
        *,
        padding_m: Optional[float] = None,
        min_hits: int = 1,
    ) -> bool:
        """불리언 충돌 조기 종료 검사 (`flatnonzero`·딕셔너리 할당 없음, `filter_points_base`와 동일 수식)."""
        pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            return False
        pad = self.default_padding_m if padding_m is None else float(padding_m)
        need = max(1, int(min_hits))
        if need == 1:
            for link_name, T_bl in link_transforms_base.items():
                hull = self.hulls.get(link_name)
                if hull is None:
                    continue
                T = np.asarray(T_bl, dtype=np.float64)
                p_loc = (pts - T[:3, 3]) @ T[:3, :3]
                lo = hull.aabb_min - pad
                hi = hull.aabb_max + pad
                in_aabb = (
                    (p_loc[:, 0] >= lo[0]) & (p_loc[:, 0] <= hi[0])
                    & (p_loc[:, 1] >= lo[1]) & (p_loc[:, 1] <= hi[1])
                    & (p_loc[:, 2] >= lo[2]) & (p_loc[:, 2] <= hi[2])
                )
                if not bool(np.any(in_aabb)):
                    continue
                signed_d = p_loc[in_aabb] @ hull.hull_A.T + hull.hull_b[None, :]
                if bool(np.any(np.all(signed_d <= pad, axis=1))):
                    return True
            return False
        # 다수 링크에 걸친 총 고유 충돌 점 수가 min_hits 이상인지 검사
        hit_any = np.zeros(pts.shape[0], dtype=bool)
        for link_name, T_bl in link_transforms_base.items():
            hull = self.hulls.get(link_name)
            if hull is None:
                continue
            T = np.asarray(T_bl, dtype=np.float64)
            p_loc = (pts - T[:3, 3]) @ T[:3, :3]
            lo = hull.aabb_min - pad
            hi = hull.aabb_max + pad
            in_aabb = (
                (p_loc[:, 0] >= lo[0]) & (p_loc[:, 0] <= hi[0])
                & (p_loc[:, 1] >= lo[1]) & (p_loc[:, 1] <= hi[1])
                & (p_loc[:, 2] >= lo[2]) & (p_loc[:, 2] <= hi[2])
            )
            if not bool(np.any(in_aabb)):
                continue
            signed_d = p_loc[in_aabb] @ hull.hull_A.T + hull.hull_b[None, :]
            inside = np.all(signed_d <= pad, axis=1)
            if bool(np.any(inside)):
                hit_any[np.flatnonzero(in_aabb)[inside]] = True
                if int(np.count_nonzero(hit_any)) >= need:
                    return True
        return False

    def fingertip_points_base(
        self, link_transforms_base: Dict[str, np.ndarray]
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """현재 TF 기준 왼쪽·오른쪽 손가락 끝 중심점(`base_link`, m). TF가 없으면 None."""
        T_base = link_transforms_base.get("rg2_base_link")
        if T_base is None:
            return None
        approach = np.asarray(T_base, dtype=np.float64)[:3, 2]
        tips = []
        for name in ("rg2_left_inner_finger", "rg2_right_inner_finger"):
            hull = self.hulls.get(name)
            T = link_transforms_base.get(name)
            if hull is None or T is None:
                return None
            T = np.asarray(T, dtype=np.float64)
            v = hull.hull_vertices @ T[:3, :3].T + T[:3, 3]
            depth = v @ approach
            tips.append(v[depth >= float(depth.max()) - 0.003].mean(axis=0))
        return tips[0], tips[1]

    def get_world_meshes(
        self,
        link_transforms_base: Dict[str, np.ndarray],
        *,
        padding_m: float = 0.0,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Transform each link's STL convex-hull vertices into `base_link` for 3D plotting / RViz markers."""
        out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for link_name, T_bl in link_transforms_base.items():
            hull = self.hulls.get(link_name)
            if hull is None:
                continue
            v = hull.hull_vertices
            if padding_m > 0.0:
                c = v.mean(axis=0, keepdims=True)
                d = v - c
                n = np.linalg.norm(d, axis=1, keepdims=True)
                v = v + np.where(n > 1e-9, d / np.maximum(n, 1e-9) * float(padding_m), 0.0)
            T = np.asarray(T_bl, dtype=np.float64)
            v_world = v @ T[:3, :3].T + T[:3, 3]
            out[link_name] = (v_world, hull.hull_simplices)
        return out


def _make_tf(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in rpy], degrees=False).as_matrix()
    T[:3, 3] = [float(v) for v in xyz]
    return T


# 정적 링크 오프셋을 모듈 로드 시 1회 사전 계산 (후보당 from_euler/np.eye 반복 제거)
_RG2_TF_L_OUTER = _make_tf([0.0, -0.017178, 0.125797], [0.0, 0.0, 0.0])
_RG2_TF_L_INNER_K = _make_tf([0.0, -0.007678, 0.142297], [0.0, 0.0, 0.0])
_RG2_TF_FINGER_OFF = _make_tf([0.0, -0.039592, 0.038177], [0.0, 0.0, 0.0])
_RG2_TF_R_OUTER = _make_tf([0.0, 0.017178, 0.125797], [0.0, 0.0, math.pi])
_RG2_TF_R_INNER_K = _make_tf([0.0, 0.007678, 0.142297], [0.0, 0.0, -math.pi])


def _apply_rot_x_inplace(T_parent_off: np.ndarray, c: float, s: float) -> np.ndarray:
    """`T_parent_off @ RotX(q)`를 4x4 행렬 생성 없이 직접 계산한다."""
    out = T_parent_off.copy()
    c1 = T_parent_off[:3, 1]
    c2 = T_parent_off[:3, 2]
    out[:3, 1] = c * c1 + s * c2
    out[:3, 2] = -s * c1 + c * c2
    return out


def width_m_to_rg2_joint_rad(width_m: float) -> float:
    """Convert RG2 opening width [m] (0.0..0.11 m) to `rg2_finger_joint` angle [rad].

    Uses the exact 4-bar linkage trigonometry shared with `cobot2_control/rg2_gripper.py`
    and `OnRobotRGControllerServer` (L1=0.108505, L3=0.055, THETA1=1.41371, THETA3=0.76794, DY=-0.0144).
    """
    w_m = max(0.0, min(0.110, float(width_m)))
    arg = ((w_m * 0.5) - (-0.0144) - 0.108505 * math.cos(1.41371)) / 0.055
    q = math.acos(max(-1.0, min(1.0, arg))) - 0.76794
    return max(-0.558505, min(0.785398, q))


def compute_rg2_link_transforms(
    T_base_rg2_base: np.ndarray,
    *,
    width_m: float = 0.020,
    finger_joint_rad: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Exact analytical 4-bar FK of all 7 RG2 URDF links matching `onrobot_rg2_model_macro.xacro`
    and `m0609_rg2_camera_gz.urdf.xacro` (verified sub-millimeter against live Gazebo `/tf`).

    Used for offline 6-DoF benchmarks, unit tests, and visual cross-section plots when live `/tf` is absent.
    """
    q = width_m_to_rg2_joint_rad(width_m) if finger_joint_rad is None else float(finger_joint_rad)
    T0 = np.asarray(T_base_rg2_base, dtype=np.float64)
    cq, sq = math.cos(q), math.sin(q)
    # rot_x(-q) => (cq, -sq), rot_x(+q) => (cq, +sq)

    T_l_outer = _apply_rot_x_inplace(T0 @ _RG2_TF_L_OUTER, cq, -sq)
    T_l_inner_k = _apply_rot_x_inplace(T0 @ _RG2_TF_L_INNER_K, cq, -sq)
    T_l_finger = _apply_rot_x_inplace(T_l_outer @ _RG2_TF_FINGER_OFF, cq, sq)

    T_r_outer = _apply_rot_x_inplace(T0 @ _RG2_TF_R_OUTER, cq, -sq)
    T_r_inner_k = _apply_rot_x_inplace(T0 @ _RG2_TF_R_INNER_K, cq, -sq)
    T_r_finger = _apply_rot_x_inplace(T_r_outer @ _RG2_TF_FINGER_OFF, cq, sq)

    return {
        "rg2_base_link": T0,
        "rg2_left_outer_knuckle": T_l_outer,
        "rg2_right_outer_knuckle": T_r_outer,
        "rg2_left_inner_knuckle": T_l_inner_k,
        "rg2_right_inner_knuckle": T_r_inner_k,
        "rg2_left_inner_finger": T_l_finger,
        "rg2_right_inner_finger": T_r_finger,
    }


def sample_points_on_rg2_links(
    self_filter: UrdfMeshSelfFilter,
    link_transforms_base: Dict[str, np.ndarray],
    *,
    points_per_link: int = 120,
    seed: int = 42,
) -> np.ndarray:
    """Sample realistic surface points on the actual RG2 STL meshes in `base_link` (for unit/scenario tests)."""
    rng = np.random.default_rng(seed)
    all_pts: List[np.ndarray] = []
    meshes = self_filter.get_world_meshes(link_transforms_base, padding_m=0.0)
    for link_name, (verts, simplices) in meshes.items():
        if simplices.shape[0] == 0:
            continue
        tris = verts[simplices]  # (F, 3, 3)
        areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        probs = areas / max(float(areas.sum()), 1e-12)
        chosen = rng.choice(tris.shape[0], size=points_per_link, p=probs)
        r1 = np.sqrt(rng.random(points_per_link))[:, None]
        r2 = rng.random(points_per_link)[:, None]
        t_sel = tris[chosen]
        pts = (1.0 - r1) * t_sel[:, 0] + (r1 * (1.0 - r2)) * t_sel[:, 1] + (r1 * r2) * t_sel[:, 2]
        all_pts.append(pts)
    return np.vstack(all_pts) if all_pts else np.empty((0, 3), dtype=np.float64)
