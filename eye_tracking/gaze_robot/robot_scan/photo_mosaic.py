#!/usr/bin/env python3
"""Photo-like pictures of the table (straight down) and the wall (straight on), stitched from the
still photos of one scan session. No 3D map needed: every colour pixel is moved to its 3D point with
the aligned depth and the robot pose, then laid onto a flat grid.

Table picture: grid on X-Y (image right = +X, up = +Y); where several photos see the same spot,
the highest surface wins (objects stand on the table), then the photo that looks most straight down.
Wall picture: grid on Y-Z of the wall plane (seen from the robot: image right = -Y, up = +Z);
points within --wall-depth mm of the wall plane, the photo that looks most straight at the wall wins.

    .venv-map/bin/python robot_scan/photo_mosaic.py scans/<session>
    .venv-map/bin/python robot_scan/photo_mosaic.py scans/<session> --px 1.0 --table-box -50,950,-400,750

Writes <session>/mosaic/: table.png, wall.png (with a 100 mm scale grid in the margin), table_raw.png,
wall_raw.png (no grid, 1 pixel = --px mm), mosaic.json (ranges, which photos were used).
The camera mount is <session>/map/T_tcp_camera_refined.npy (from build_map.py) if it exists, else the
newest refined mount under scans/, else the team's file copied into the session.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_map import load_photos, transform  # noqa: E402

SCANS = Path(__file__).resolve().parent.parent / "scans"


def camera_mount(session):
    for f in [session / "map" / "T_tcp_camera_refined.npy"] + sorted(SCANS.glob("*/map/T_tcp_camera_refined.npy"))[::-1]:
        if f.is_file():
            return np.load(f), str(f)
    f = session / "calib" / "T_gripper2camera.npy"
    return np.load(f), str(f)


def gripper_mask(photos, min_depth, grow=25):
    """Image area of the gripper fingers: no depth or closer than min_depth in 60% of the photos (the fingers
    move with the camera, so they sit at the same pixels), grown by `grow` px to catch the mixed depth at
    their edges (flying pixels that would land on the table as streaks)."""
    # too close for the camera often reads as 0 (no depth), and the colour camera sees the finger where the
    # depth camera (15 mm beside it) sees the table behind it, so count "no depth" as finger too
    near = np.mean([p["depth"] < min_depth for p in photos], axis=0) >= 0.6
    return cv2.dilate(near.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0


def photo_points(p, X, step, args_min_depth=280.0, mask=None):
    """3D points (base frame, mm), their BGR colour and the unit view ray, for one still photo."""
    d = p["depth"][::step, ::step].astype(np.float64)
    c = p["color"][::step, ::step]
    K = p["K"]
    ok = (d > args_min_depth) & (d < 1500)                    # closer = the gripper itself
    if mask is not None:
        ok &= ~mask[::step, ::step]
    v, u = np.nonzero(ok)
    z = d[v, u]
    P = np.vstack([(u * step - K[0, 2]) * z / K[0, 0], (v * step - K[1, 2]) * z / K[1, 1], z]).T
    T = p["A"] @ X
    W = transform(T, P)
    rays = W - T[:3, 3]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return W, c[v, u], rays


def splat(keys_h, keys_v, primary, score, colors, shape):
    """One colour per pixel: highest `primary` within 8 mm wins, then the best `score`."""
    H, W = shape
    ok = (keys_h >= 0) & (keys_h < W) & (keys_v >= 0) & (keys_v < H)
    kh, kv, pr, sc, co = keys_h[ok], keys_v[ok], primary[ok], score[ok], colors[ok]
    flat = kv * W + kh
    top = np.full(H * W, -1e9)
    np.maximum.at(top, flat, pr)
    near_top = pr >= top[flat] - 8.0
    flat, sc, co = flat[near_top], sc[near_top], co[near_top]
    order = np.argsort(sc)                       # best score written last
    img = np.zeros((H * W, 3), np.uint8)
    img[flat[order]] = co[order]
    seen = np.zeros(H * W, bool)
    seen[flat] = True
    img, seen = img.reshape(H, W, 3), seen.reshape(H, W)
    # close pinholes between photo pixels (only where neighbours exist)
    hole = (~seen).astype(np.uint8)
    small = hole & (cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) == 0)
    if small.any():
        img = cv2.inpaint(img, small.astype(np.uint8), 2, cv2.INPAINT_TELEA)
    return img, seen | small.astype(bool)


def even(co, agree, sc, pick, H, W, soft=30.0, border=90.0):
    """One even picture out of photos that differ in brightness and tint. First every photo gets one gain per colour so that the
    places seen by several photos match. What is left (light falling off, shadows) is slow over the picture: that slow part is the
    average of all photos, each fading out towards its border; the detail comes from the best photo alone, so it stays sharp."""
    n = len(co)
    logs = np.log(co[:, ::7].astype(np.float32) + 4)
    use = agree[:, ::7] & (co[:, ::7].min(2) > 60) & (co[:, ::7].max(2) < 252)        # no black cables, nothing overexposed
    A, b = [np.eye(n) * 0.05], [np.zeros((n, 3))]
    for i in range(n):
        for j in range(i + 1, n):
            both = use[i] & use[j]
            if both.sum() > 300:
                row, w = np.zeros(n), np.sqrt(both.sum() / 1000.0)
                row[i], row[j] = w, -w
                A.append(row[None])
                b.append(-w * np.median(logs[i][both] - logs[j][both], axis=0)[None])
    gain = np.exp(np.clip(np.linalg.lstsq(np.vstack(A), np.vstack(b), rcond=None)[0], -0.7, 0.7))
    total, weight, detail = np.zeros((H, W, 3), np.float32), np.full((H, W, 1), 1e-6, np.float32), np.zeros((H * W, 3), np.float32)

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), soft)
    for i in range(n):
        on = agree[i].reshape(H, W)
        if not on.any():
            continue
        c = co[i].reshape(H, W, 3).astype(np.float32) * gain[i].astype(np.float32)
        slow = blur(c * on[..., None]) / np.maximum(blur(on.astype(np.float32)), 1e-3)[..., None]
        whole = cv2.morphologyEx(np.pad(on, 1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))       # pinholes are no border
        fade = np.clip(cv2.distanceTransform(whole, cv2.DIST_L2, 5)[1:-1, 1:-1] / border, 0, 1) ** 2
        w = (blur(fade * on) * (on | (whole[1:-1, 1:-1] > 0)))[..., None] + 1e-5 * on[..., None]
        total += w * slow
        weight += w
        mine = pick == i
        detail[mine] = (c - slow).reshape(-1, 3)[mine]
    return np.clip(total / weight + detail.reshape(H, W, 3), 0, 255).astype(np.uint8).reshape(-1, 3)


def consensus(parts, shape, tol=10.0, px=1.0, fill_mm=15.0):
    """parts: one (keys_h, keys_v, primary, score, colours) per photo.
    Each photo gives its own surface per pixel (largest `primary`, i.e. what that photo sees on top).
    Across photos the agreed surface is the median (with 1-2 photos: the smallest, because a cable or
    finger in front of the camera only ever adds a surface above / in front). The colour comes from the
    best-scored photo whose surface agrees within `tol` mm. Things seen by only a few photos (a hanging
    cable) are dropped; things really there (objects) are seen at the same place by many photos."""
    H, W = shape
    n = len(parts)
    hm = np.full((n, H * W), np.nan, np.float32)
    sc = np.full((n, H * W), -np.inf, np.float32)
    co = np.zeros((n, H * W, 3), np.uint8)
    for i, (kh, kv, pr, s_, c_) in enumerate(parts):
        ok = (kh >= 0) & (kh < W) & (kv >= 0) & (kv < H)
        flat = (kv * W + kh)[ok]
        order = np.argsort(pr[ok])                       # highest written last = this photo's surface
        f = flat[order]
        hm[i, f] = pr[ok][order]
        sc[i, f] = s_[ok][order]
        co[i, f] = c_[ok][order]
    cnt = np.sum(~np.isnan(hm), axis=0)
    seen = cnt > 0
    ref = np.full(H * W, np.nan, np.float32)
    many = cnt >= 3
    with np.errstate(all="ignore"):
        # 'lower' median: an actual surface value, never the average of two different surfaces
        ref[many] = np.nanquantile(hm[:, many], 0.5, axis=0, method="lower")
        few = seen & ~many
        ref[few] = np.nanmin(hm[:, few], axis=0)
    dist = np.where(np.isnan(hm), np.inf, np.abs(hm - ref))
    agree = dist < tol
    pick = np.where(agree.any(axis=0), np.argmax(np.where(agree, sc, -np.inf), axis=0), np.argmin(dist, axis=0))
    img = even(co, agree, sc, pick, H, W)
    img[~seen] = 0
    img, seen = img.reshape(H, W, 3), seen.reshape(H, W)
    # fill thin gaps (pinholes between photo pixels, and the strips hidden under the gripper fingers in every
    # photo) from their surroundings; wide unseen areas stay dark
    hole = (~seen).astype(np.uint8)
    k = max(3, int(round(fill_mm / px)) | 1)
    small = hole & (cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) == 0)
    if small.any():
        img = cv2.inpaint(img, small.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return img, seen | small.astype(bool), cnt.reshape(H, W), small, ref.reshape(H, W)


def add_grid(img, h0, h1, v0, v1, px, h_flip, h_name, v_name, title, grid=100.0):
    H, W = img.shape[:2]
    L, B, T = 60, 34, 30
    canvas = np.full((H + B + T, W + L + 16, 3), 255, np.uint8)
    canvas[T:T + H, L:L + W] = img
    font = cv2.FONT_HERSHEY_SIMPLEX
    for g in np.arange(np.ceil(h0 / grid) * grid, h1 + 1e-6, grid):
        x = L + int(((h1 - g) if h_flip else (g - h0)) / px)
        cv2.line(canvas, (x, T + H), (x, T + H + 6), (0, 0, 0), 1)
        cv2.line(canvas, (x, T), (x, T + H), (255, 255, 255), 1) if abs(g) % 500 < 1e-6 else None
        cv2.putText(canvas, f"{g:.0f}", (x - 14, T + H + 22), font, 0.42, (0, 0, 0), 1)
    for g in np.arange(np.ceil(v0 / grid) * grid, v1 + 1e-6, grid):
        y = T + int((v1 - g) / px)
        cv2.line(canvas, (L - 6, y), (L, y), (0, 0, 0), 1)
        cv2.line(canvas, (L, y), (L + W, y), (255, 255, 255), 1) if abs(g) % 500 < 1e-6 else None
        cv2.putText(canvas, f"{g:.0f}", (4, y + 4), font, 0.42, (0, 0, 0), 1)
    right = ("-" if h_flip else "+") + h_name
    cv2.putText(canvas, f"{title}: right = {right}, up = +{v_name} (mm, robot base frame)", (L, 20), font, 0.5, (0, 0, 0), 1)
    return canvas


def box_arg(text):
    v = [float(x) for x in text.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("needs 4 numbers")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--px", type=float, default=1.0, help="mm per pixel")
    ap.add_argument("--step", type=int, default=1, help="use every Nth photo pixel (2 = faster)")
    ap.add_argument("--min-depth", type=float, default=280.0,
                    help="ignore depth closer than this (mm): the gripper fingers and cables near the camera")
    ap.add_argument("--gripper-grow", type=int, default=25,
                    help="grow the gripper-finger image area by this many px (negative = do not mask)")
    ap.add_argument("--fill-mm", type=float, default=15.0, help="fill unseen gaps narrower than this from around them (mm)")
    ap.add_argument("--table-box", type=box_arg, default=None, metavar="x0,x1,y0,y1",
                    help="table picture range (mm); default: what the photos saw near the table height")
    ap.add_argument("--table-max-angle", type=float, default=75.0,
                    help="table picture: only pixels seen within this angle of straight down (deg)")
    ap.add_argument("--wall-max-angle", type=float, default=60.0,
                    help="wall picture: only pixels seen within this angle of straight at the wall (deg)")
    ap.add_argument("--table-max-height", type=float, default=300.0, help="table picture: ignore points this far above the table (mm)")
    ap.add_argument("--wall-x", type=float, default=None, help="wall plane x (mm); default from map/report.json or a fit")
    ap.add_argument("--wall-depth", type=float, default=60.0, help="wall picture: points within this distance of the wall (mm)")
    ap.add_argument("--wall-box", type=box_arg, default=None, metavar="y0,y1,z0,z1", help="wall picture range (mm)")
    args = ap.parse_args()
    table_only = None
    ws = Path(__file__).resolve().parent / "workspace.json"
    if ws.exists():                                   # the workspace is fixed: same picture ranges every scan
        w = json.loads(ws.read_text())
        table_only = None if args.table_box else w.get("table_box_mm")
        args.table_box = args.table_box or w.get("map_box_mm") or table_only
        args.wall_box = args.wall_box or w.get("wall_box_mm")
        args.wall_x = args.wall_x if args.wall_x is not None else w.get("wall_x_mm")
    session = Path(args.session)
    out = session / "mosaic"
    out.mkdir(exist_ok=True)
    X, mount_file = camera_mount(session)
    photos = load_photos(session)
    print(f"{len(photos)} photos, camera mount {mount_file}")

    mask = gripper_mask(photos, args.min_depth, args.gripper_grow) if args.gripper_grow >= 0 else None
    if mask is not None:
        print(f"gripper area left out: {mask.mean():.1%} of each photo")
        cv2.imwrite(str(out / "gripper_mask.png"), mask.astype(np.uint8) * 255)
    data = [photo_points(p, X, args.step, args.min_depth, mask) for p in photos]
    allW = np.concatenate([w for w, _, _ in data])
    near = allW[np.linalg.norm(allW[:, :2], axis=1) < 1200]
    hist, edges = np.histogram(near[:, 2], bins=np.arange(-300, 300, 2.0))
    table_z = float(edges[np.argmax(hist)] + 1.0)
    print(f"table height {table_z:.1f} mm")
    info = {"session": session.name, "camera_mount": mount_file, "px_mm": args.px, "table_z_mm": table_z}

    # ---------------- table, straight down
    sel = [(w, c, r) for w, c, r in data]
    W = np.concatenate([w for w, _, _ in sel]); C = np.concatenate([c for _, c, _ in sel])
    Rz = np.concatenate([r for _, _, r in sel])[:, 2]
    keep = (W[:, 2] > table_z - 20) & (W[:, 2] < table_z + args.table_max_height)
    if args.table_box:
        x0, x1, y0, y1 = args.table_box
    else:
        flat = keep & (np.abs(W[:, 2] - table_z) < 10) & (-Rz > np.cos(np.radians(60)))  # not other desks seen sideways
        x0, x1 = np.percentile(W[flat, 0], [0.2, 99.8]); y0, y1 = np.percentile(W[flat, 1], [0.2, 99.8])
        x0, x1, y0, y1 = np.floor(x0 / 10) * 10, np.ceil(x1 / 10) * 10, np.floor(y0 / 10) * 10, np.ceil(y1 / 10) * 10
    shape = (int((y1 - y0) / args.px) + 1, int((x1 - x0) / args.px) + 1)
    parts = []
    for w, c, r in data:
        flattest = np.full(len(w), args.table_max_angle)
        if table_only:                                       # beside the table: only seen from the side so far, take that too
            flattest[w[:, 1] > table_only[3] + 20] = max(85.0, args.table_max_angle)
        m = (w[:, 2] > table_z - 20) & (w[:, 2] < table_z + args.table_max_height) & (-r[:, 2] > np.cos(np.radians(flattest)))
        parts.append((((w[m, 0] - x0) / args.px).astype(int), ((y1 - w[m, 1]) / args.px).astype(int),
                      w[m, 2], -r[m, 2], c[m]))              # -ray z: straight down = 1
    img, seen, cnt, filled, high = consensus(parts, shape, px=args.px, fill_mm=args.fill_mm)
    img[~seen] = (40, 40, 40)
    cv2.imwrite(str(out / "table_raw.png"), img)
    np.save(out / "table_height.npy", high.astype(np.float32))         # mm, base frame; NaN = not seen
    cv2.imwrite(str(out / "table.png"), add_grid(img, x0, x1, y0, y1, args.px, False, "X", "Y", "table, from above"))
    on = seen                                                # how much of the table itself was seen, without the space beside it
    if table_only:
        a, b, c, d = table_only
        on = seen[int(max(0, y1 - d) / args.px):int((y1 - c) / args.px) + 1, int(max(0, a - x0) / args.px):int((b - x0) / args.px) + 1]
    info["table"] = {"x_mm": [x0, x1], "y_mm": [y0, y1], "covered": float(on.mean()), "filled": float(filled.mean()),
                     "photos_per_pixel_median": float(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0}
    print(f"table picture x {x0:.0f}..{x1:.0f}, y {y0:.0f}..{y1:.0f} mm, {shape[1]}x{shape[0]} px, covered {seen.mean():.0%}")

    # ---------------- wall, straight on
    wall_x = args.wall_x
    rep_f = session / "map" / "report.json"
    if wall_x is None and rep_f.exists():
        walls = [w for w in json.loads(rep_f.read_text()).get("map", {}).get("walls", []) if w.get("kind") == "wall"]
        wall_x = walls[0]["x_mm_median"] if walls else None
    if wall_x is None:
        far = allW[(allW[:, 0] > 600) & (allW[:, 2] > table_z + 40)]
        if len(far) > 5000:
            hist, edges = np.histogram(far[:, 0], bins=np.arange(600, 1500, 2.0))
            wall_x = float(edges[np.argmax(hist)] + 1.0)
    if wall_x is None:
        print("no wall found; wall picture skipped")
    else:
        Rx = np.concatenate([r for _, _, r in sel])[:, 0]
        keep = (np.abs(W[:, 0] - wall_x) < args.wall_depth) & (W[:, 2] > table_z - 20)
        keep &= Rx > np.cos(np.radians(args.wall_max_angle))
        if args.wall_box:
            y0w, y1w, z0w, z1w = args.wall_box
        else:
            y0w, y1w = np.percentile(W[keep, 1], [0.2, 99.8]); z0w, z1w = table_z - 20, np.percentile(W[keep, 2], 99.8)
            y0w, y1w, z1w = np.floor(y0w / 10) * 10, np.ceil(y1w / 10) * 10, np.ceil(z1w / 10) * 10
        shape = (int((z1w - z0w) / args.px) + 1, int((y1w - y0w) / args.px) + 1)
        parts = []
        for w, c, r in data:
            m = (np.abs(w[:, 0] - wall_x) < args.wall_depth) & (w[:, 2] > table_z - 20) & (r[:, 0] > np.cos(np.radians(args.wall_max_angle)))
            # primary: nearness to the robot (things in front of the wall), score: how head-on the photo looks
            parts.append((((y1w - w[m, 1]) / args.px).astype(int), ((z1w - w[m, 2]) / args.px).astype(int),
                          -w[m, 0], r[m, 0], c[m]))
        img, seen, cnt, filled, _ = consensus(parts, shape, px=args.px, fill_mm=args.fill_mm)
        img[~seen] = (40, 40, 40)
        cv2.imwrite(str(out / "wall_raw.png"), img)
        cv2.imwrite(str(out / "wall.png"), add_grid(img, y0w, y1w, z0w, z1w, args.px, True, "Y", "Z",
                                                    f"wall at x {wall_x:.0f} mm, seen from the robot"))
        info["wall"] = {"x_mm": wall_x, "y_mm": [y0w, y1w], "z_mm": [z0w, z1w], "covered": float(seen.mean())}
        print(f"wall picture at x {wall_x:.0f}: y {y0w:.0f}..{y1w:.0f}, z {z0w:.0f}..{z1w:.0f} mm, covered {seen.mean():.0%}")
    # ---------------- look photos (raised arm, camera facing forward): one strip, left to right as seen from the robot
    looks = [p for p in photos if p["label"].startswith("look") and not re.fullmatch(r"look user \d+", p["label"])]
    if looks:
        tiles = []
        for p in looks:
            T = p["A"] @ X
            img = np.ascontiguousarray(p["color"])
            right, down = T[:3, 0], T[:3, 1]
            k = int(np.argmax([-down[2], right[2], down[2], -right[2]]))   # which image direction points up
            img = [img, cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), cv2.rotate(img, cv2.ROTATE_180),
                   cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)][k]
            d = T[:3, 2]
            head = float(np.degrees(np.arctan2(d[1], d[0])))
            img = cv2.copyMakeBorder(img, 34, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(img, f"{p['label']}  (heading {head:+.0f} deg)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append((-head, img))
        tiles.sort(key=lambda t: t[0])
        h = max(t.shape[0] for _, t in tiles)
        strip = np.hstack([cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                           for _, t in tiles])
        cv2.imwrite(str(out / "look.png"), strip)
        info["look"] = {"photos": [p["label"] for p in looks]}
        print(f"look strip: {len(looks)} photos (left = +Y side, right = -Y side, the user's side)")
    (out / "mosaic.json").write_text(json.dumps(info, indent=1, default=float))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
