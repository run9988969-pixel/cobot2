#!/usr/bin/env python3
"""Look at a 3D map in the browser and choose the workspace box.

Makes <map folder>/viewer/ (points thinned to a voxel grid, three.js copied from the local
hyeopdong-1 monitor) and serves it on http://127.0.0.1:<port> (this computer only, nothing
leaves it). In the page: drag to turn, right-drag to move, wheel to zoom; colour by height or
by camera colour; set the box with the number fields; the page shows the --box text for
build_map.py.

    .venv-map/bin/python robot_scan/view_map.py scans/<session>/map_full
    .venv-map/bin/python robot_scan/view_map.py scans/<session>/map_full --voxel 6 --radius 2000
"""
import argparse
import http.server
import json
import shutil
import socketserver
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path

import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "third_party/hyeopdong-1/src/m0609_monitor/m0609_monitor/web_static/vendor"

PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>3D 지도 - 작업 공간 상자</title>
<style>
 body{margin:0;font:14px sans-serif;background:#111;color:#eee;overflow:hidden}
 #ui{position:absolute;top:8px;left:8px;background:rgba(20,20,20,.88);padding:10px 12px;border-radius:6px;width:330px}
 #ui h3{margin:0 0 6px;font-size:15px} label{display:inline-block;width:18px}
 input[type=number]{width:70px;background:#222;color:#fff;border:1px solid #555;border-radius:3px;padding:2px}
 button{background:#333;color:#eee;border:1px solid #666;border-radius:4px;padding:3px 8px;margin:2px 2px 2px 0;cursor:pointer}
 button.on{background:#2b6cb0;border-color:#4a90d9}
 #box{font-family:monospace;background:#000;padding:6px;margin-top:6px;user-select:all;word-break:break-all}
 .row{margin:3px 0} small{color:#aaa}
 #legend{position:absolute;bottom:10px;left:8px;background:rgba(20,20,20,.88);padding:6px 10px;border-radius:6px}
 #bar{width:300px;height:12px}
</style></head><body>
<div id="ui">
 <h3>작업 공간 상자 (mm, 로봇 베이스 기준)</h3>
 <div class="row"><label>X</label><input id="x0" type="number" step="10"> ~ <input id="x1" type="number" step="10"></div>
 <div class="row"><label>Y</label><input id="y0" type="number" step="10"> ~ <input id="y1" type="number" step="10"></div>
 <div class="row"><label>Z</label><input id="z0" type="number" step="10"> ~ <input id="z1" type="number" step="10"></div>
 <div class="row">
  <button id="outside">상자 밖 흐리게</button><button id="hide">상자 밖 숨기기</button><button id="none">모두 보기</button>
 </div>
 <div class="row">색: <button id="cHeight" class="on">높이</button><button id="cColor">카메라 색</button></div>
 <div class="row">보기: <button data-v="top">위</button><button data-v="front">로봇→벽</button><button data-v="side">옆(-Y)</button><button data-v="iso">입체</button></div>
 <div class="row"><button id="eye">시선 높이 85cm 면</button> <small>빨강 X, 초록 Y, 파랑 Z / 격자 100mm</small></div>
 <div>build_map.py에 줄 값:</div><div id="box"></div>
 <small>상자 안 점 <span id="count"></span>개</small>
</div>
<div id="legend">높이 <span id="lo"></span> mm <canvas id="bar"></canvas> <span id="hi"></span> mm</div>
<script type="module">
import * as THREE from './three.module.min.js';
import {OrbitControls} from './OrbitControls.js';
const meta = await (await fetch('meta.json')).json();
const buf = await (await fetch('points.bin')).arrayBuffer();
const n = meta.count, P = new Float32Array(buf, 0, n * 3), C = new Uint8Array(buf, n * 12, n * 3);
const scene = new THREE.Scene(); scene.background = new THREE.Color('#111');
const cam = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 10, 20000); cam.up.set(0, 0, 1);
const ren = new THREE.WebGLRenderer({antialias: true}); ren.setSize(innerWidth, innerHeight); ren.setPixelRatio(devicePixelRatio);
document.body.appendChild(ren.domElement);
const ctl = new OrbitControls(cam, ren.domElement);
const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(P, 3));
const col = new Float32Array(n * 3); geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
const pts = new THREE.Points(geo, new THREE.PointsMaterial({size: meta.voxel * 1.3, vertexColors: true}));
scene.add(pts);
// grid on the table plane, axes at the robot base
const g = new THREE.GridHelper(4000, 40, 0x666666, 0x333333); g.rotation.x = Math.PI / 2; g.position.z = meta.table_z; scene.add(g);
scene.add(new THREE.AxesHelper(300));
const boxMesh = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)), new THREE.LineBasicMaterial({color: 0xffff00}));
scene.add(boxMesh);
const eye = new THREE.Mesh(new THREE.PlaneGeometry(3000, 3000), new THREE.MeshBasicMaterial({color: 0xff4444, transparent: true, opacity: .15, side: THREE.DoubleSide, depthWrite: false}));
eye.position.z = meta.table_z + 850; eye.visible = false; scene.add(eye);
const lo = meta.height_range[0], hi = meta.height_range[1];
function turbo(t) {  // Turbo colormap, polynomial fit by A. Mikhailov (Google)
  t = Math.min(1, Math.max(0, t));
  const r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const gg = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [r, gg, b].map(v => Math.min(1, Math.max(0, v)));
}
let colorMode = 'height', outsideMode = 'dim';
const ids = ['x0', 'x1', 'y0', 'y1', 'z0', 'z1'], el = id => document.getElementById(id);
ids.forEach((k, i) => { el(k).value = meta.box[i]; el(k).oninput = update; });
function update() {
  const b = ids.map(k => parseFloat(el(k).value));
  boxMesh.scale.set(b[1] - b[0], b[3] - b[2], b[5] - b[4]);
  boxMesh.position.set((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2);
  let inside = 0;
  for (let i = 0; i < n; i++) {
    const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
    const inBox = x >= b[0] && x <= b[1] && y >= b[2] && y <= b[3] && z >= b[4] && z <= b[5];
    inside += inBox;
    let c = colorMode === 'height' ? turbo((z - lo) / (hi - lo)) : [C[3 * i] / 255, C[3 * i + 1] / 255, C[3 * i + 2] / 255];
    if (!inBox && outsideMode === 'dim') c = c.map(v => v * 0.18);
    if (!inBox && outsideMode === 'hide') c = [0.067, 0.067, 0.067];
    col[3 * i] = c[0]; col[3 * i + 1] = c[1]; col[3 * i + 2] = c[2];
  }
  geo.attributes.color.needsUpdate = true;
  el('box').textContent = '--box ' + b.map(v => Math.round(v)).join(',');
  el('count').textContent = inside.toLocaleString();
}
const setOn = (on, off) => { on.classList.add('on'); off.forEach(o => o.classList.remove('on')); };
el('outside').onclick = () => { outsideMode = 'dim'; setOn(el('outside'), [el('hide'), el('none')]); update(); };
el('hide').onclick = () => { outsideMode = 'hide'; setOn(el('hide'), [el('outside'), el('none')]); update(); };
el('none').onclick = () => { outsideMode = 'none'; setOn(el('none'), [el('outside'), el('hide')]); update(); };
el('cHeight').onclick = () => { colorMode = 'height'; setOn(el('cHeight'), [el('cColor')]); update(); };
el('cColor').onclick = () => { colorMode = 'color'; setOn(el('cColor'), [el('cHeight')]); update(); };
el('eye').onclick = () => { eye.visible = !eye.visible; el('eye').classList.toggle('on', eye.visible); };
el('outside').classList.add('on');
const c0 = meta.center;
const views = {top: [[c0[0], c0[1] - 1, c0[2] + 3500]], front: [[c0[0] - 3000, c0[1], c0[2] + 300]],
               side: [[c0[0], c0[1] - 3500, c0[2] + 300]], iso: [[c0[0] - 1800, c0[1] - 2200, c0[2] + 1800]]};
function view(k) { cam.position.set(...views[k][0]); ctl.target.set(...c0); ctl.update(); }
document.querySelectorAll('button[data-v]').forEach(b => b.onclick = () => view(b.dataset.v));
view('iso');
// legend
const bar = el('bar'), bc = bar.getContext('2d'); bar.width = 300; bar.height = 12;
for (let i = 0; i < 300; i++) { const c = turbo(i / 299); bc.fillStyle = `rgb(${c.map(v => v * 255 | 0)})`; bc.fillRect(i, 0, 1, 12); }
el('lo').textContent = Math.round(lo); el('hi').textContent = Math.round(hi);
update();
addEventListener('resize', () => { cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); ren.setSize(innerWidth, innerHeight); });
ren.setAnimationLoop(() => ren.render(scene, cam));
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir", help="folder with cloud.ply and report.json (e.g. scans/<session>/map_full)")
    ap.add_argument("--voxel", type=float, default=8.0, help="thin the points to this grid (mm)")
    ap.add_argument("--radius", type=float, default=2500.0, help="drop points farther than this from the base (mm)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-serve", action="store_true", help="only write the viewer folder")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = ap.parse_args()
    src = Path(args.map_dir)
    pc = o3d.io.read_point_cloud(str(src / "cloud.ply"))
    n0 = len(pc.points)
    pc = pc.voxel_down_sample(args.voxel)
    P = np.asarray(pc.points)
    keep = np.linalg.norm(P[:, :2], axis=1) < args.radius
    P = P[keep].astype(np.float32)
    C = (np.asarray(pc.colors)[keep] * 255).clip(0, 255).astype(np.uint8)
    rep = json.loads((src / "report.json").read_text()) if (src / "report.json").exists() else {}
    tz = rep.get("map", {}).get("topdown", {}).get("table_z_mm", 0.0)
    walls = [w for w in rep.get("map", {}).get("walls", []) if w.get("kind") == "wall"]
    box = rep.get("map", {}).get("box_mm") or [-100, (walls[0]["x_mm_median"] + 30) if walls else 1000, -450, 750, tz - 20, tz + 900]
    lo, hi = np.percentile(P[:, 2], [1, 99])
    out = src / "viewer"
    out.mkdir(exist_ok=True)
    (out / "points.bin").write_bytes(P.tobytes() + C.tobytes())
    (out / "meta.json").write_text(json.dumps({
        "count": int(len(P)), "voxel": args.voxel, "table_z": tz, "box": [float(v) for v in box],
        "height_range": [float(lo), float(hi)], "center": [450.0, 100.0, float(tz) + 200.0], "source": str(src)}))
    (out / "index.html").write_text(PAGE, encoding="utf-8")
    if not VENDOR.is_dir():
        sys.exit(f"three.js not found in {VENDOR}")
    for f in ("three.module.min.js", "OrbitControls.js", "three.LICENSE.txt"):
        shutil.copy(VENDOR / f, out / f)
    print(f"{n0} points -> {len(P)} shown (voxel {args.voxel:g} mm, within {args.radius:g} mm of the base); {out}")
    if args.no_serve:
        return
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(out))
    handler.log_message = lambda *a, **k: None
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/index.html"
        print(f"open {url}   (Ctrl+C to stop)")
        if not args.no_open:
            threading.Timer(0.5, lambda: subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL,
                                                          stderr=subprocess.DEVNULL)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
