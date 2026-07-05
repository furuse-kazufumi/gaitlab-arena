"""全機種ロスター: 対応する実機ロボ(四足 + 産業用アーム)を一堂に並べて描画.

「このフレームワークで動かせる実機ロボ全部」を 1 枚(GIF)で見せる集合写真。
四足は立位(Hold)、アームは軽い作業動作。カメラをゆっくり回す。

例:
  MUJOCO_GL=glfw PYTHONPATH=. python scripts/robot_roster.py \
      --out results/gifs/robot_roster.gif
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gaitlab.arena import robots  # noqa: E402
from gaitlab.arena.build import build_arena  # noqa: E402
from gaitlab.arena.gaits import ArmMotionController, HoldController  # noqa: E402
from gaitlab.arena.match import MatchEngine  # noqa: E402
from gaitlab.arena.pd_control import PDController  # noqa: E402

# ロスターに並べる機体 (在るものだけ使う)
QUADRUPEDS = ["go2", "go1", "a1", "anymal_c", "spot"]
ARMS = ["franka", "ur5e", "iiwa14", "kinova"]
_PREFIX = "ABCDEFGHIJKLMNOP"


def _row(names, y, dx):
    n = len(names)
    x0 = -dx * (n - 1) / 2.0
    return [(names[i], x0 + i * dx, y) for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser(description="全機種ロスター(集合)")
    ap.add_argument("--out", default="results/gifs/robot_roster.gif")
    ap.add_argument("--time", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=760)
    ap.add_argument("--height", type=int, default=420)
    ap.add_argument("--fps", type=int, default=18)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    quads = [n for n in QUADRUPEDS if n in robots.available()]
    arms = [n for n in ARMS if n in robots.available()]
    placements, controllers = [], {}
    idx = 0
    for name, x, y in _row(quads, 1.4, 1.25):
        pfx = _PREFIX[idx] + "_"
        placements.append((robots.get(name), pfx, x, y, -90.0))  # カメラ側を向く
        controllers[pfx] = HoldController()
        idx += 1
    for j, (name, x, y) in enumerate(_row(arms, -1.4, 1.3)):
        pfx = _PREFIX[idx] + "_"
        placements.append((robots.get(name), pfx, x, y, 0.0))
        controllers[pfx] = ArmMotionController(period=5.0, amplitude=0.4, phase0=j * 0.9)
        idx += 1

    model, arena = build_arena(placements, dohyo=False)
    print(f"[roster] 四足={quads} アーム={arms}  計{len(placements)}体  nu={model.nu}")

    eng = MatchEngine(arena, controllers=controllers,
                      pd=PDController(kp=80, kd=2.0), settle_time=0.0)
    if args.headless:
        for _ in range(int(args.time / model.opt.timestep)):
            eng.step()
        print(f"[done] t={eng.t:.1f}s")
        return 0

    from gaitlab.arena.render import render_match  # noqa: PLC0415

    _res, nframes = render_match(
        eng, args.out, max_time=args.time, width=args.width, height=args.height,
        fps=args.fps, azimuth=90.0, elevation=-24.0, orbit=32.0,
        cam_dist=7.5, lookat_z=0.45, hold_after=0.2, max_colors=72,
    )
    size = Path(args.out).stat().st_size / 1e6
    print(f"[gif] {args.out}  ({nframes} frames, {size:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
