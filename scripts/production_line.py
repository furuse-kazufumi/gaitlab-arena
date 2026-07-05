"""生産ライン: 産業用アーム(Menagerie)を並べて作業動作させ GIF 化.

FullSense の最終目標 =「生産ライン上のロボットを AI で動かす」への土台。実在の
産業用アーム(Franka / UR5e / KUKA iiwa / Kinova)を固定ベースで並べ、開ループの
作業動作(ArmMotionController)で動かす。ここでは動作は開ループだが、同じ
RobotIndex/MatchEngine 基盤の上に載るので、後段で AI 制御(学習/タスク計画)へ
差し替えられる。

例:
  # 4 台混在の生産ラインを GIF 化
  MUJOCO_GL=glfw PYTHONPATH=. python scripts/production_line.py \
      --arms franka ur5e iiwa14 kinova --out results/gifs/production_line.gif
  # 同一機種を並べる
  PYTHONPATH=. python scripts/production_line.py --arms franka franka franka --headless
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
from gaitlab.arena.gaits import ArmMotionController  # noqa: E402
from gaitlab.arena.match import MatchEngine  # noqa: E402
from gaitlab.arena.pd_control import PDController  # noqa: E402

_PREFIX = ["A_", "B_", "C_", "D_", "E_", "F_"]


def main() -> int:
    ap = argparse.ArgumentParser(description="産業用アームの生産ライン(作業動作)")
    ap.add_argument("--arms", nargs="+", default=["franka", "ur5e", "iiwa14", "kinova"],
                    help="並べるアーム名 (例: franka ur5e iiwa14 kinova)")
    ap.add_argument("--spacing", type=float, default=0.9, help="アーム間隔[m]")
    ap.add_argument("--period", type=float, default=4.0, help="作業動作の周期[s]")
    ap.add_argument("--amplitude", type=float, default=0.5, help="関節振幅[rad]")
    ap.add_argument("--time", type=float, default=8.0)
    ap.add_argument("--out", default="results/gifs/production_line.gif")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=420)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    arm_names = [n for n, s in robots.REGISTRY.items() if s.is_arm]
    if args.list:
        print("available arms:", ", ".join(n for n in arm_names if robots.REGISTRY[n].exists()))
        return 0

    n = len(args.arms)
    x0 = -args.spacing * (n - 1) / 2.0
    placements = []
    controllers = {}
    for i, name in enumerate(args.arms):
        spec = robots.get(name)
        if not spec.is_arm:
            print(f"[warn] '{name}' はアームではありません。スキップ。")
            continue
        pfx = _PREFIX[i % len(_PREFIX)]
        placements.append((spec, pfx, x0 + i * args.spacing, 0.0, 0.0))
        # 個体ごとに初期位相をずらしてラインが波打つように
        controllers[pfx] = ArmMotionController(
            period=args.period, amplitude=args.amplitude, phase0=i * 0.7
        )

    model, arena = build_arena(placements, dohyo=False)
    print(f"[line] {' + '.join(args.arms)}  arms={len(placements)}  nu={model.nu}")

    eng = MatchEngine(arena, controllers=controllers, pd=PDController(kp=80, kd=2.0),
                      settle_time=0.0)
    if args.headless:
        for _ in range(int(args.time / model.opt.timestep)):
            eng.step()
        print(f"[done] t={eng.t:.1f}s (headless, no render)")
        return 0

    from gaitlab.arena.render import render_match  # noqa: PLC0415

    span = args.spacing * max(n - 1, 1) + 1.0
    _res, nframes = render_match(
        eng, args.out, max_time=args.time, width=args.width, height=args.height,
        fps=args.fps, azimuth=125.0, elevation=-20.0, orbit=10.0,
        cam_dist=max(2.8, 1.05 * span), lookat_z=0.5, hold_after=0.3,
        max_colors=80,
    )
    size = Path(args.out).stat().st_size / 1e6
    print(f"[gif] {args.out}  ({nframes} frames, {size:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
