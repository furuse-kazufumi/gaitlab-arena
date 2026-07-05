"""ロボット相撲: 実在ロボ (Menagerie) 2 体を土俵で戦わせ、結果表示 + GIF 化.

例:
  # Go2 vs Go2 (強弱差で決着) を GIF 化
  MUJOCO_GL=glfw PYTHONPATH=. python scripts/sumo_match.py \
      --a go2 --b go2 --aggr-a 1.4 --aggr-b 0.7 --ring 1.0 \
      --out results/gifs/sumo_go2.gif

  # 描画なし (速い): 結果だけ
  PYTHONPATH=. python scripts/sumo_match.py --a go2 --b go2 --headless

ロボ一覧:  python scripts/sumo_match.py --list
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")  # 描画前に必須 (Windows offscreen)

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gaitlab.arena import robots  # noqa: E402
from gaitlab.arena.build import build_arena  # noqa: E402
from gaitlab.arena.gaits import SumoDriveController  # noqa: E402
from gaitlab.arena.match import MatchEngine  # noqa: E402
from gaitlab.arena.pd_control import PDController  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="実在ロボの相撲 (土俵押し出し)")
    ap.add_argument("--a", default="go2", help="A 側ロボ名")
    ap.add_argument("--b", default="go2", help="B 側ロボ名")
    ap.add_argument("--aggr-a", type=float, default=1.4, help="A の押し強さ")
    ap.add_argument("--aggr-b", type=float, default=0.7, help="B の押し強さ")
    ap.add_argument("--ring", type=float, default=1.0, help="土俵半径[m]")
    ap.add_argument("--spawn", type=float, default=0.45, help="中心からの出生距離[m]")
    ap.add_argument("--time", type=float, default=15.0, help="最大試合時間[s]")
    ap.add_argument("--kp", type=float, default=60.0)
    ap.add_argument("--kd", type=float, default=1.5)
    ap.add_argument("--out", default="results/gifs/sumo.gif", help="GIF 出力先")
    ap.add_argument("--headless", action="store_true", help="描画せず結果のみ")
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=460)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--list", action="store_true", help="利用可能ロボを表示して終了")
    args = ap.parse_args()

    if args.list:
        print("available robots:", ", ".join(robots.available()))
        return 0

    spec_a = robots.get(args.a)
    spec_b = robots.get(args.b)
    placements = [
        (spec_a, "A_", -args.spawn, 0.0, 0.0),
        (spec_b, "B_", args.spawn, 0.0, 180.0),
    ]
    model, arena = build_arena(placements, ring_radius=args.ring)
    pd = PDController(kp=args.kp, kd=args.kd)
    controllers = {
        "A_": SumoDriveController(aggression=args.aggr_a),
        "B_": SumoDriveController(aggression=args.aggr_b),
    }
    print(f"[arena] {args.a} vs {args.b}  ring={args.ring}m  nu={model.nu}")

    if args.headless:
        eng = MatchEngine(arena, controllers=controllers, pd=pd)
        res = eng.run(max_time=args.time)
        print(f"[result] winner={res.winner} reason={res.reason} t={res.time:.1f}s")
        return 0

    from gaitlab.arena.render import render_match  # noqa: PLC0415  (描画時のみ)

    eng = MatchEngine(arena, controllers=controllers, pd=pd)
    res, nframes = render_match(
        eng, args.out, max_time=args.time,
        width=args.width, height=args.height, fps=args.fps,
    )
    size_mb = Path(args.out).stat().st_size / 1e6
    print(f"[result] winner={res.winner} reason={res.reason} t={res.time:.1f}s")
    print(f"[gif] {args.out}  ({nframes} frames, {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
