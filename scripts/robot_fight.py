"""ロボット格闘ゲーム (骨格): 実在ロボを土俵で操作して AI と対戦.

- interactive: `mujoco.viewer` + キーボードで自機を操作 (要ディスプレイ + 人)。
    W/S=前後  A/D=旋回  Space=しゃがみ  X=停止  R=リセット  Esc=終了
- demo: 台本化した操作で同一エンジンを headless 実行 (+ 任意 GIF)。ディスプレイ
    無しで「操作コマンド→制御→土俵で勝敗」の全ループを検証できる。

CPU 期の到達点=ゲームループ・入力・土俵・簡易操作の骨格。本格 AI 対戦は GPU 後
([[project_gaitlab_derivative_plan_2026_07_03]] / [[reference_mujoco_menagerie_robot_sumo_2026_07_05]])。

例:
  # 検証 (headless, GIF 化)
  MUJOCO_GL=glfw PYTHONPATH=. python scripts/robot_fight.py --demo \
      --out results/gifs/robot_fight_demo.gif
  # 対戦 (要ディスプレイ)
  PYTHONPATH=. python scripts/robot_fight.py --player go2 --ai go2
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
from gaitlab.arena.gaits import SteerableDriveController, SumoDriveController  # noqa: E402
from gaitlab.arena.match import MatchEngine  # noqa: E402
from gaitlab.arena.pd_control import PDController  # noqa: E402


def build_fight(player: str, ai: str, ring: float, ai_aggr: float = 1.0):
    """自機(A, 操作可能) vs AI(B) の土俵を用意し (engine, player_ctrl) を返す."""
    sp, sa = robots.get(player), robots.get(ai)
    placements = [(sp, "A_", -0.5, 0.0, 0.0), (sa, "B_", 0.5, 0.0, 180.0)]
    _, arena = build_arena(placements, ring_radius=ring)
    player_ctrl = SteerableDriveController()
    controllers = {"A_": player_ctrl, "B_": SumoDriveController(aggression=ai_aggr)}
    eng = MatchEngine(arena, controllers=controllers, pd=PDController(kp=60, kd=1.5))
    return eng, player_ctrl


def run_demo(player: str, ai: str, ring: float, out_gif: str | None, tmax: float) -> int:
    """台本操作で headless 実行 (+ GIF)。ゲームループの検証用."""
    eng, pc = build_fight(player, ai, ring, ai_aggr=0.7)

    def script(t: float) -> None:
        # 0-1s 前進 → 1-1.5s 右旋回 → 以降 前進フルで押し込む
        if t < 1.0:
            pc.forward, pc.turn = 1.0, 0.0
        elif t < 1.5:
            pc.forward, pc.turn = 0.6, 0.5
        else:
            pc.forward, pc.turn, pc.crouch = 1.0, 0.0, 0.05

    if out_gif:
        from gaitlab.arena.render import render_match  # noqa: PLC0415

        # render_match は engine を駆動するが、台本は controller 内部状態で反映するため
        # step ごとに script を当てる薄いラッパで engine.step を包む
        orig_step = eng.step

        def stepped() -> None:
            script(eng.t)
            orig_step()

        eng.step = stepped  # type: ignore[method-assign]
        res, nf = render_match(eng, out_gif, max_time=tmax)
        size = Path(out_gif).stat().st_size / 1e6
        print(f"[demo] winner={res.winner} reason={res.reason} t={res.time:.1f}s")
        print(f"[gif] {out_gif} ({nf} frames, {size:.2f} MB)")
        return 0

    eng.reset()
    n = int(tmax / eng.arena.model.opt.timestep)
    res = None
    for _ in range(n):
        script(eng.t)
        eng.step()
        res = eng.check(tmax)
        if res is not None:
            break
    if res is None:
        res = eng._judge("timeout")
    print(f"[demo] winner={res.winner} reason={res.reason} t={res.time:.1f}s")
    return 0


def run_interactive(player: str, ai: str, ring: float, tmax: float) -> int:
    """mujoco.viewer + キーボードで対戦 (要ディスプレイ + 人)."""
    try:
        import mujoco.viewer  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        print(f"[error] mujoco.viewer 不可 ({e})。--demo を使ってください。")
        return 1

    eng, pc = build_fight(player, ai, ring)
    eng.reset()
    m, d = eng.arena.model, eng.data

    def key_cb(keycode: int) -> None:
        ch = chr(keycode) if 0 <= keycode < 0x110000 else ""
        if ch in ("W", "w"):
            pc.forward = 1.0
        elif ch in ("S", "s"):
            pc.forward = -1.0
        elif ch in ("X", "x"):
            pc.forward, pc.turn = 0.0, 0.0
        elif ch in ("A", "a"):
            pc.turn = 0.6
        elif ch in ("D", "d"):
            pc.turn = -0.6
        elif ch == " ":
            pc.crouch = 0.10 if pc.crouch == 0 else 0.0
        elif ch in ("R", "r"):
            eng.reset()

    print("操作: W/S=前後  A/D=旋回  Space=しゃがみ  X=停止  R=リセット")
    with mujoco.viewer.launch_passive(m, d, key_callback=key_cb) as viewer:
        n = int(tmax / m.opt.timestep)
        for _ in range(n):
            if not viewer.is_running():
                break
            eng.step()
            viewer.sync()
            res = eng.check(tmax)
            if res is not None:
                print(f"[result] winner={res.winner} reason={res.reason} t={res.time:.1f}s")
                # 決着後もしばらく観戦できるよう break しない
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ロボット格闘ゲーム (骨格)")
    ap.add_argument("--player", default="go2")
    ap.add_argument("--ai", default="go2")
    ap.add_argument("--ring", type=float, default=1.1)
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--demo", action="store_true", help="台本操作で headless 検証")
    ap.add_argument("--out", default=None, help="demo 時の GIF 出力先")
    args = ap.parse_args()

    if args.demo:
        return run_demo(args.player, args.ai, args.ring, args.out, args.time)
    return run_interactive(args.player, args.ai, args.ring, args.time)


if __name__ == "__main__":
    raise SystemExit(main())
