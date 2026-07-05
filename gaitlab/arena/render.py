"""試合 (MatchEngine) を GIF 化する.

survey 検証済みレシピ: MUJOCO_GL=glfw を import 前に設定、Renderer(model, H, W)、
カメラは azimuth135/elev-30/dist~3.2R/lookat=[0,0,top_z] 固定 + ゆるいオービット。
決着後も hold_after 秒だけ描画して余韻を残す。
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")  # Windows offscreen (import 前必須)

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from gaitlab.arena.match import MatchEngine, MatchResult  # noqa: E402


def save_gif(frames: list, out_gif, fps: int = 20, max_colors: int = 96) -> float:
    """フレーム列を最適化 GIF で保存し MB を返す (PIL パレット量子化 + optimize)."""
    out = Path(out_gif)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image  # noqa: PLC0415

        pics = [
            Image.fromarray(np.asarray(f)).convert(
                "P", palette=Image.ADAPTIVE, colors=max_colors
            )
            for f in frames
        ]
        pics[0].save(
            out, save_all=True, append_images=pics[1:],
            duration=int(1000 / fps), loop=0, optimize=True, disposal=2,
        )
    except Exception:  # noqa: BLE001  PIL 不在等は imageio へフォールバック
        imageio.mimsave(out, frames, fps=fps, loop=0)
    return out.stat().st_size / 1e6


def render_match(
    engine: MatchEngine,
    out_gif: str | Path,
    max_time: float = 12.0,
    width: int = 720,
    height: int = 460,
    fps: int = 20,
    azimuth: float = 135.0,
    elevation: float = -28.0,
    orbit: float = 18.0,
    cam_dist: float | None = None,
    hold_after: float = 1.2,
    max_colors: int = 96,
    follow: str | None = None,
    lookat_z: float | None = None,
) -> tuple[MatchResult, int]:
    """engine を走らせて GIF を書き出し、(結果, フレーム数) を返す."""
    arena = engine.arena
    m = arena.model
    engine.reset()

    renderer = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation = elevation
    cam.distance = cam_dist if cam_dist else 3.2 * arena.ring_radius
    cam.lookat[0], cam.lookat[1] = 0.0, 0.0
    cam.lookat[2] = lookat_z if lookat_z is not None else arena.top_z
    follow_robot = arena.by_prefix.get(follow) if follow else None

    capture_dt = 1.0 / fps
    # max_time 近くで決着しても hold_after 分の余韻フレームを描けるよう余裕を持つ
    n_steps = int((max_time + hold_after + 0.1) / m.opt.timestep) + 1
    frames = []
    next_capture = 0.0
    result: MatchResult | None = None
    decided_at: float | None = None

    for _ in range(n_steps):
        engine.step()
        if engine.t >= next_capture:
            cam.azimuth = azimuth + orbit * (engine.t / max_time)
            if follow_robot is not None:
                xy = follow_robot.base_xy(engine.data)
                cam.lookat[0], cam.lookat[1] = float(xy[0]), float(xy[1])
            renderer.update_scene(engine.data, cam)
            frames.append(renderer.render())
            next_capture += capture_dt
        if result is None:
            result = engine.check(max_time)
            if result is not None:
                decided_at = engine.t
        if decided_at is not None and engine.t > decided_at + hold_after:
            break

    renderer.close()
    if result is None:
        result = engine._judge(reason="timeout")
    save_gif(frames, out_gif, fps=fps, max_colors=max_colors)
    return result, len(frames)
