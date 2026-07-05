"""robot-sumo / robot-fight arena — 実在ロボ (MuJoCo Menagerie) を土俵で戦わせる.

gaitlab の歩行進化資産 (CPG/MAP-Elites) とは別軸の「実機モデルを動かす」トラック。
Menagerie の四足 (Go2 等) は torque(motor) actuator なので、position servo を
持たない → PD 制御 (torque = kp*(q_des-q) - kd*qdot) で立たせ・動かす。

構成:
    robots      RobotSpec + REGISTRY (Menagerie ロボの home pose 内省)
    pd_control  PDController (関節空間 PD → トルク)
    build       build_arena (MjSpec attach で N 体 + 土俵を 1 model へ)
    gaits       Hold / Walk(trot) / SumoDrive コントローラ
    match       MatchEngine (ringout / 転倒 判定 + 勝敗)
    render      試合を GIF 化
"""
from __future__ import annotations

from gaitlab.arena.build import ArenaIndex, RobotIndex, build_arena
from gaitlab.arena.gaits import (
    ArmMotionController,
    HoldController,
    SteerableDriveController,
    SumoDriveController,
    WalkController,
)
from gaitlab.arena.match import MatchEngine, MatchResult
from gaitlab.arena.pd_control import PDController
from gaitlab.arena.robots import REGISTRY, RobotSpec

__all__ = [
    "REGISTRY",
    "RobotSpec",
    "PDController",
    "ArenaIndex",
    "RobotIndex",
    "build_arena",
    "HoldController",
    "WalkController",
    "SumoDriveController",
    "SteerableDriveController",
    "ArmMotionController",
    "MatchEngine",
    "MatchResult",
]
