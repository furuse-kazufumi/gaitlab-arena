"""gaitlab — 実在ロボット (MuJoCo Menagerie) を CPU で動かすサンドボックス.

四足歩行ロボ (Unitree Go2 等) と産業用アーム (Franka / UR5e / KUKA iiwa / Kinova)
を、同じ 1 つのエンジンで土俵 / ワークセルに読み込み・駆動・描画する。
ロボット相撲 / 格闘ゲーム / 生産ライン のデモを CPU だけで動かせる。

公開 API はサブパッケージ ``gaitlab.arena`` にある::

    from gaitlab.arena import robots, build_arena, MatchEngine
"""
from __future__ import annotations

__version__ = "0.1.0"
