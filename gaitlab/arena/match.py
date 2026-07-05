"""相撲/バトルロイヤルの試合エンジン: ステップ実行 + ringout/転倒 判定 + 勝敗.

- 制御は actuator 種別で分岐 (position=目標角そのまま / torque=PD)。
- PD は毎物理ステップ (survey 知見: 50Hz ZOH トルクは不安定)。
- 判定は settle_time の grace 後: 台上 (z>=top-ε) かつ直立 (up>=fall_up) が生存。
  台から落ちた (z<top-ε) or 場外 (dist>R) = ringout、台上で転倒 (up<fall_up) = fall。
- timeout は中心近さ + 直立度でスコアし勝者 (僅差は引き分け)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import mujoco
import numpy as np

from gaitlab.arena.build import ArenaIndex, RobotIndex
from gaitlab.arena.pd_control import PDController


class Controller(Protocol):
    def targets(self, t: float, idx: RobotIndex) -> np.ndarray: ...


@dataclass
class MatchResult:
    winner: str | None  # 勝者 prefix。引き分けは None。
    reason: str  # 例: "A__ringout", "timeout", "draw"
    time: float
    survivors: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)


@dataclass
class MatchEngine:
    arena: ArenaIndex
    controllers: dict[str, Controller]
    pd: PDController = field(default_factory=PDController)
    settle_time: float = 0.7  # 判定開始までの猶予 (出生整定)
    fall_up: float = 0.35  # base 上向き成分がこれ未満 = 転倒
    edge_frac: float = 0.80  # dist > ring*edge_frac で「土俵際」
    drop_frac: float = 0.55  # 土俵際で立位クリアランスのこの割合まで沈む = 腰砕け(負け)
    dwell_time: float = 0.08  # down 条件がこの秒数継続して初めて確定 (単発サンプル誤決着回避)
    data: mujoco.MjData = field(init=False)
    t: float = field(init=False, default=0.0)
    _down_count: dict[str, int] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.data = mujoco.MjData(self.arena.model)
        self.reset()

    @property
    def dwell_steps(self) -> int:
        return max(1, int(self.dwell_time / self.arena.model.opt.timestep))

    def reset(self) -> None:
        self.arena.reset(self.data)
        self.t = 0.0
        self._down_count = {}

    def _apply_control(self) -> None:
        for r in self.arena.robots:
            ctrl = self.controllers.get(r.prefix)
            if ctrl is None:
                q_des = r.home
            else:
                q_des = ctrl.targets(self.t, r)
            q_des = r.clamp_targets(np.asarray(q_des, dtype=np.float64))
            if r.is_position:
                cmd = np.clip(q_des, r.act_ctrlrange[:, 0], r.act_ctrlrange[:, 1])
            else:
                q, qdot = r.read(self.data)
                cmd = self.pd.torque(q, qdot, q_des, r.act_ctrlrange)
            self.data.ctrl[r.act_ids] = cmd

    def step(self) -> None:
        self._apply_control()
        mujoco.mj_step(self.arena.model, self.data)
        self.t = float(self.data.time)

    def _is_down(self, r: RobotIndex) -> tuple[bool, str]:
        if r.is_arm:  # 固定ベースのアームは場外/転倒の概念なし (常に生存)
            return False, ""
        z = r.base_height(self.data)
        up = r.base_up(self.data)
        dist = r.dist_from_center(self.data)
        top = self.arena.top_z
        R = self.arena.ring_radius
        # 発散ガード: 数値が壊れたら (MuJoCo 自動リセット等) 転倒扱いで確定させる
        if not (np.isfinite(z) and np.isfinite(up) and np.isfinite(dist)):
            return True, "fall"
        # 立位クリアランス (top からどれだけ base が高いか) 基準で高さ判定を正規化。
        # 背高ロボ (ANYmal 0.56m / Spot 0.46m) でも絶対値でなく相対で ringout する。
        clearance = max(r.stand_z - top, 0.05)
        low_z = top + self.drop_frac * clearance
        # (a) 中心が台外へ (高さ非依存)  (b) 土俵際で base が沈む = 腰砕け
        ringout = (dist > R + 0.2) or (dist > R * self.edge_frac and z < low_z)
        if ringout:
            return True, "ringout"
        if up < self.fall_up:
            return True, "fall"
        return False, ""

    def check(self, max_time: float) -> MatchResult | None:
        if self.t < self.settle_time:
            return None
        downs: list[tuple[RobotIndex, str]] = []
        standing: list[RobotIndex] = []
        for r in self.arena.robots:
            raw, why = self._is_down(r)
            c = self._down_count.get(r.prefix, 0) + 1 if raw else 0
            self._down_count[r.prefix] = c
            # dwell_steps 継続して初めて down 確定 (単発サンプルの誤決着を防ぐ)
            if c >= self.dwell_steps:
                downs.append((r, why))
            else:
                standing.append(r)

        if len(standing) == 1 and downs:
            w = standing[0]
            loser, why = downs[0]
            return MatchResult(
                winner=w.prefix, reason=f"{loser.prefix}_{why}", time=self.t,
                survivors=[w.prefix],
            )
        if len(standing) == 0 and downs:
            # 全員 down: 最も台の中心・高い者を勝ち、僅差は引き分け
            return self._judge(reason="all_down")
        if self.t >= max_time:
            return self._judge(reason="timeout")
        return None

    def _score(self, r: RobotIndex) -> float:
        # 中心に近く直立しているほど高い。高さは立位クリアランスで正規化し、
        # 背の高いロボが絶対 z で不当に有利にならないようにする。
        R = max(self.arena.ring_radius, 1e-6)
        clearance = max(r.stand_z - self.arena.top_z, 0.05)
        z_norm = float(np.clip((r.base_height(self.data) - self.arena.top_z) / clearance, 0.0, 1.0))
        return -r.dist_from_center(self.data) / R + 0.3 * r.base_up(self.data) + 0.2 * z_norm

    def _judge(self, reason: str) -> MatchResult:
        if not self.arena.robots:
            return MatchResult(winner=None, reason="draw", time=self.t)
        scored = sorted(self.arena.robots, key=self._score, reverse=True)
        best, second = scored[0], (scored[1] if len(scored) > 1 else None)
        if second is not None and abs(self._score(best) - self._score(second)) < 0.05:
            return MatchResult(winner=None, reason="draw", time=self.t,
                               survivors=[r.prefix for r in scored])
        return MatchResult(winner=best.prefix, reason=reason, time=self.t,
                           survivors=[best.prefix])

    def run(self, max_time: float = 20.0) -> MatchResult:
        n_steps = int(max_time / self.arena.model.opt.timestep) + 1
        for _ in range(n_steps):
            self.step()
            res = self.check(max_time)
            if res is not None:
                return res
        return self._judge(reason="timeout")
