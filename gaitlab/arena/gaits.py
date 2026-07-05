"""土俵用コントローラ: 各アクチュエータの目標角 q_des を返す (home からの合成).

match 側で actuator 種別に応じて
    position(servo): ctrl = clamp(q_des, ctrlrange)
    torque(motor):   ctrl = PD(q, qdot, clamp(q_des, jntrange), ctrlrange)
に変換する。ここは開ループの姿勢/歩容生成のみ。

前進 gait の要 (実測): 対角トロットで calf を thigh より +pi/2 進める
(足先が楕円を描き前方へ蹴る)。位相差 -pi/2 や pi は後退。freq2.5/At0.45/Ac0.20
で Go2 は約 0.48 m/s 前進・転倒なし (kp60/kd1.5)。

survey 知見: amp 上限 thigh<=0.45, calf<=0.28、amp は ramp_time で 0 から立上げ。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gaitlab.arena.build import RobotIndex

# 対角トロットの脚位相
_LEG_PHASE = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}
# calf を thigh より進める位相差 (前進の要)
_FWD_CALF_LEAD = math.pi / 2.0


def _ramp(t: float, ramp_time: float) -> float:
    if ramp_time <= 0:
        return 1.0
    return float(min(1.0, max(0.0, t / ramp_time)))


@dataclass
class HoldController:
    """home 姿勢で立つだけ (整定/待機)."""

    def targets(self, t: float, idx: RobotIndex) -> np.ndarray:  # noqa: ARG002
        return idx.home.copy()


@dataclass
class WalkController:
    """home 周りの対角トロットで前進する開ループ歩容 (calf を +pi/2 先行)."""

    freq: float = 2.5
    amp_thigh: float = 0.40
    amp_calf: float = 0.20
    direction: float = 1.0  # +1=前進, -1=後退
    ramp_time: float = 0.5

    def targets(self, t: float, idx: RobotIndex) -> np.ndarray:
        q = idx.home.copy()
        r = _ramp(t, self.ramp_time)
        at = min(self.amp_thigh, 0.45) * r
        ac = min(self.amp_calf, 0.28) * r
        w = 2.0 * math.pi * self.freq
        lead = _FWD_CALF_LEAD * self.direction * idx.gait_dir
        for i, (leg, role) in enumerate(zip(idx.act_leg, idx.act_role)):
            ph = _LEG_PHASE.get(leg, 0.0)
            sg = float(idx.gait_sign[i])
            if role == "thigh":
                q[i] += sg * at * math.sin(w * t + ph)
            elif role == "calf":
                q[i] += sg * ac * math.sin(w * t + ph + lead)
        return q


@dataclass
class SteerableDriveController:
    """操作可能ドライブ (格闘ゲーム用): forward(前後) と turn(旋回) を毎フレーム更新.

    forward=0 で立位、±で前後トロット、turn で左右脚の歩幅を非対称にして veer。
    ゲームループが self.forward / self.turn を書き換える。
    """

    forward: float = 0.0  # -1..+1
    turn: float = 0.0  # -1..+1
    freq: float = 2.6
    amp_thigh: float = 0.42
    amp_calf: float = 0.22
    crouch: float = 0.0  # >0 でしゃがむ (押し合いで低重心)
    ramp_time: float = 0.4

    def targets(self, t: float, idx: RobotIndex) -> np.ndarray:
        q = idx.home.copy()
        r = _ramp(t, self.ramp_time)
        w = 2.0 * math.pi * self.freq
        fwd = float(np.clip(self.forward, -1.0, 1.0))
        turn = float(np.clip(self.turn, -1.0, 1.0))
        base_at = min(self.amp_thigh, 0.45) * r
        base_ac = min(self.amp_calf, 0.28) * r
        for i, (leg, role) in enumerate(zip(idx.act_leg, idx.act_role)):
            ph = _LEG_PHASE.get(leg, 0.0)
            is_left = leg in ("FL", "RL")
            # 脚ごとのドライブ = 前後成分 + 旋回差動 (左右で逆符号)。
            # forward=0 でも turn があれば左右が逆に踏んでその場旋回する。
            d_leg = float(np.clip(fwd + (turn if is_left else -turn), -1.0, 1.0))
            mag = abs(d_leg)
            lead = _FWD_CALF_LEAD * (1.0 if d_leg >= 0 else -1.0) * idx.gait_dir
            sg = float(idx.gait_sign[i])
            if role == "thigh":
                q[i] += sg * base_at * mag * math.sin(w * t + ph)
            elif role == "calf":
                q[i] += sg * (base_ac * mag * math.sin(w * t + ph + lead) - r * self.crouch)
        return q


@dataclass
class ArmMotionController:
    """産業用アーム(固定ベース)の作業動作: 関節を段階位相の正弦波で動かす.

    home 姿勢を中心に各関節へ振幅 amplitude・位相ずらし phase_stagger の正弦を足し、
    「動いている作業ロボ」を作る。任意のアーム(Franka/UR5e/iiwa/Kinova…)に汎用。
    match 側で position 制御なら ctrl=目標角、torque なら PD で追従。関節端は
    RobotIndex.clamp_targets でクランプされる。生産ライン AI 化への土台(現状は
    開ループ動作。学習/タスク制御は後段)。
    """

    period: float = 4.0  # 1 周期[s]
    amplitude: float = 0.45  # 各関節の振幅[rad]
    phase_stagger: float = 0.9  # 関節間の位相ずらし (波打つ動き)
    phase0: float = 0.0  # 個体ごとの初期位相 (複数アームをずらす用)
    ramp_time: float = 0.5

    def targets(self, t: float, idx: RobotIndex) -> np.ndarray:
        q = idx.home.copy()
        r = _ramp(t, self.ramp_time)
        w = 2.0 * math.pi / max(self.period, 1e-6)
        for i in range(idx.n_act):
            q[i] += r * self.amplitude * math.sin(w * t + self.phase0 + i * self.phase_stagger)
        return q


@dataclass
class SumoDriveController:
    """相撲: 低く構えた前進トロット + くさび姿勢 (前脚短く nose-down) で押し出す.

    home からのオフセット表現で position/torque 両対応。aggression で押す強さを
    調整 (Go2 同士の膠着を崩すのに左右で差をつける)。
    """

    aggression: float = 1.0  # 1.0=標準。>1 でより強く速く前へ。
    crouch_front_calf: float = -0.25  # 前脚を短く (nose down + 低重心)
    crouch_rear_thigh: float = 0.15  # 後脚で踏ん張る
    wide: float = 0.08  # abduction 外向き (支持多角形拡大)
    freq: float = 2.6
    amp_thigh: float = 0.42
    amp_calf: float = 0.22
    ramp_time: float = 0.6

    def targets(self, t: float, idx: RobotIndex) -> np.ndarray:
        q = idx.home.copy()
        r = _ramp(t, self.ramp_time)
        w = 2.0 * math.pi * self.freq
        at = min(self.amp_thigh * self.aggression, 0.45) * r
        ac = min(self.amp_calf * self.aggression, 0.28) * r
        lead = _FWD_CALF_LEAD * idx.gait_dir  # 前進 (ロボごとの大域方向)
        for i, (leg, role) in enumerate(zip(idx.act_leg, idx.act_role)):
            is_front = leg in ("FL", "FR")
            is_left = leg in ("FL", "RL")
            ph = _LEG_PHASE.get(leg, 0.0)
            sg = float(idx.gait_sign[i])
            if role == "abduction":
                q[i] += r * self.wide * (1.0 if is_left else -1.0)
            elif role == "thigh":
                bias = 0.0 if is_front else self.crouch_rear_thigh
                q[i] += sg * (r * bias + at * math.sin(w * t + ph))
            elif role == "calf":
                bias = self.crouch_front_calf if is_front else 0.0
                q[i] += sg * (r * bias + ac * math.sin(w * t + ph + lead))
        return q
