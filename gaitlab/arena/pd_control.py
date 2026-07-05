"""関節空間 PD コントローラ → トルク.

Menagerie 四足は motor(torque) actuator。position servo が無いので
    tau_i = clip( kp*(q_des_i - q_i) - kd*qdot_i,  ctrlrange_i )
で立位・歩容を作る。kp/kd は Go2 級四足で kp≈100, kd≈3 が安定 (実測)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PDController:
    kp: float = 100.0
    kd: float = 3.0

    def torque(
        self,
        q: np.ndarray,
        qdot: np.ndarray,
        q_des: np.ndarray,
        ctrlrange: np.ndarray,
    ) -> np.ndarray:
        """PD トルクを ctrlrange にクリップして返す.

        q, qdot, q_des : shape (n,) 各アクチュエータ関節の角/角速度/目標角
        ctrlrange      : shape (n, 2) の [lo, hi]
        """
        q = np.asarray(q, dtype=np.float64)
        qdot = np.asarray(qdot, dtype=np.float64)
        q_des = np.asarray(q_des, dtype=np.float64)
        tau = self.kp * (q_des - q) - self.kd * qdot
        return np.clip(tau, ctrlrange[:, 0], ctrlrange[:, 1])
