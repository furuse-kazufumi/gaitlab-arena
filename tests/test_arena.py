"""arena (ロボ相撲) エンジンのテスト.

Menagerie が無い環境では skip。描画 (GL) は使わず物理のみ検証。
"""
from __future__ import annotations

import numpy as np
import pytest

from gaitlab.arena import robots
from gaitlab.arena.build import build_arena
from gaitlab.arena.gaits import (
    ArmMotionController,
    HoldController,
    SteerableDriveController,
    SumoDriveController,
    WalkController,
)
from gaitlab.arena.match import MatchEngine
from gaitlab.arena.pd_control import PDController

pytestmark = pytest.mark.skipif(
    "go2" not in robots.available(), reason="MuJoCo Menagerie (go2) が無い"
)


@pytest.fixture(scope="module")
def go2():
    return robots.get("go2")


def _arena(go2, ring=1.3, spawn=0.5):
    return build_arena(
        [(go2, "A_", -spawn, 0.0, 0.0), (go2, "B_", spawn, 0.0, 180.0)],
        ring_radius=ring,
    )


# ---- build / index --------------------------------------------------------

def test_build_two_go2(go2):
    model, arena = _arena(go2)
    assert model.nu == 24
    assert len(arena.robots) == 2
    assert arena.top_z == pytest.approx(0.25, abs=1e-6)
    for r in arena.robots:
        assert r.n_act == 12
        assert not r.is_position  # go2 は torque(motor)


def test_joint_classification(go2):
    _, arena = _arena(go2)
    r = arena.robots[0]
    assert set(r.act_leg) == {"FL", "FR", "RL", "RR"}
    assert set(r.act_role) == {"abduction", "thigh", "calf"}
    # 各脚に 3 役割
    for leg in ("FL", "FR", "RL", "RR"):
        roles = [ro for lg, ro in zip(r.act_leg, r.act_role) if lg == leg]
        assert sorted(roles) == ["abduction", "calf", "thigh"]


def test_pd_controller_clips():
    pd = PDController(kp=100, kd=3)
    q = np.zeros(3)
    qd = np.zeros(3)
    q_des = np.array([100.0, -100.0, 0.0])  # 巨大誤差
    cr = np.array([[-5.0, 5.0], [-5.0, 5.0], [-5.0, 5.0]])
    tau = pd.torque(q, qd, q_des, cr)
    assert np.all(tau <= 5.0) and np.all(tau >= -5.0)
    assert tau[0] == pytest.approx(5.0)
    assert tau[1] == pytest.approx(-5.0)


# ---- 立位 / 歩行 ----------------------------------------------------------

def test_hold_stands_stable(go2):
    """HoldController で 2 秒立ち続ける (転倒しない)."""
    _, arena = _arena(go2)
    eng = MatchEngine(
        arena,
        controllers={"A_": HoldController(), "B_": HoldController()},
        pd=PDController(kp=100, kd=3),
    )
    for _ in range(int(2.0 / arena.model.opt.timestep)):
        eng.step()
    for r in arena.robots:
        assert r.base_up(eng.data) > 0.8  # ほぼ直立
        assert r.base_height(eng.data) > arena.top_z + 0.1  # 台上で立位維持


def test_walk_moves_forward(go2):
    """WalkController で前進する (facing +x への正味変位 > 0.3m)."""
    _, arena = build_arena([(go2, "A_", 0.0, 0.0, 0.0)], ring_radius=8.0)
    eng = MatchEngine(
        arena, controllers={"A_": WalkController()}, pd=PDController(kp=60, kd=1.5)
    )
    r = arena.robots[0]
    x0 = r.base_xy(eng.data)[0]
    for _ in range(int(4.0 / arena.model.opt.timestep)):
        eng.step()
    fwd = r.base_xy(eng.data)[0] - x0
    assert fwd > 0.3, f"前進しなかった (fwd={fwd:.2f})"
    assert r.base_up(eng.data) > 0.6  # 歩行中も倒れない


def test_walk_backward_direction(go2):
    """direction=-1 で後退する (前進符号の検証)."""
    _, arena = build_arena([(go2, "A_", 0.0, 0.0, 0.0)], ring_radius=8.0)
    eng = MatchEngine(
        arena, controllers={"A_": WalkController(direction=-1.0)},
        pd=PDController(kp=60, kd=1.5),
    )
    r = arena.robots[0]
    x0 = r.base_xy(eng.data)[0]
    for _ in range(int(3.0 / arena.model.opt.timestep)):
        eng.step()
    assert r.base_xy(eng.data)[0] - x0 < 0.0


# ---- 勝敗判定 -------------------------------------------------------------

def test_ringout_detection_manual(go2):
    """base を台外へ手で置くと ringout と判定される."""
    _, arena = _arena(go2, ring=1.0)
    eng = MatchEngine(arena, controllers={}, pd=PDController())
    eng.t = 5.0  # settle 猶予を超える
    r = arena.robots[0]
    # base を台の外 (dist>ring) かつ低所へ
    eng.data.qpos[r.base_qadr : r.base_qadr + 3] = [3.0, 0.0, 0.1]
    import mujoco

    mujoco.mj_forward(arena.model, eng.data)
    down, why = eng._is_down(r)
    assert down and why == "ringout"


def test_decisive_match_has_winner(go2):
    """強弱差のある相撲は ringout で決着し勝者が出る."""
    _, arena = _arena(go2, ring=1.0, spawn=0.45)
    eng = MatchEngine(
        arena,
        controllers={
            "A_": SumoDriveController(aggression=1.4),
            "B_": SumoDriveController(aggression=0.7),
        },
        pd=PDController(kp=60, kd=1.5),
    )
    res = eng.run(max_time=15.0)
    assert res.winner == "A_"
    assert "ringout" in res.reason


def test_symmetric_match_no_false_ringout(go2):
    """対称戦は早々に誤 ringout せず、少なくとも settle 中は決着しない."""
    _, arena = _arena(go2, ring=1.3, spawn=0.5)
    eng = MatchEngine(
        arena,
        controllers={
            "A_": SumoDriveController(aggression=1.0),
            "B_": SumoDriveController(aggression=1.0),
        },
        pd=PDController(kp=60, kd=1.5),
    )
    # 4 秒時点で誤決着していない (対称なので均衡)
    decided = None
    for _ in range(int(4.0 / arena.model.opt.timestep)):
        eng.step()
        decided = eng.check(20.0)
        if decided is not None:
            break
    assert decided is None, f"対称戦が {eng.t:.1f}s で誤決着 ({decided})"


def test_steerable_forward(go2):
    """SteerableDriveController forward=1 で前進、0 で概ね静止."""
    _, arena = build_arena([(go2, "A_", 0.0, 0.0, 0.0)], ring_radius=8.0)
    pc = SteerableDriveController(forward=1.0)
    eng = MatchEngine(arena, controllers={"A_": pc}, pd=PDController(kp=60, kd=1.5))
    r = arena.robots[0]
    x0 = r.base_xy(eng.data)[0]
    for _ in range(int(3.0 / arena.model.opt.timestep)):
        eng.step()
    assert r.base_xy(eng.data)[0] - x0 > 0.2


# ---- position 系ロボ (在れば) --------------------------------------------

def test_nan_guard_marks_fallen(go2):
    """base が NaN になったら (発散/自動リセット) 転倒扱いで確定する."""
    _, arena = _arena(go2)
    eng = MatchEngine(arena, controllers={}, pd=PDController())
    eng.t = 5.0
    r = arena.robots[0]
    eng.data.qpos[r.base_qadr : r.base_qadr + 3] = [np.nan, 0.0, 0.5]
    import mujoco

    mujoco.mj_forward(arena.model, eng.data)
    down, why = eng._is_down(r)
    assert down and why == "fall"


def test_judge_zero_robots_no_crash(go2):
    """ロボ 0 体の土俵でも _judge は落ちず引き分けを返す."""
    _, arena = build_arena([], ring_radius=1.0)
    eng = MatchEngine(arena, controllers={}, pd=PDController())
    res = eng._judge("timeout")
    assert res.winner is None and res.reason == "draw"


def test_steerable_turn_in_place(go2):
    """forward=0, turn!=0 でも旋回する (脚の差動でその場ヨー)."""
    _, arena = build_arena([(go2, "A_", 0.0, 0.0, 0.0)], ring_radius=8.0)
    pc = SteerableDriveController(forward=0.0, turn=0.8)
    eng = MatchEngine(arena, controllers={"A_": pc}, pd=PDController(kp=60, kd=1.5))
    r = arena.robots[0]
    fwd0 = r.base_forward(eng.data).copy()
    for _ in range(int(3.0 / arena.model.opt.timestep)):
        eng.step()
    fwd1 = r.base_forward(eng.data)
    # 向きが変わっている (その場旋回)。cos 類似度が 1 未満。
    cos = float(np.dot(fwd0, fwd1))
    assert cos < 0.98, f"旋回しなかった (cos={cos:.3f})"


def test_barkour_removed_from_registry():
    """未対応の barkour_vb は REGISTRY から除外済み."""
    assert "barkour_vb" not in robots.REGISTRY


@pytest.mark.skipif("franka" not in robots.available(), reason="franka が無い")
def test_arm_loads_fixed_base():
    """産業用アーム(Franka)が固定ベースで読み込まれ index 化される."""
    franka = robots.get("franka")
    assert franka.is_arm
    _, arena = build_arena([(franka, "A_", 0.0, 0.0, 0.0)], dohyo=False)
    r = arena.robots[0]
    assert r.is_arm
    assert r.base_qadr == -1  # 固定ベース = free joint 無し
    assert r.is_position  # position(servo) 制御
    assert r.n_act == 8  # 7 関節 + グリッパ
    assert arena.top_z == 0.0  # 土俵なし平床


@pytest.mark.skipif("franka" not in robots.available(), reason="franka が無い")
def test_arm_driven_and_never_down():
    """ArmMotionController で関節が動き、アームは場外/転倒判定されない."""
    franka = robots.get("franka")
    _, arena = build_arena([(franka, "A_", 0.0, 0.0, 0.0)], dohyo=False)
    r = arena.robots[0]
    eng = MatchEngine(arena, controllers={"A_": ArmMotionController()},
                      pd=PDController(kp=80, kd=2.0), settle_time=0.0)
    q0 = eng.data.qpos[r.act_qadr].copy()
    for _ in range(int(2.0 / arena.model.opt.timestep)):
        eng.step()
    moved = float(np.abs(eng.data.qpos[r.act_qadr] - q0).max())
    assert moved > 0.05, "アーム関節が動かない"
    # アームは常に「生存」(場外/転倒なし)
    down, _ = eng._is_down(r)
    assert not down


@pytest.mark.skipif(
    not all(n in robots.available() for n in ("franka", "ur5e", "iiwa14")),
    reason="アームが揃っていない",
)
def test_production_line_mixed_arms():
    """異機種アームを並べた生産ラインが 1 モデルに合成される."""
    line = [
        (robots.get("franka"), "A_", -0.9, 0.0, 0.0),
        (robots.get("ur5e"), "B_", 0.0, 0.0, 0.0),
        (robots.get("iiwa14"), "C_", 0.9, 0.0, 0.0),
    ]
    model, arena = build_arena(line, dohyo=False)
    assert len(arena.robots) == 3
    assert all(r.is_arm for r in arena.robots)
    assert model.nu == sum(r.n_act for r in arena.robots)


@pytest.mark.skipif(
    "anymal_c" not in robots.available(), reason="anymal_c が無い"
)
def test_position_robot_detected():
    an = robots.get("anymal_c")
    ht = an.home_targets()
    assert len(ht) == 12
    _, arena = build_arena([(an, "A_", 0.0, 0.0, 0.0)], ring_radius=2.0)
    assert arena.robots[0].is_position  # anymal は position(servo)
