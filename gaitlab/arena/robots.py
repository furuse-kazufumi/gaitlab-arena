"""Menagerie 実在ロボの仕様 (RobotSpec) と既知ロボの REGISTRY.

home pose (立位) は各ロボの scene.xml keyframe[0] から内省する。actuator が
どの関節を駆動し、その home 角がいくつかを {actuator_name: angle} で返す。
命名 (FL_hip.../trunk/base) はロボ依存なので、attach 後は名前引きで解決する
(build.ArenaIndex 側)。ここは「素の scene から home を読む」責務のみ。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


def _resolve_menagerie() -> str:
    """MuJoCo Menagerie の場所を解決する.

    優先: 環境変数 MENAGERIE_DIR → cwd / home / リポジトリ隣 の 'mujoco_menagerie' を
    自動探索 → 見つからなければ相対 'mujoco_menagerie' (exists()=False で skip される)。
    公開コードなのでローカル絶対パスはハードコードしない。
    """
    env = os.environ.get("MENAGERIE_DIR")
    if env:
        return env
    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "mujoco_menagerie",
        Path.home() / "mujoco_menagerie",
        here.parents[2] / "mujoco_menagerie",  # リポジトリ直下
        here.parents[3] / "mujoco_menagerie",  # リポジトリの隣
    ]
    for c in candidates:
        if c.is_dir():
            return str(c)
    return "mujoco_menagerie"


# Menagerie の場所 (env MENAGERIE_DIR で上書き可、無ければ近くを自動探索)。
MENAGERIE_DIR = _resolve_menagerie()


@dataclass(frozen=True)
class RobotSpec:
    """attach 可能な Menagerie ロボ 1 種の仕様 (四足 or 固定ベースのアーム)."""

    name: str
    robot_xml: str  # ロボ単体 (床なし) の xml。attach 対象。
    scene_xml: str  # keyframe home を持つ scene。home 内省用。
    base_body: str = "base"  # 参考 (実際の base は free joint or 根 body から解決)
    spawn_height: float = 0.34  # 四足=出生 base z [m] / アーム=床上 base z (通常 0)
    kind: str = "quadruped"  # "quadruped"(自由ベース) or "arm"(固定ベース)
    gait_dir: float = 1.0  # 四足の大域前進方向 (足 Jacobian で脚整合後の全体符号)

    @property
    def robot_path(self) -> str:
        return os.path.join(MENAGERIE_DIR, self.robot_xml)

    @property
    def scene_path(self) -> str:
        return os.path.join(MENAGERIE_DIR, self.scene_xml)

    def exists(self) -> bool:
        return os.path.isfile(self.robot_path) and os.path.isfile(self.scene_path)

    def home_targets(self) -> dict[str, float]:
        """{actuator_name: home 関節角[rad]} を scene keyframe[0] から内省."""
        m = mujoco.MjModel.from_xml_path(self.scene_path)
        if m.nkey < 1:
            raise ValueError(f"{self.name}: scene '{self.scene_xml}' に keyframe が無い")
        key = np.asarray(m.key_qpos[0])
        out: dict[str, float] = {}
        for aid in range(m.nu):
            aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            jid = int(m.actuator_trnid[aid, 0])
            qadr = int(m.jnt_qposadr[jid])
            out[str(aname)] = float(key[qadr])
        return out

    def home_base_height(self) -> float:
        # アームは固定ベース (qpos[2] は関節角) なので立位高の概念なし → spawn_height。
        if self.kind == "arm":
            return self.spawn_height
        m = mujoco.MjModel.from_xml_path(self.scene_path)
        return float(m.key_qpos[0][2]) if m.nkey else self.spawn_height

    @property
    def is_arm(self) -> bool:
        return self.kind == "arm"


# 既知ロボ (存在するもののみ使う。exists() で確認)。base_body は参考値。
REGISTRY: dict[str, RobotSpec] = {
    "go2": RobotSpec("go2", "unitree_go2/go2.xml", "unitree_go2/scene.xml", "base", 0.34),
    "go1": RobotSpec("go1", "unitree_go1/go1.xml", "unitree_go1/scene.xml", "trunk", 0.32),
    "a1": RobotSpec("a1", "unitree_a1/a1.xml", "unitree_a1/scene.xml", "trunk", 0.32),
    "anymal_c": RobotSpec(
        # home keyframe は mjx 版のみに存在 → home 内省はそちらから。
        # 後脚 X 字膝で大域方向が反転するため gait_dir=-1 (足 Jacobian で脚は整合済)。
        "anymal_c", "anybotics_anymal_c/anymal_c.xml",
        "anybotics_anymal_c/anymal_c_mjx.xml", "base", 0.62, gait_dir=-1.0,
    ),
    "spot": RobotSpec(
        "spot", "boston_dynamics_spot/spot.xml",
        "boston_dynamics_spot/scene.xml", "body", 0.55,
    ),
    # --- 産業用アーム (固定ベース・position 制御・生産ライン用) ---
    "franka": RobotSpec(
        "franka", "franka_emika_panda/panda.xml",
        "franka_emika_panda/scene.xml", "link0", 0.0, kind="arm",
    ),
    "ur5e": RobotSpec(
        "ur5e", "universal_robots_ur5e/ur5e.xml",
        "universal_robots_ur5e/scene.xml", "base", 0.0, kind="arm",
    ),
    "iiwa14": RobotSpec(
        "iiwa14", "kuka_iiwa_14/iiwa14.xml",
        "kuka_iiwa_14/scene.xml", "base", 0.0, kind="arm",
    ),
    "kinova": RobotSpec(
        "kinova", "kinova_gen3/gen3.xml",
        "kinova_gen3/scene.xml", "base_link", 0.0, kind="arm",
    ),
    # barkour_vb は非対応: 関節命名が _classify_joint の想定外 (脚/役割が引けず
    # gait が無効化) + 全 geom mesh 衝突で robot-robot 接触が重く脆い (survey 非推奨)。
}


def available() -> list[str]:
    """存在する (clone 済) ロボ名の一覧."""
    return [k for k, v in REGISTRY.items() if v.exists()]


def get(name: str) -> RobotSpec:
    if name not in REGISTRY:
        raise KeyError(f"unknown robot '{name}'. known: {sorted(REGISTRY)}")
    spec = REGISTRY[name]
    if not spec.exists():
        raise FileNotFoundError(
            f"robot '{name}' の xml が無い: {spec.robot_path} "
            f"(MENAGERIE_DIR={MENAGERIE_DIR})"
        )
    return spec
