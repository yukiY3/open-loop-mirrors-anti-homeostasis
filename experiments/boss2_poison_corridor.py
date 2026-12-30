# -*- coding: utf-8 -*-
"""
拓展第二关（Boss 2 · 沙盒 B 进阶）：恢复“表征盲目性”与毒苹果陷阱——三区生死走廊

严格单文件实现。仅依赖 Python 3.12 + NumPy + SciPy + Matplotlib。
运行：
    python experiments/boss2_poison_corridor.py

产物：
    outputs/data/boss2_poison_corridor.json
    outputs/figures/fig_boss2_three_zone_phase.png / .pdf
    outputs/figures/fig_boss2_trajectories.png / .pdf

核心数学结构（不做任何静默修改）：
    Phi(p) = 1 - p                               （完全屏蔽熟练度 s 的停滞激励）
    dp/dt = p(1-p)[U_cand(s) - U_old + z] + mu(1-2p)
    ds/dt = gamma p(1-s) - delta s
    dz/dt = (1-alpha)(1-p) - beta z,  kappa := (1-alpha)/beta, 即 (1-alpha)=beta*kappa
    dE/dt = 0                                  if E>=E_max and Ubar>U_metabolic
            Ubar(t) - U_metabolic              otherwise
    Ubar(t) = (1-p)U_old + p U_cand(s)
    真工具:   U_true(s)   = 0.20 + 0.80 s
    毒苹果:   U_poison(s) = 0.20 + 0.25 s

说明：解析阈值计算在 T_round=400 下完成；多轮盲盒蒙特卡洛相图在 T_round=300、
N_trials=8、5 组 x 100 条（共 500 条生命体）下完成。每轮重置 (p,s,z) 至舒适区
基线 (p0,s0,z0)=(0,0,0)（题面未显式给定重置初值，本脚本采用旧工具份额 1、新候选
份额为 0 的无偏重置，并在 JSON 中报告低位稳态初值敏感性）。能量 E 跨轮继承，
上限 E_max=5.0；任意时刻 E<=0 立即破产猝死。生命体在首次真工具突破后仍继续跑满
其余轮次（重置候选份额），以考察多轮遇毒累积失血效应。
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

# ---------------------------------------------------------------------------
# 路径、全局绘图设置与锁定参数
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "data"
FIG_DIR = ROOT / "outputs" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

JSON_PATH = DATA_DIR / "boss2_poison_corridor.json"
FIG1_PNG = FIG_DIR / "fig_boss2_three_zone_phase.png"
FIG1_PDF = FIG_DIR / "fig_boss2_three_zone_phase.pdf"
FIG2_PNG = FIG_DIR / "fig_boss2_trajectories.png"
FIG2_PDF = FIG_DIR / "fig_boss2_trajectories.pdf"

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.2,
        "axes.titlesize": 11.6,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.grid": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
    }
)

# 基础参数（严格按题面锁定）
U_OLD = 0.60
U_CAND_BASE = 0.20
SLOPE_TRUE = 0.80
SLOPE_POISON = 0.25
MU = 0.005
GAMMA = 0.04
DELTA = 0.01
RHO = DELTA / GAMMA  # 0.25
BETA = 1.2

U_METABOLIC_BASE = 0.52
E_MAX = 5.0
E0 = E_MAX

# 多轮盲盒与网格设置
N_TRIALS = 8
T_ROUND_MC = 300.0
T_ROUND_ANALYTIC = 400.0
KAPPA_GRID_LEFT = np.linspace(0.0, 1.0, 61)  # 步长 1/60
Q_POISON_GRID_LEFT = np.linspace(0.0, 0.8, 41)  # 步长 0.02
KAPPA_GRID_RIGHT = np.linspace(0.0, 1.0, 61)
U_MET_REQUIRED_MIN = 0.46
U_MET_REQUIRED_MAX = 0.58
U_MET_EXTENDED_MAX = 0.60
# 0.46..0.58 恰为前 61 个点（步长 0.002）；额外 10 点用于展示走廊闭合
U_MET_GRID_RIGHT = np.linspace(U_MET_REQUIRED_MIN, U_MET_EXTENDED_MAX, 71)
Q_POISON_RIGHT = 0.30

# 蒙特卡洛
N_REPLICATES = 5
N_LIVES_PER_REP = 100
N_LIVES = N_REPLICATES * N_LIVES_PER_REP  # 500
BASE_SEED_LEFT = 20261229
BASE_SEED_RIGHT = 20261230
STD_DDOF = 1

# 硬判定标准
SURVIVAL_GREEN_MIN = 0.80
BREAKTHROUGH_GREEN_MIN = 0.50

# 数值积分设置
RTOL = 1e-11
ATOL = 1e-13
MAX_STEP = 0.5
GRID_DT = 0.05
RK_METHOD = "RK45"

# 典型工作点（q_poison = 0.30, U_metabolic = 0.52）
REP_POINTS = {
    "A_grey_lock": {"label": "A", "zone": "grey", "kappa": 0.12, "q_poison": 0.30},
    "B_green_corridor": {"label": "B", "zone": "green", "kappa": 0.35, "q_poison": 0.30},
    "C_red_bankruptcy": {"label": "C", "zone": "red", "kappa": 0.68, "q_poison": 0.30},
}

# 配色（低饱和现代学术配色）
COLOR_GREY = "#D6D6D6"
COLOR_GREEN = "#A9D6BC"
COLOR_RED = "#F1B6B2"
ZONE_COLORS = [COLOR_GREY, COLOR_GREEN, COLOR_RED]
ZONE_CODES = {"grey": 0, "green": 1, "red": 2}
ZONE_LABELS_ZH = {
    0: "灰区：舒适区停滞锁死",
    1: "绿区：自迭代生死走廊",
    2: "红区：盲目试错猝死区",
}
ZONE_LABELS_EN = {
    0: "Grey: Comfort-Zone Lock-in",
    1: "Green: Self-Iteration Corridor",
    2: "Red: Blind-Exploration Bankruptcy",
}
ZONE_LABELS = {k: f"{ZONE_LABELS_ZH[k]} / {ZONE_LABELS_EN[k]}" for k in ZONE_LABELS_ZH}
ZONE_COLORS_MAP = {"grey": COLOR_GREY, "green": COLOR_GREEN, "red": COLOR_RED}

COLOR_TRUE = "#1F5C7A"  # 真工具：低饱和深青蓝
COLOR_POISON = "#B5533C"  # 毒苹果：低饱和砖红
COLOR_U_OLD = "#4A4A4A"
COLOR_U_MET = "#8C1D18"
COLOR_E_ZERO = "#B22222"
COLOR_LOCK_LINE = "#1A1A1A"
COLOR_POISON_LINE = "#7A1F1F"
COLOR_DYN_LINE = "#B5533C"
COLOR_BT_LINE = "#2E6B4F"

# 初值（每轮重置的舒适区基线）
DEFAULT_Y0 = np.array([0.0, 0.0, 0.0], dtype=float)

T_START = time.perf_counter()

# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def to_jsonable(obj):
    """递归转换为 JSON 可序列化对象。"""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"检测到非有限浮点数：{obj!r}")
        return val
    if isinstance(obj, (np.complexfloating, complex)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    return obj


def assert_finite_recursive(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_recursive(v, f"{path}[{i}]")
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"非有限数值位于 {path}: {obj!r}")


def alpha_of_kappa(kappa):
    """由 kappa=(1-alpha)/beta 反解 alpha=1-beta*kappa。"""
    return 1.0 - BETA * kappa


def drive_of_kappa(kappa):
    """(1-alpha) = beta*kappa，即 Phi 的探索驱动系数。"""
    return BETA * kappa


def candidate_utility(s, slope):
    return U_CAND_BASE + slope * s


def net_utility(p, s, slope):
    return (1.0 - p) * U_OLD + p * candidate_utility(s, slope)


def s_of_p(p):
    """慢流形 s*(p) = gamma p / (delta + gamma p) = p/(p+rho)。"""
    return GAMMA * p / (DELTA + GAMMA * p)


def equilibrium_from_p(p, kappa, slope):
    s = s_of_p(p)
    z = kappa * (1.0 - p)
    return {
        "p": float(p),
        "s": float(s),
        "z": float(z),
        "U": float(net_utility(p, s, slope)),
        "U_cand": float(candidate_utility(s, slope)),
    }


def F_static(p, kappa, slope):
    """z 绝热消去 z*=kappa(1-p) 后的静态方程。"""
    s = s_of_p(p)
    a_part = candidate_utility(s, slope) - U_OLD
    return p * (1.0 - p) * (a_part + kappa * (1.0 - p)) + MU * (1.0 - 2.0 * p)


def kappa_from_equilibrium(p, slope):
    """由 F_static(p; kappa)=0 反解 kappa(p)。"""
    s = s_of_p(p)
    a_part = candidate_utility(s, slope) - U_OLD
    numerator = p * (1.0 - p) * a_part + MU * (1.0 - 2.0 * p)
    denominator = p * (1.0 - p) * (1.0 - p)
    return -numerator / denominator


def dFdp_static(p, kappa, slope):
    """F_static 对 p 的偏导（显式解析）。"""
    s = s_of_p(p)
    ds_dp = GAMMA * DELTA / (DELTA + GAMMA * p) ** 2
    a_part = candidate_utility(s, slope) - U_OLD
    dA_part = slope * ds_dp
    return (
        (1.0 - 2.0 * p) * (a_part + kappa * (1.0 - p))
        + p * (1.0 - p) * (dA_part - kappa)
        - 2.0 * MU
    )


def jacobian_3d(p, s, z, kappa, slope):
    one_minus_alpha = drive_of_kappa(kappa)
    bracket = candidate_utility(s, slope) - U_OLD + z
    return np.array(
        [
            [(1.0 - 2.0 * p) * bracket - 2.0 * MU, p * (1.0 - p) * slope, p * (1.0 - p)],
            [GAMMA * (1.0 - s), -GAMMA * p - DELTA, 0.0],
            [-one_minus_alpha, 0.0, -BETA],
        ],
        dtype=float,
    )


def equilibrium_stability(p, s, z, kappa, slope):
    eigvals = np.linalg.eigvals(jacobian_3d(p, s, z, kappa, slope))
    order = np.argsort(-eigvals.real)
    eigvals = eigvals[order]
    return {
        "eigenvalues_real": [float(v.real) for v in eigvals],
        "eigenvalues_imag": [float(v.imag) for v in eigvals],
        "max_real_eigenvalue": float(np.max(eigvals.real)),
        "stable": bool(np.max(eigvals.real) < 0.0),
    }


# ---------------------------------------------------------------------------
# 四维动力学：p, s, z 与净收益积分 B(t)=int Ubar dt
# 说明：E 不反向影响 p,s,z，所以精确积分 (p,s,z,B) 即可得到任意 U_metabolic 下
# 的能量轨迹；A(t)=B(t)-U_metabolic*t 是无穷额上限时的累计净能量变化。
# ---------------------------------------------------------------------------


def rhs_augmented(t, y, kappa, slope):
    p, s, z, B = y
    u_cand = candidate_utility(s, slope)
    u_bar = (1.0 - p) * U_OLD + p * u_cand
    dp = p * (1.0 - p) * (u_cand - U_OLD + z) + MU * (1.0 - 2.0 * p)
    ds = GAMMA * p * (1.0 - s) - DELTA * s
    dz = drive_of_kappa(kappa) * (1.0 - p) - BETA * z
    dB = u_bar
    return [dp, ds, dz, dB]


class Trajectory:
    """单轮固定 (kappa, 工具类型) 的精确 ODE 轨线。"""

    def __init__(self, kappa, slope, t_end, y0=None, label=""):
        self.kappa = float(kappa)
        self.slope = float(slope)
        self.t_end = float(t_end)
        self.y0 = DEFAULT_Y0.copy() if y0 is None else np.asarray(y0, dtype=float).copy()
        self.label = label
        self.alpha = alpha_of_kappa(self.kappa)
        self.one_minus_alpha = drive_of_kappa(self.kappa)

        sol = solve_ivp(
            lambda t, y: rhs_augmented(t, y, self.kappa, self.slope),
            (0.0, self.t_end),
            np.concatenate([self.y0, [0.0]]),
            method=RK_METHOD,
            rtol=RTOL,
            atol=ATOL,
            max_step=MAX_STEP,
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(
                f"solve_ivp 积分失败：kappa={self.kappa}, slope={self.slope}, "
                f"message={sol.message}"
            )
        if not np.all(np.isfinite(sol.y)):
            raise RuntimeError(f"ODE 轨线出现非有限值：kappa={self.kappa}, slope={self.slope}")
        self.sol = sol

        n_grid = int(round(self.t_end / GRID_DT)) + 1
        self.t_grid = np.linspace(0.0, self.t_end, n_grid)
        self.Y_grid = self.sol.sol(self.t_grid)
        self.p_grid = self.Y_grid[0]
        self.s_grid = self.Y_grid[1]
        self.z_grid = self.Y_grid[2]
        self.B_grid = self.Y_grid[3]
        self.U_grid = (
            (1.0 - self.p_grid) * U_OLD + self.p_grid * candidate_utility(self.s_grid, self.slope)
        )

    def state_at(self, t):
        y = self.sol.sol(float(t))
        return {
            "p": float(y[0]),
            "s": float(y[1]),
            "z": float(y[2]),
            "B": float(y[3]),
            "U": float(net_utility(y[0], y[1], self.slope)),
        }

    def _critical_times(self, u_met):
        """所有 Ubar(t)=u_met 的穿越时刻 + 端点：在相邻临界点间 A(t) 严格单调。"""
        g = self.U_grid - u_met
        critical = [0.0, self.t_end]
        for i in np.where(g == 0.0)[0]:
            critical.append(float(self.t_grid[i]))
        for i in np.where(g[:-1] * g[1:] < 0.0)[0]:
            root = brentq(
                lambda tt: net_utility(
                    self.sol.sol(float(tt))[0], self.sol.sol(float(tt))[1], self.slope
                )
                - u_met,
                float(self.t_grid[i]),
                float(self.t_grid[i + 1]),
                xtol=1e-12,
                rtol=1e-14,
                maxiter=200,
            )
            critical.append(float(root))
        critical = np.unique(np.asarray(critical, dtype=float))
        return critical

    def energy_profile(self, u_met):
        """返回精确能量几何量（A=累计净能量, M=running max A, D=M-A 最大回撤函数）。"""
        crit = self._critical_times(u_met)
        B_crit = np.array([self.sol.sol(float(t))[3] for t in crit], dtype=float)
        A_crit = B_crit - u_met * crit
        M_crit = np.maximum.accumulate(A_crit)
        D_crit = M_crit - A_crit
        return crit, A_crit, M_crit, D_crit

    def energy_metrics(self, u_met):
        crit, A, M, D = self.energy_profile(u_met)
        i_min = int(np.argmin(A))
        i_max = int(np.argmax(D))
        state_end = self.state_at(self.t_end)
        # E=0 边界判定：E(t)=min(E_in+A(t), E_max-(M(t)-A(t)))。满额 Emax 出发时
        # 实际 E(t)=Emax-D(t)，要求 max D < Emax；对任意 E_in 还要求 min A > -E_in。
        E_end_full = min(E_MAX + float(A[-1]), E_MAX - float(D[-1]))
        return {
            "A_min": float(A[i_min]),
            "t_A_min": float(crit[i_min]),
            "D_max": float(D[i_max]),
            "t_D_max": float(crit[i_max]),
            "A_end": float(A[-1]),
            "D_end": float(D[-1]),
            "M_end": float(M[-1]),
            "E_end_full": float(E_end_full),
            "p_end": state_end["p"],
            "s_end": state_end["s"],
            "z_end": state_end["z"],
            "U_end": state_end["U"],
            "U_min": float(np.min(self.U_grid)),
            "U_max": float(np.max(self.U_grid)),
            "U_start": float(self.U_grid[0]),
            "n_critical_times": int(len(crit)),
        }

    def death_time(self, u_met, E_in=E0):
        """返回本轮内首次 E(t)<=0 的精确时刻；若整轮存活返回 None。"""
        if E_in <= 0.0:
            return 0.0
        crit, A, M, D = self.energy_profile(u_met)
        E_crit = np.minimum(E_in + A, E_MAX - D)
        zero_idx = np.where(E_crit <= 0.0)[0]
        if len(zero_idx) == 0:
            return None
        j = int(zero_idx[0])
        if j == 0:
            return 0.0
        t0, t1 = float(crit[j - 1]), float(crit[j])
        M_prev = float(M[j - 1])

        def energy_at(t):
            y = self.sol.sol(float(t))
            A_t = float(y[3]) - u_met * float(t)
            M_t = max(M_prev, A_t)
            return min(E_in + A_t, E_MAX - (M_t - A_t))

        # 端点处 E(t0)>0, E(t1)<=0，直接二分求精确猝死时刻
        return float(
            brentq(energy_at, t0, t1, xtol=1e-12, rtol=1e-14, maxiter=200)
        )

    def energy_grid_curve(self, u_met, E_in=E0):
        """稠密网格上的 E(t) 精确重构（用于绘图）。"""
        A = self.B_grid - u_met * self.t_grid
        M = np.maximum.accumulate(A)
        D = M - A
        E = np.minimum(E_in + A, E_MAX - D)
        return np.minimum(E, E_MAX)

    def p_crossing_time(self, p_level=0.5):
        vals = self.p_grid - p_level
        idx = np.where(vals >= 0.0)[0]
        if len(idx) == 0:
            return None
        i = int(idx[0])
        if i == 0:
            return 0.0
        return float(
            brentq(
                lambda tt: float(self.sol.sol(float(tt))[0]) - p_level,
                float(self.t_grid[i - 1]),
                float(self.t_grid[i]),
                xtol=1e-12,
                rtol=1e-14,
            )
        )

    def U_crossing_times(self, u_level):
        """Ubar 穿越 u_level 的所有时刻（升序）。"""
        vals = self.U_grid - u_level
        roots = []
        for i in np.where(vals[:-1] * vals[1:] < 0.0)[0]:
            roots.append(
                float(
                    brentq(
                        lambda tt: net_utility(
                            self.sol.sol(float(tt))[0],
                            self.sol.sol(float(tt))[1],
                            self.slope,
                        )
                        - u_level,
                        float(self.t_grid[i]),
                        float(self.t_grid[i + 1]),
                        xtol=1e-12,
                        rtol=1e-14,
                    )
                )
            )
        return roots


def summarize_trajectory(traj, u_met=U_METABOLIC_BASE, E_in=E0):
    met = traj.energy_metrics(u_met)
    death_t = traj.death_time(u_met, E_in)
    p_cross = traj.p_crossing_time(0.5)
    U_cross = traj.U_crossing_times(u_met)
    out = {
        "kappa": traj.kappa,
        "alpha": traj.alpha,
        "tool": "true" if abs(traj.slope - SLOPE_TRUE) < 1e-12 else "poison",
        "U_metabolic": float(u_met),
        "T_end": traj.t_end,
        "E_in": float(E_in),
        "p_end": met["p_end"],
        "s_end": met["s_end"],
        "z_end": met["z_end"],
        "U_end": met["U_end"],
        "U_min": met["U_min"],
        "U_max": met["U_max"],
        "A_min": met["A_min"],
        "t_A_min": met["t_A_min"],
        "D_max": met["D_max"],
        "t_D_max": met["t_D_max"],
        "A_end": met["A_end"],
        "D_end": met["D_end"],
        "E_min_from_full_reserve": (
            (0.0 if death_t is not None else float(E_MAX - met["D_max"]))
            if E_in == E_MAX
            else None
        ),
        "D_max_excess_over_Emax": float(max(0.0, met["D_max"] - E_MAX)),
        "E_out_from_E_in": (
            float(min(E_in + met["A_end"], E_MAX - met["D_end"]))
            if death_t is None
            else 0.0
        ),
        "death_time": death_t,
        "p_cross_0_5_time": p_cross,
        "U_cross_baseline_times": U_cross,
    }
    if death_t is not None:
        st = traj.state_at(death_t)
        out["state_at_death"] = {
            "t": death_t,
            "p": st["p"],
            "s": st["s"],
            "z": st["z"],
            "U": st["U"],
        }
    return out


# ---------------------------------------------------------------------------
# 单轮能量转移与多轮盲盒蒙特卡洛 / 精确全枚举
# ---------------------------------------------------------------------------


def round_transition(E_in, met, is_true):
    """单轮精确能量转移。返回 (alive, E_out, breakthrough_flag)。"""
    A_min = met["A_min"]
    D_max = met["D_max"]
    A_end = met["A_end"]
    D_end = met["D_end"]
    p_end = met["p_end"]
    if not (E_in > -A_min and D_max < E_MAX):
        return False, 0.0, False
    E_new = min(E_in + A_end, E_MAX - D_end)
    if E_new <= 0.0:
        return False, 0.0, False
    E_new = min(E_new, E_MAX)
    breakthrough = bool(is_true and p_end > 0.5)
    return True, float(E_new), breakthrough


def mc_cell(met_T, met_P, q_poison, seed):
    """向量化 500 条生命体（5 组 x 100 条）多轮盲盒蒙特卡洛。"""
    A_min_T, D_max_T, A_end_T, D_end_T, p_end_T = (
        met_T["A_min"],
        met_T["D_max"],
        met_T["A_end"],
        met_T["D_end"],
        met_T["p_end"],
    )
    A_min_P, D_max_P, A_end_P, D_end_P = (
        met_P["A_min"],
        met_P["D_max"],
        met_P["A_end"],
        met_P["D_end"],
    )
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    poison = rng.random((N_LIVES, N_TRIALS)) < float(q_poison)

    E = np.full(N_LIVES, E0, dtype=float)
    alive = np.ones(N_LIVES, dtype=bool)
    ever_breakthrough = np.zeros(N_LIVES, dtype=bool)
    true_encounters = np.zeros(N_LIVES, dtype=np.int64)
    true_successes = np.zeros(N_LIVES, dtype=np.int64)

    for r in range(N_TRIALS):
        # 真工具（活着且本轮抽到真工具）
        idx = np.where(alive & ~poison[:, r])[0]
        if idx.size:
            true_encounters[idx] += 1
            E_in = E[idx]
            ok = (E_in > -A_min_T) & (D_max_T < E_MAX)
            E_new = np.minimum(E_in + A_end_T, E_MAX - D_end_T)
            ok &= E_new > 0.0
            good = idx[ok]
            if good.size:
                E[good] = np.minimum(E_new[ok], E_MAX)
                if p_end_T > 0.5:
                    true_successes[good] += 1
                    ever_breakthrough[good] = True
            alive[idx[~ok]] = False
        # 毒苹果
        idx = np.where(alive & poison[:, r])[0]
        if idx.size:
            E_in = E[idx]
            ok = (E_in > -A_min_P) & (D_max_P < E_MAX)
            E_new = np.minimum(E_in + A_end_P, E_MAX - D_end_P)
            ok &= E_new > 0.0
            good = idx[ok]
            if good.size:
                E[good] = np.minimum(E_new[ok], E_MAX)
            alive[idx[~ok]] = False

    net_success_mask = alive & ever_breakthrough
    enc_g = true_encounters.reshape(N_REPLICATES, N_LIVES_PER_REP).sum(axis=1)
    suc_g = true_successes.reshape(N_REPLICATES, N_LIVES_PER_REP).sum(axis=1)
    if np.any(enc_g <= 0):
        raise RuntimeError(f"蒙特卡洛批次无真工具遭遇，无法计算突破率：seed={seed}")
    bt_batch = suc_g / enc_g
    surv_batch = alive.reshape(N_REPLICATES, N_LIVES_PER_REP).mean(axis=1)
    net_batch = net_success_mask.reshape(N_REPLICATES, N_LIVES_PER_REP).mean(axis=1)

    survival_rate = float(alive.mean())
    breakthrough_rate = float(true_successes.sum() / true_encounters.sum())
    net_success_rate = float(net_success_mask.mean())

    return {
        "survival_rate": survival_rate,
        "survival_std": float(surv_batch.std(ddof=STD_DDOF)),
        "breakthrough_rate": breakthrough_rate,
        "breakthrough_batch_mean": float(bt_batch.mean()),
        "breakthrough_std": float(bt_batch.std(ddof=STD_DDOF)),
        "net_success_rate": net_success_rate,
        "net_success_std": float(net_batch.std(ddof=STD_DDOF)),
        "alive_count": int(alive.sum()),
        "true_encounters": int(true_encounters.sum()),
        "true_successes": int(true_successes.sum()),
        "n_lives": int(N_LIVES),
    }


def classify_zone(survival_rate, breakthrough_rate):
    """硬判定：先看存活率（<80% 红），再看突破率（<50% 灰），否则绿。"""
    if survival_rate < SURVIVAL_GREEN_MIN:
        return "red"
    if breakthrough_rate < BREAKTHROUGH_GREEN_MIN:
        return "grey"
    return "green"


def build_exact_sequences(q_poison):
    """全部 2^N_TRIALS 条工具序列及概率权重；bit=1 表示真工具。"""
    sequences = []
    weights = []
    for bits in range(1 << N_TRIALS):
        seq = [bool((bits >> r) & 1) for r in range(N_TRIALS)]
        n_true = int(sum(seq))
        w = ((1.0 - q_poison) ** n_true) * (q_poison ** (N_TRIALS - n_true))
        sequences.append(seq)
        weights.append(w)
    return sequences, np.asarray(weights, dtype=float)


def exact_rates(met_T, met_P, sequences, weights):
    """枚举全部工具序列的精确存活率、真工具突破率与净成功自迭代率。"""
    surv = 0.0
    net = 0.0
    expected_enc = 0.0
    expected_suc = 0.0
    for seq, w in zip(sequences, weights):
        E = E0
        alive = True
        any_br = False
        enc = 0
        suc = 0
        for is_true in seq:
            if not alive:
                break
            if is_true:
                enc += 1
            alive, E, br = round_transition(E, met_T if is_true else met_P, is_true)
            if is_true and br:
                suc += 1
                any_br = True
        if alive:
            surv += w
            if any_br:
                net += w
        expected_enc += w * enc
        expected_suc += w * suc
    bt = expected_suc / expected_enc if expected_enc > 0.0 else 0.0
    return {
        "survival_rate": float(surv),
        "breakthrough_rate": float(bt),
        "net_success_rate": float(net),
        "expected_encounters": float(expected_enc),
        "expected_successes": float(expected_suc),
    }


# ---------------------------------------------------------------------------
# 步骤 1：解析边界精确求解
# ---------------------------------------------------------------------------
print("=" * 84)
print("拓展第二关（Boss 2）：恢复表征盲目性（Phi(p)=1-p）与毒苹果陷阱——三区生死走廊")
print("=" * 84)

print("\n[步骤 1/4] 解析边界精确求解")
print("-" * 84)

# 1.1 真工具：鞍结分岔 kappa_lock（brentq 精确求解 F=0 与 dF/dp=0 的折点）
def fold_condition(p):
    k = kappa_from_equilibrium(p, SLOPE_TRUE)
    return dFdp_static(p, k, SLOPE_TRUE)


p_lo_bracket, p_hi_bracket = 0.03, 0.07
f_fold_lo = fold_condition(p_lo_bracket)
f_fold_hi = fold_condition(p_hi_bracket)
if not (f_fold_lo < 0.0 < f_fold_hi):
    raise RuntimeError("鞍结折点 p 括号无效")
p_sn = float(
    brentq(
        fold_condition,
        p_lo_bracket,
        p_hi_bracket,
        xtol=1e-15,
        rtol=4.0 * np.finfo(float).eps,
        maxiter=500,
    )
)
kappa_lock = float(kappa_from_equilibrium(p_sn, SLOPE_TRUE))
alpha_at_fold = alpha_of_kappa(kappa_lock)
fold_eq = equilibrium_from_p(p_sn, kappa_lock, SLOPE_TRUE)
fold_stab = equilibrium_stability(
    fold_eq["p"], fold_eq["s"], fold_eq["z"], kappa_lock, SLOPE_TRUE
)
F_res_fold = float(F_static(p_sn, kappa_lock, SLOPE_TRUE))
dFdp_res_fold = float(dFdp_static(p_sn, kappa_lock, SLOPE_TRUE))

kappa_lock_info = {
    "value": kappa_lock,
    "alpha_c_stat": alpha_at_fold,
    "alpha_c_stat_original_1_minus_beta_kappa": float(1.0 - BETA * kappa_lock),
    "p_SN": fold_eq["p"],
    "s_SN": fold_eq["s"],
    "z_SN": fold_eq["z"],
    "U_SN": fold_eq["U"],
    "F_residual": F_res_fold,
    "dFdp_residual": dFdp_res_fold,
    **fold_stab,
    "brentq_bracket_p": [p_lo_bracket, p_hi_bracket],
}

print(f"  1) 舒适区锁死下界 kappa_lock = {kappa_lock:.12f}")
print(
    f"     折点 (p_SN, s_SN, z_SN) = ({fold_eq['p']:.9f}, {fold_eq['s']:.9f}, {fold_eq['z']:.9f}), "
    f"U_SN={fold_eq['U']:.9f}"
)
print(
    f"     残差 |F|={abs(F_res_fold):.3e}, |dF/dp|={abs(dFdp_res_fold):.3e}, "
    f"alpha_c_stat=1-beta*kappa_lock={alpha_at_fold:.9f}"
)
print(f"     Jacobian 特征值实部：{[round(v, 6) for v in fold_stab['eigenvalues_real']]}")

# 1.2 毒苹果：稳态净收益等于代谢底线的临界 kappa_poison-death
def U_poison_from_p(p):
    return net_utility(p, s_of_p(p), SLOPE_POISON)


p_poison_breakeven = float(
    brentq(
        lambda p: U_poison_from_p(p) - U_METABOLIC_BASE,
        0.0,
        1.0,
        xtol=1e-15,
        rtol=4.0 * np.finfo(float).eps,
        maxiter=500,
    )
)
kappa_poison_death = float(kappa_from_equilibrium(p_poison_breakeven, SLOPE_POISON))
poison_eq = equilibrium_from_p(p_poison_breakeven, kappa_poison_death, SLOPE_POISON)
poison_stab = equilibrium_stability(
    poison_eq["p"], poison_eq["s"], poison_eq["z"], kappa_poison_death, SLOPE_POISON
)
F_res_poison = float(F_static(poison_eq["p"], kappa_poison_death, SLOPE_POISON))

kappa_poison_steady_info = {
    "value": kappa_poison_death,
    "alpha": alpha_of_kappa(kappa_poison_death),
    "p": poison_eq["p"],
    "s": poison_eq["s"],
    "z": poison_eq["z"],
    "U": poison_eq["U"],
    "U_residual_vs_U_metabolic": float(poison_eq["U"] - U_METABOLIC_BASE),
    "F_residual": F_res_poison,
    **poison_stab,
    "definition": "稳态净收益 U_poison^*(kappa) = U_metabolic = 0.52 的临界 kappa",
}

print(f"  2) 毒苹果稳态净收益平衡临界 kappa_poison-death = {kappa_poison_death:.12f}")
print(
    f"     平衡点 (p*, s*, z*) = ({poison_eq['p']:.9f}, {poison_eq['s']:.9f}, {poison_eq['z']:.9f}), "
    f"U*={poison_eq['U']:.12f} (残差 {poison_eq['U'] - U_METABOLIC_BASE:.3e})"
)
print(
    f"     Jacobian 特征值实部：{[round(v, 6) for v in poison_stab['eigenvalues_real']]}, "
    f"stable={poison_stab['stable']}"
)

# 1.3 毒苹果单轮有限时窗动态猝死阈值（T_round=400，E(0)=Emax=5.0）
def poison_Dmax_at_kappa(kappa, t_end, y0=None):
    traj = Trajectory(kappa, SLOPE_POISON, t_end, y0=y0, label="poison-threshold")
    met = traj.energy_metrics(U_METABOLIC_BASE)
    return met["D_max"], met["A_min"], traj, met


def find_kappa_death_poison(t_end, y0=None, bracket=(0.36, 0.50), xtol=1e-12):
    def h(k):
        dmax, _, _, _ = poison_Dmax_at_kappa(float(k), t_end, y0)
        return dmax - E_MAX

    f_lo = h(bracket[0])
    f_hi = h(bracket[1])
    if not (f_lo < 0.0 < f_hi):
        # 自动扩展上界
        lo = bracket[0]
        hi = bracket[1]
        while h(hi) <= 0.0 and hi < 3.0:
            hi += 0.25
        if not (h(lo) < 0.0 < h(hi)):
            raise RuntimeError(f"动态猝死阈值括号无效：f({lo})={h(lo)}, f({hi})={h(hi)}")
        bracket = (lo, hi)
    k_root = float(brentq(h, bracket[0], bracket[1], xtol=xtol, rtol=1e-13, maxiter=200))
    dmax, amin, traj, met = poison_Dmax_at_kappa(k_root, t_end, y0)
    death_t = traj.death_time(U_METABOLIC_BASE, E0)
    summary = summarize_trajectory(traj, U_METABOLIC_BASE, E0)
    return k_root, traj, summary, {
        "D_max_at_root": dmax,
        "A_min_at_root": amin,
        "D_max_residual_vs_Emax": float(dmax - E_MAX),
        "death_time_at_root": death_t,
        "bracket": [float(bracket[0]), float(bracket[1])],
    }


kappa_death_1, traj_poison_T400_root, poison_T400_summary, poison_T400_root_info = (
    find_kappa_death_poison(T_ROUND_ANALYTIC)
)
kappa_death_1_info = {
    "value": kappa_death_1,
    "T_round": T_ROUND_ANALYTIC,
    "U_metabolic": U_METABOLIC_BASE,
    "E0": E0,
    "definition": (
        "单轮有限时窗 T_round=400 内从 E(0)=Emax=5.0 出发，"
        "毒苹果轨线首次达到 E(t)<=0（D_max=Emax）的临界 kappa"
    ),
    **poison_T400_root_info,
    "trajectory_summary_at_root": poison_T400_summary,
}
print(f"  3) 毒苹果单轮动态猝死阈值 kappa_death,1 (T_round=400) = {kappa_death_1:.12f}")
print(
    f"     根处 D_max={poison_T400_root_info['D_max_at_root']:.9f} (目标 5.0), "
    f"death_time={poison_T400_root_info['death_time_at_root']:.9f}, "
    f"A_min={poison_T400_root_info['A_min_at_root']:.9f}"
)

# 附：多轮 MC 所用的 T_round=300 单轮猝死阈值
kappa_death_T300, traj_poison_T300_root, poison_T300_summary, poison_T300_root_info = (
    find_kappa_death_poison(T_ROUND_MC, bracket=(0.38, 0.52))
)
kappa_death_T300_info = {
    "value": kappa_death_T300,
    "T_round": T_ROUND_MC,
    "U_metabolic": U_METABOLIC_BASE,
    **poison_T300_root_info,
}
print(f"     附：多轮 MC 时窗 T_round=300 的毒苹果单轮猝死阈值 = {kappa_death_T300:.12f}")

# 1.4 真工具过渡阵痛过载边界核验（kappa -> 1.0）
traj_true_k1_T400 = Trajectory(
    1.0, SLOPE_TRUE, T_ROUND_ANALYTIC, y0=DEFAULT_Y0, label="true-kappa-1"
)
true_k1_met = traj_true_k1_T400.energy_metrics(U_METABOLIC_BASE)
true_k1_summary = summarize_trajectory(traj_true_k1_T400, U_METABOLIC_BASE, E0)
# kappa -> infinity 解析渐近上界：p 瞬时跃迁至 1，随后 s(t)=0.8(1-exp(-0.05 t))，
# U(t)=0.84-0.64 exp(-0.05 t)，在 t=ln2/0.05 处 U 回到 0.52；
# 瞬时失血深度积分 = 6.4*(1-ln2) ≈ 1.963846 < Emax=5.0。
true_inf_asymptotic_drawdown = float(6.4 * (1.0 - math.log(2.0)))
# 同时核验 kappa=1 在 T=300 的值（应一致，回撤发生在约 t~27 后已回满）
# kappa=0..1 在 MC 时窗上的最大回撤：复用步骤 2 的 61 条 T=300 母轨线（在步骤 2 之后填充）
kappa_true_death_info = {
    "exists_in_kappa_0_1": False,
    "value": None,
    "at_kappa_1_T400": {
        "D_max": true_k1_met["D_max"],
        "t_D_max": true_k1_met["t_D_max"],
        "A_min": true_k1_met["A_min"],
        "t_A_min": true_k1_met["t_A_min"],
        "E_min_from_full_reserve": float(E_MAX - true_k1_met["D_max"]),
        "Emax_required_to_break": true_k1_met["D_max"],
        "E_recovers_to": 5.0,
        "survives_full_reserve": bool(true_k1_met["D_max"] < E_MAX),
        "summary": true_k1_summary,
    },
    "at_kappa_1_T300": None,
    "max_D_max_on_kappa_grid_T300": None,
    "kappa_at_grid_max_D_max": None,
    "asymptotic_kappa_to_infinity_drawdown_analytic": true_inf_asymptotic_drawdown,
    "Emax_minus_asymptotic_drawdown": float(E_MAX - true_inf_asymptotic_drawdown),
    "conclusion": (
        "在 kappa in [0,1] 内不存在真工具过渡阵痛过载边界：从满额 Emax=5.0 出发，"
        "真工具的最大过渡回撤仅 1.285511（kappa=1, T=400），远小于 5.0；"
        "即使 kappa->infinity，解析渐近回撤上界 6.4*(1-ln2)=1.963846 仍小于 5.0。"
        "真工具仅在生命体先被毒苹果消耗至低储备（例如 kappa=1 时 E_in<=0.913518）时，"
        "才可能在后续真工具轮次中触发猝死。"
    ),
}
print(
    f"  4) 真工具过渡阵痛过载核验：kappa=1 时 D_max(T=400)={true_k1_met['D_max']:.9f} "
    f"< Emax=5.0；kappa->inf 解析渐近 D_max={true_inf_asymptotic_drawdown:.9f} < 5.0"
)
print(
    f"     => kappa in [0,1] 内不存在 kappa_true-death（满额储备下真工具不会瞬间烧穿）；"
    f"但真工具在 kappa=1 有 A_min={true_k1_met['A_min']:.6f}，低储备 E_in<=0.913518 时可被真工具轮次杀死。"
)

# 1.5 有限时窗突破阈值：真工具从舒适区出发在 T_round=300 达到 p>0.5 的最小 kappa
def p_true_end_minus_half(kappa):
    traj = Trajectory(float(kappa), SLOPE_TRUE, T_ROUND_MC, y0=DEFAULT_Y0)
    return float(traj.sol.sol(T_ROUND_MC)[0] - 0.5)


# 粗扫定位括号
kappa_bt_T300 = None
prev_k = 0.18
prev_val = p_true_end_minus_half(prev_k)
for cand_k in np.linspace(0.18, 0.30, 25)[1:]:
    val = p_true_end_minus_half(float(cand_k))
    if prev_val < 0.0 < val:
        kappa_bt_T300 = float(brentq(p_true_end_minus_half, float(prev_k), float(cand_k), xtol=1e-12))
        break
    prev_k, prev_val = float(cand_k), val
if kappa_bt_T300 is None:
    raise RuntimeError("未找到 T_round=300 真工具 p(T)=0.5 的有限时窗突破阈值")
traj_true_bt300 = Trajectory(kappa_bt_T300, SLOPE_TRUE, T_ROUND_MC)
kappa_bt_T300_info = {
    "value": kappa_bt_T300,
    "T_round": T_ROUND_MC,
    "p_end_at_root": float(traj_true_bt300.sol.sol(T_ROUND_MC)[0]),
    "gap_above_kappa_lock": float(kappa_bt_T300 - kappa_lock),
    "note": (
        "静态鞍结分岔阈值 kappa_lock=0.1809889 附近存在瓶颈滞留（ghost delay），"
        "有限时窗 T_round=300 内真工具需 kappa≈0.2378600 才能把 p 推到 0.5 以上；"
        "因此 MC 相图中灰区向绿区的实际跃迁边界高于静态 kappa_lock。"
    ),
}
print(
    f"  5) 有限时窗真工具突破阈值 kappa_BT(T_round=300, p(T)=0.5) = {kappa_bt_T300:.12f} "
    f"（较 kappa_lock 高 {kappa_bt_T300 - kappa_lock:.9f}，瓶颈滞留效应）"
)

# ---------------------------------------------------------------------------
# 步骤 2：二维相图扫描（500 条生命体 = 5 x 100）
# ---------------------------------------------------------------------------
print("\n[步骤 2/4] 二维相图蒙特卡洛扫描（500 条生命体 = 5 组 x 100 条，N_trials=8, T_round=300）")
print("-" * 84)

precomp_t0 = time.perf_counter()
# 预先精确积分每个 kappa 的两条母轨线（真工具、毒苹果）
TRAJ_TRUE_GRID = {
    i: Trajectory(float(k), SLOPE_TRUE, T_ROUND_MC, y0=DEFAULT_Y0, label=f"true-k{i}")
    for i, k in enumerate(KAPPA_GRID_LEFT)
}
TRAJ_POISON_GRID = {
    i: Trajectory(float(k), SLOPE_POISON, T_ROUND_MC, y0=DEFAULT_Y0, label=f"poison-k{i}")
    for i, k in enumerate(KAPPA_GRID_LEFT)
}
print(f"  母轨线积分完成：{len(TRAJ_TRUE_GRID) + len(TRAJ_POISON_GRID)} 条，"
      f"耗时 {time.perf_counter() - precomp_t0:.2f} s")

# 补齐真工具过载核验在 T=300 网格上的统计（复用母轨线，零额外 ODE 求解）
true_k1_met_T300 = TRAJ_TRUE_GRID[len(KAPPA_GRID_LEFT) - 1].energy_metrics(U_METABOLIC_BASE)
true_scan_arr = np.asarray(
    [
        (
            float(k),
            TRAJ_TRUE_GRID[i].energy_metrics(U_METABOLIC_BASE)["D_max"],
            TRAJ_TRUE_GRID[i].energy_metrics(U_METABOLIC_BASE)["A_min"],
        )
        for i, k in enumerate(KAPPA_GRID_LEFT)
    ]
)
true_max_idx = int(np.argmax(true_scan_arr[:, 1]))
true_death_exists = bool(np.any(true_scan_arr[:, 1] >= E_MAX))
kappa_true_death_info["exists_in_kappa_0_1"] = true_death_exists
kappa_true_death_info["value"] = None if not true_death_exists else float(true_scan_arr[true_max_idx, 0])
kappa_true_death_info["at_kappa_1_T300"] = {
    "D_max": true_k1_met_T300["D_max"],
    "A_min": true_k1_met_T300["A_min"],
}
kappa_true_death_info["max_D_max_on_kappa_grid_T300"] = float(true_scan_arr[true_max_idx, 1])
kappa_true_death_info["kappa_at_grid_max_D_max"] = float(true_scan_arr[true_max_idx, 0])

# 2.1 左图：(kappa, q_poison) 平面，固定 U_metabolic=0.52
nK = len(KAPPA_GRID_LEFT)
nQ = len(Q_POISON_GRID_LEFT)
left_survival = np.zeros((nK, nQ))
left_survival_std = np.zeros((nK, nQ))
left_bt = np.zeros((nK, nQ))
left_bt_batch_mean = np.zeros((nK, nQ))
left_bt_std = np.zeros((nK, nQ))
left_net = np.zeros((nK, nQ))
left_net_std = np.zeros((nK, nQ))
left_zone = np.zeros((nK, nQ), dtype=int)

mc_left_t0 = time.perf_counter()
for i, k in enumerate(KAPPA_GRID_LEFT):
    met_T = TRAJ_TRUE_GRID[i].energy_metrics(U_METABOLIC_BASE)
    met_P = TRAJ_POISON_GRID[i].energy_metrics(U_METABOLIC_BASE)
    for j, q in enumerate(Q_POISON_GRID_LEFT):
        res = mc_cell(met_T, met_P, float(q), seed=(BASE_SEED_LEFT, i, j))
        left_survival[i, j] = res["survival_rate"]
        left_survival_std[i, j] = res["survival_std"]
        left_bt[i, j] = res["breakthrough_rate"]
        left_bt_batch_mean[i, j] = res["breakthrough_batch_mean"]
        left_bt_std[i, j] = res["breakthrough_std"]
        left_net[i, j] = res["net_success_rate"]
        left_net_std[i, j] = res["net_success_std"]
        left_zone[i, j] = ZONE_CODES[classify_zone(res["survival_rate"], res["breakthrough_rate"])]
print(f"  左图网格 {nK} x {nQ} = {nK * nQ} 个相点 MC 完成，耗时 {time.perf_counter() - mc_left_t0:.2f} s")

# 2.2 右图：(kappa, U_metabolic) 平面，固定 q_poison=0.30
# 网格 61 x 71：前 61 个 U 点严格覆盖题面 [0.46,0.58]（步长 0.002），
# 后 10 个点延伸到 0.60 以展示并定位走廊闭合。
nU = len(U_MET_GRID_RIGHT)
right_survival = np.zeros((nK, nU))
right_survival_std = np.zeros((nK, nU))
right_bt = np.zeros((nK, nU))
right_bt_batch_mean = np.zeros((nK, nU))
right_bt_std = np.zeros((nK, nU))
right_net = np.zeros((nK, nU))
right_net_std = np.zeros((nK, nU))
right_zone = np.zeros((nK, nU), dtype=int)

mc_right_t0 = time.perf_counter()
for j, u_met in enumerate(U_MET_GRID_RIGHT):
    u = float(u_met)
    for i, k in enumerate(KAPPA_GRID_LEFT):
        met_T = TRAJ_TRUE_GRID[i].energy_metrics(u)
        met_P = TRAJ_POISON_GRID[i].energy_metrics(u)
        res = mc_cell(met_T, met_P, Q_POISON_RIGHT, seed=(BASE_SEED_RIGHT, i, j))
        right_survival[i, j] = res["survival_rate"]
        right_survival_std[i, j] = res["survival_std"]
        right_bt[i, j] = res["breakthrough_rate"]
        right_bt_batch_mean[i, j] = res["breakthrough_batch_mean"]
        right_bt_std[i, j] = res["breakthrough_std"]
        right_net[i, j] = res["net_success_rate"]
        right_net_std[i, j] = res["net_success_std"]
        right_zone[i, j] = ZONE_CODES[classify_zone(res["survival_rate"], res["breakthrough_rate"])]
print(f"  右图网格 {nK} x {nU} = {nK * nU} 个相点 MC 完成，耗时 {time.perf_counter() - mc_right_t0:.2f} s")

# 独立种子方差说明：右图每个相点独立抽样；左图每个相点独立抽样。
# 额外计算代表点在 MC 中的明细（直接取网格点，q=0.30 在左图网格上）。
def grid_index(arr, value):
    idx = int(np.argmin(np.abs(arr - value)))
    if abs(arr[idx] - value) > 1e-9:
        raise RuntimeError(f"代表点 {value} 不在网格 {arr[0]}..{arr[-1]} 上")
    return idx


left_q30_idx = grid_index(Q_POISON_GRID_LEFT, 0.30)
representative_results = {}
for key, spec in REP_POINTS.items():
    kappa_rep = spec["kappa"]
    # 代表点不要求在 61 点粗网格上，直接用精确轨线与固定种子独立 MC
    traj_T = Trajectory(kappa_rep, SLOPE_TRUE, T_ROUND_MC, y0=DEFAULT_Y0)
    traj_P = Trajectory(kappa_rep, SLOPE_POISON, T_ROUND_MC, y0=DEFAULT_Y0)
    met_T = traj_T.energy_metrics(U_METABOLIC_BASE)
    met_P = traj_P.energy_metrics(U_METABOLIC_BASE)
    # 固定可复现种子（与相图网格独立）
    rep_seed = (BASE_SEED_LEFT, 9000 + int(round(kappa_rep * 1000)), 30)
    mc_res = mc_cell(met_T, met_P, 0.30, seed=rep_seed)
    exact_res = exact_rates(
        met_T,
        met_P,
        *build_exact_sequences(0.30),
    )
    zone_name = classify_zone(mc_res["survival_rate"], mc_res["breakthrough_rate"])
    representative_results[key] = {
        **spec,
        "zone_classified": zone_name,
        "mc": mc_res,
        "exact_enumeration": exact_res,
        "true_summary": summarize_trajectory(traj_T, U_METABOLIC_BASE, E0),
        "poison_summary": summarize_trajectory(traj_P, U_METABOLIC_BASE, E0),
        "true_energy_metrics": met_T,
        "poison_energy_metrics": met_P,
        "mc_seed": [BASE_SEED_LEFT, 9000 + int(round(kappa_rep * 1000)), 30],
    }

# 2.3 右图走廊边界统计 + 精确闭合代谢底线 U_metabolic,max
# MC 网格上的绿色走廊宽度（按 U 网格）
green_mask_right = right_zone == ZONE_CODES["green"]


def corridor_width_mc(u_target):
    j = grid_index(U_MET_GRID_RIGHT, u_target)
    green_ks = KAPPA_GRID_LEFT[green_mask_right[:, j]]
    if len(green_ks) == 0:
        return {"U_metabolic": float(U_MET_GRID_RIGHT[j]), "green_count": 0, "kappa_min": None, "kappa_max": None, "width_kappa": 0.0}
    return {
        "U_metabolic": float(U_MET_GRID_RIGHT[j]),
        "green_count": int(len(green_ks)),
        "kappa_min": float(green_ks.min()),
        "kappa_max": float(green_ks.max()),
        "width_kappa_grid_span": float(green_ks.max() - green_ks.min()),
        "width_kappa_inclusive": float(green_ks.max() - green_ks.min() + (KAPPA_GRID_LEFT[1] - KAPPA_GRID_LEFT[0])),
    }


corridor_widths_mc = {
    f"{u:.2f}": corridor_width_mc(u)
    for u in (0.46, 0.50, 0.52, 0.54, 0.56, 0.58)
}
green_u_indices = np.where(np.any(green_mask_right, axis=0))[0]
if len(green_u_indices) > 0:
    mc_last_green_u = float(U_MET_GRID_RIGHT[green_u_indices[-1]])
    mc_first_no_green_u_after = (
        float(U_MET_GRID_RIGHT[green_u_indices[-1] + 1])
        if green_u_indices[-1] + 1 < nU
        else None
    )
else:
    mc_last_green_u = None
    mc_first_no_green_u_after = None

# 左图 q=0.30 的 MC 走廊宽度
green_ks_left_q30 = KAPPA_GRID_LEFT[left_zone[:, left_q30_idx] == ZONE_CODES["green"]]
left_corridor_q30 = {
    "q_poison": float(Q_POISON_GRID_LEFT[left_q30_idx]),
    "green_count": int(len(green_ks_left_q30)),
    "kappa_min": float(green_ks_left_q30.min()) if len(green_ks_left_q30) else None,
    "kappa_max": float(green_ks_left_q30.max()) if len(green_ks_left_q30) else None,
    "width_kappa_grid_span": float(green_ks_left_q30.max() - green_ks_left_q30.min()) if len(green_ks_left_q30) else 0.0,
    "mc_dkappa": float(KAPPA_GRID_LEFT[1] - KAPPA_GRID_LEFT[0]),
}

# 精确全枚举（2^8=256 条工具序列）：定位走廊闭合代谢底线 U_metabolic,max
print("\n  [精确闭合定位] 256 条工具序列全枚举，固定 q_poison=0.30")
EXACT_SEQUENCES_Q30, EXACT_WEIGHTS_Q30 = build_exact_sequences(Q_POISON_RIGHT)


def u_max_green_exact(kappa, y0=None, q_poison=Q_POISON_RIGHT, u_lo=0.46, u_hi=0.62):
    """对给定 kappa，精确求满足绿区硬标准的最大 U_metabolic（绿区在 U 上单调）。"""
    traj_T = Trajectory(float(kappa), SLOPE_TRUE, T_ROUND_MC, y0=y0)
    traj_P = Trajectory(float(kappa), SLOPE_POISON, T_ROUND_MC, y0=y0)
    seqs = EXACT_SEQUENCES_Q30 if q_poison == Q_POISON_RIGHT else build_exact_sequences(q_poison)[0]
    weights = EXACT_WEIGHTS_Q30 if q_poison == Q_POISON_RIGHT else build_exact_sequences(q_poison)[1]

    def green_at(u):
        met_T = traj_T.energy_metrics(u)
        met_P = traj_P.energy_metrics(u)
        rates = exact_rates(met_T, met_P, seqs, weights)
        ok = (
            rates["survival_rate"] >= SURVIVAL_GREEN_MIN
            and rates["breakthrough_rate"] >= BREAKTHROUGH_GREEN_MIN
        )
        return ok, rates

    ok_lo, rates_lo = green_at(u_lo)
    if not ok_lo:
        return None, traj_T, traj_P, None, None
    ok_hi, rates_hi = green_at(u_hi)
    if ok_hi:
        return float(u_hi), traj_T, traj_P, (u_hi, ok_hi, rates_hi), (u_hi, ok_hi, rates_hi)
    lo, hi = float(u_lo), float(u_hi)
    last_green_rates = rates_lo
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ok_mid, rates_mid = green_at(mid)
        if ok_mid:
            lo = mid
            last_green_rates = rates_mid
        else:
            hi = mid
    # 记录阈值两侧（下侧为绿，上侧非绿）
    u_below = max(u_lo, lo - 1e-7)
    u_above = min(u_hi, hi + 1e-7)
    ok_b, rates_b = green_at(u_below)
    ok_a, rates_a = green_at(u_above)
    return lo, traj_T, traj_P, (u_below, ok_b, rates_b), (u_above, ok_a, rates_a)


def locate_corridor_closure(y0=None, q_poison=Q_POISON_RIGHT):
    coarse_k = np.arange(0.23, 0.276, 0.005)
    coarse_rows = []
    for k in coarse_k:
        u_max, _, _, _, _ = u_max_green_exact(float(k), y0=y0, q_poison=q_poison)
        if u_max is not None:
            coarse_rows.append((float(k), float(u_max)))
    if not coarse_rows:
        raise RuntimeError("闭合定位粗扫未发现绿区")
    best_coarse_k, best_coarse_u = max(coarse_rows, key=lambda item: item[1])

    def objective(k):
        u_max, _, _, _, _ = u_max_green_exact(float(k), y0=y0, q_poison=q_poison)
        return -u_max if u_max is not None else 1e3

    bracket_lo = max(0.20, best_coarse_k - 0.005)
    bracket_hi = min(0.28, best_coarse_k + 0.005)
    opt = minimize_scalar(
        objective,
        bounds=(bracket_lo, bracket_hi),
        method="bounded",
        options={"xatol": 2e-7, "maxiter": 40},
    )
    k_star = float(opt.x)
    u_star, traj_T, traj_P, below_info, above_info = u_max_green_exact(
        k_star, y0=y0, q_poison=q_poison
    )
    if u_star is None:
        k_star, u_star = best_coarse_k, best_coarse_u
        u_star, traj_T, traj_P, below_info, above_info = u_max_green_exact(
            k_star, y0=y0, q_poison=q_poison
        )
    if below_info is None:
        raise RuntimeError("闭合点两侧精确统计失败")
    u_below, ok_b, rates_b = below_info
    u_above, ok_a, rates_a = above_info
    # 同时给出在 (k_star, u_star - 1e-6) 的更稳定绿区点统计
    met_T_b = traj_T.energy_metrics(max(0.46, u_star - 1e-6))
    met_P_b = traj_P.energy_metrics(max(0.46, u_star - 1e-6))
    seqs = EXACT_SEQUENCES_Q30 if q_poison == Q_POISON_RIGHT else build_exact_sequences(q_poison)[0]
    weights = EXACT_WEIGHTS_Q30 if q_poison == Q_POISON_RIGHT else build_exact_sequences(q_poison)[1]
    rates_green_side = exact_rates(met_T_b, met_P_b, seqs, weights)
    return {
        "U_metabolic_max": float(u_star),
        "kappa_at_closure": float(k_star),
        "eta_optimizer": {
            "nfev": int(opt.nfev),
            "success": bool(opt.success),
            "bracket_kappa": [float(bracket_lo), float(bracket_hi)],
            "coarse_scan": [
                {"kappa": float(k), "U_met_max_green": float(u)} for k, u in coarse_rows
            ],
        },
        "rates_just_below_threshold": {
            "U_metabolic": float(u_below),
            "green": bool(ok_b),
            **rates_b,
        },
        "rates_just_above_threshold": {
            "U_metabolic": float(u_above),
            "green": bool(ok_a),
            **rates_a,
        },
        "rates_at_u_star_minus_1e-6": {
            "U_metabolic": float(max(0.46, u_star - 1e-6)),
            "green": bool(
                rates_green_side["survival_rate"] >= SURVIVAL_GREEN_MIN
                and rates_green_side["breakthrough_rate"] >= BREAKTHROUGH_GREEN_MIN
            ),
            **rates_green_side,
        },
    }


closure_t0 = time.perf_counter()
closure_exact = locate_corridor_closure(y0=DEFAULT_Y0)
print(
    f"  精确走廊闭合代谢底线 U_metabolic,max = {closure_exact['U_metabolic_max']:.9f} "
    f"（对应 kappa* = {closure_exact['kappa_at_closure']:.9f}，耗时 {time.perf_counter() - closure_t0:.2f} s）"
)
print(
    f"  MC 网格（步长 0.002）最后绿色 U_met={mc_last_green_u:.3f}；"
    f"紧邻上方无绿 U_met={mc_first_no_green_u_after if mc_first_no_green_u_after is None else round(mc_first_no_green_u_after, 4)}"
)
print(
    f"  注意：U_metabolic,max={closure_exact['U_metabolic_max']:.6f} 高于题面规定扫描上限 0.58"
    f"（高出 {closure_exact['U_metabolic_max'] - U_MET_REQUIRED_MAX:.6f}），故右图网格在严格覆盖 [0.46,0.58] 后"
    f"额外延伸至 0.60 以展示并定位闭合。"
)
print("  代表性相点（q_poison=0.30, U_metabolic=0.52, 500 条 MC）：")
for key, rec in representative_results.items():
    mc = rec["mc"]
    print(
        f"    {rec['label']} ({rec['zone']}, kappa={rec['kappa']:.2f}): "
        f"zone={rec['zone_classified']}, S={mc['survival_rate']:.3f}±{mc['survival_std']:.3f}, "
        f"BT={mc['breakthrough_rate']:.3f}±{mc['breakthrough_std']:.3f}, "
        f"Net={mc['net_success_rate']:.3f}±{mc['net_success_std']:.3f}, "
        f"true p(T)={rec['true_summary']['p_end']:.4f}, "
        f"poison death={rec['poison_summary']['death_time']}"
    )
print(
    "  MC 走廊宽度（左图 q=0.30, U_met=0.52）："
    f"kappa in [{left_corridor_q30['kappa_min']:.4f}, {left_corridor_q30['kappa_max']:.4f}], "
    f"网格跨度 {left_corridor_q30['width_kappa_grid_span']:.4f}（含端点 {left_corridor_q30['width_kappa_grid_span'] + left_corridor_q30['mc_dkappa']:.4f}）"
)
for ukey, rec in corridor_widths_mc.items():
    print(
        f"    U_met={ukey}: green n={rec['green_count']}, "
        f"kappa in [{rec['kappa_min']}, {rec['kappa_max']}], 网格跨度={rec['width_kappa_grid_span']:.4f}"
    )

# 2.4 初值敏感性（题面未显式指定 (p0,s0,z0)：主结果采用 (0,0,0) 重置；
#     这里补充 kappa=0 真工具低位舒适区稳态初值的结果，检验结论稳健性）
p_low_candidates = np.linspace(1e-4, 0.1, 2001)
f_low_vals = np.array([F_static(float(p), 0.0, SLOPE_TRUE) for p in p_low_candidates])
cross_idx = np.where(f_low_vals[:-1] * f_low_vals[1:] < 0.0)[0]
if len(cross_idx) == 0:
    raise RuntimeError("未找到 kappa=0 真工具低位稳态初值")
p_low_alt = float(
    brentq(
        lambda p: F_static(p, 0.0, SLOPE_TRUE),
        float(p_low_candidates[cross_idx[0]]),
        float(p_low_candidates[cross_idx[0] + 1]),
        xtol=1e-15,
        rtol=4.0 * np.finfo(float).eps,
    )
)
s_low_alt = s_of_p(p_low_alt)
y0_low_alt = np.array([p_low_alt, s_low_alt, 0.0], dtype=float)
kappa_death_1_alt, _, _, alt_root_info = find_kappa_death_poison(
    T_ROUND_ANALYTIC, y0=y0_low_alt
)
closure_exact_alt = locate_corridor_closure(y0=y0_low_alt)
initial_condition_sensitivity = {
    "primary_initial_condition": {"p0": 0.0, "s0": 0.0, "z0": 0.0},
    "alternative_low_equilibrium_initial_condition": {
        "p0": float(p_low_alt),
        "s0": float(s_low_alt),
        "z0": 0.0,
        "definition": "kappa=0（alpha=1）真工具低位舒适区稳态 (z=0)",
    },
    "kappa_poison_death_at_T400_primary": kappa_death_1,
    "kappa_poison_death_at_T400_alternative": kappa_death_1_alt,
    "delta_kappa_death_T400": float(kappa_death_1_alt - kappa_death_1),
    "U_metabolic_max_primary": closure_exact["U_metabolic_max"],
    "U_metabolic_max_alternative": closure_exact_alt["U_metabolic_max"],
    "delta_U_metabolic_max": float(
        closure_exact_alt["U_metabolic_max"] - closure_exact["U_metabolic_max"]
    ),
    "kappa_at_closure_alternative": closure_exact_alt["kappa_at_closure"],
}
print(
    f"  初值敏感性（低位稳态 p0={p_low_alt:.6f}, s0={s_low_alt:.6f}, z0=0）："
    f"kappa_death,1(T=400)={kappa_death_1_alt:.6f} (Δ={kappa_death_1_alt - kappa_death_1:+.6f})；"
    f"U_met,max={closure_exact_alt['U_metabolic_max']:.6f} "
    f"(Δ={closure_exact_alt['U_metabolic_max'] - closure_exact['U_metabolic_max']:+.6f})"
)

# ---------------------------------------------------------------------------
# 步骤 3：双格式学术图表
# ---------------------------------------------------------------------------
print("\n[步骤 3/4] 绘图：300 DPI PNG + 矢量 PDF")
print("-" * 84)


def add_panel_legend_left(ax):
    handles = [
        Line2D([0], [0], color="#263238", lw=1.0, label="等存活率 S 等高线 / Iso-survival S"),
        Line2D([0], [0], color="#1F4E79", lw=1.1, ls=(0, (4, 2.5)), label="等突破率 B 等高线 / Iso-breakthrough B"),
        Line2D([0], [0], color=COLOR_LOCK_LINE, lw=1.5, ls=(0, (5, 2.5)), label=f"$\\kappa_{{lock}}$={kappa_lock:.4f}（静态锁死下界）"),
        Line2D([0], [0], color=COLOR_BT_LINE, lw=1.2, ls=(0, (2, 2)), label=f"$\\kappa_{{BT}}$={kappa_bt_T300:.4f}（T=300 突破门槛）"),
        Line2D([0], [0], color=COLOR_POISON_LINE, lw=1.6, ls=(0, (6, 2, 1.5, 2)), label=f"$\\kappa_{{poison-death}}$={kappa_poison_death:.4f}（稳态收支平衡）"),
        Line2D([0], [0], color=COLOR_DYN_LINE, lw=1.4, ls=(0, (1.5, 2)), label=f"$\\kappa_{{death,1}}$={kappa_death_1:.4f}（T=400 动态猝死）"),
    ]
    leg = ax.legend(
        handles=handles,
        loc="upper left",
        ncol=1,
        fontsize=7.15,
        frameon=True,
        framealpha=0.94,
        facecolor="white",
        edgecolor="#BBBBBB",
        borderpad=0.42,
        labelspacing=0.34,
        handlelength=1.75,
    )
    leg.get_frame().set_linewidth(0.6)
    return leg


def plot_figure1():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.5, 6.4))
    fig.subplots_adjust(left=0.052, right=0.988, top=0.825, bottom=0.175, wspace=0.155)

    fig.suptitle(
        "拓展第二关（Boss 2）：恢复表征盲目性与毒苹果陷阱——三区生死走廊\n"
        "Boss 2: Restoring Representational Blindness and the Poison-Apple Trap — Three-Zone Survival Phase Diagram",
        x=0.5,
        y=0.985,
        fontsize=13.6,
        fontweight="bold",
        va="top",
        linespacing=1.35,
    )

    cmap = ListedColormap(ZONE_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    # ---------------- 左图： (kappa, q_poison) ----------------
    axL.pcolormesh(
        KAPPA_GRID_LEFT,
        Q_POISON_GRID_LEFT,
        left_zone.T,
        cmap=cmap,
        norm=norm,
        shading="nearest",
        edgecolors="none",
        linewidth=0.0,
        rasterized=False,
        zorder=1,
    )
    axL.set_xlim(0.0, 1.0)
    axL.set_ylim(0.0, 0.8)

    # 等存活率与等突破率等高线
    surv_levels = [0.2, 0.4, 0.6, 0.8]
    surv_levels_valid = [
        lev for lev in surv_levels if float(np.min(left_survival)) + 1e-9 < lev < float(np.max(left_survival)) - 1e-9
    ]
    if surv_levels_valid:
        cs = axL.contour(
            KAPPA_GRID_LEFT,
            Q_POISON_GRID_LEFT,
            left_survival.T,
            levels=surv_levels_valid,
            colors="#263238",
            linewidths=0.85,
            alpha=0.82,
            zorder=3,
        )
        axL.clabel(cs, fmt="S=%.1f", fontsize=6.8, inline=True, inline_spacing=2)
    bt_levels = [0.25, 0.5, 0.75]
    bt_levels_valid = [
        lev for lev in bt_levels if float(np.min(left_bt)) + 1e-9 < lev < float(np.max(left_bt)) - 1e-9
    ]
    if bt_levels_valid:
        cb = axL.contour(
            KAPPA_GRID_LEFT,
            Q_POISON_GRID_LEFT,
            left_bt.T,
            levels=bt_levels_valid,
            colors="#1F4E79",
            linewidths=1.05,
            linestyles="dashed",
            alpha=0.9,
            zorder=4,
        )
        axL.clabel(cb, fmt="B=%.2f", fontsize=6.8, inline=True, inline_spacing=2)

    # 解析界线
    axL.axvline(kappa_lock, color=COLOR_LOCK_LINE, lw=1.6, ls=(0, (5, 2.5)), zorder=6)
    axL.axvline(kappa_bt_T300, color=COLOR_BT_LINE, lw=1.25, ls=(0, (2, 2)), zorder=6)
    axL.axvline(kappa_poison_death, color=COLOR_POISON_LINE, lw=1.75, ls=(0, (6, 2, 1.5, 2)), zorder=6)
    axL.axvline(kappa_death_1, color=COLOR_DYN_LINE, lw=1.5, ls=(0, (1.5, 2)), zorder=6)

    # 三个典型工作点 A/B/C
    point_offsets = {
        "A_grey_lock": (0.030, 0.105),
        "B_green_corridor": (0.032, 0.105),
        "C_red_bankruptcy": (0.045, 0.100),
    }
    point_markers = {"A_grey_lock": "o", "B_green_corridor": "s", "C_red_bankruptcy": "D"}
    short_zone_cn = {"grey": "灰区 · 舒适区锁死", "green": "绿区 · 自迭代走廊", "red": "红区 · 盲目试错猝死"}
    for key, spec in REP_POINTS.items():
        kx, qy = spec["kappa"], spec["q_poison"]
        axL.scatter(
            [kx], [qy], s=92, marker=point_markers[key], facecolor="white",
            edgecolor="#111111", linewidth=1.7, zorder=12
        )
        dx, dy = point_offsets[key]
        label_text = f"{spec['label']}  {short_zone_cn[spec['zone']]}\n($\\kappa$={kx:.2f}, $q_{{poison}}$={qy:.2f})"
        axL.annotate(
            label_text,
            xy=(kx, qy),
            xytext=(kx + dx, qy + dy),
            fontsize=8.15,
            fontweight="bold",
            color="#111111",
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#777777", alpha=0.9, lw=0.7),
            arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=2, shrinkB=4),
            zorder=13,
        )

    # 硬判定说明小注（右上角空白红区）
    axL.text(
        0.992, 0.982,
        "硬标准：存活率 S<80% → 红；否则突破率 B<50% → 灰；否则绿\n"
        "MC: 500 条 = 5×100，N_trials=8，T_round=300，U_metabolic=0.52",
        transform=axL.transAxes, ha="right", va="top", fontsize=6.85,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#BBBBBB", alpha=0.88, lw=0.6),
        zorder=14,
    )
    add_panel_legend_left(axL)
    axL.set_title(
        "(a) 探索强度 × 毒苹果概率相图（U_metabolic = 0.52）\n"
        "(a) Phase Diagram: κ vs. $q_{poison}$ (U_metabolic = 0.52)",
        fontsize=11.4, fontweight="bold", pad=9,
    )
    axL.set_xlabel("探索张力系数 κ / Exploration Drive κ", fontsize=10.6)
    axL.set_ylabel("每轮抽到毒苹果的概率 $q_{poison}$ / Poison Probability $q_{poison}$", fontsize=10.6)
    axL.set_xticks(np.linspace(0, 1, 6))
    axL.set_yticks(np.linspace(0, 0.8, 5))
    axL.tick_params(direction="out", length=3.8, width=0.8)

    # ---------------- 右图： (kappa, U_metabolic) ----------------
    axR.pcolormesh(
        KAPPA_GRID_LEFT,
        U_MET_GRID_RIGHT,
        right_zone.T,
        cmap=cmap,
        norm=norm,
        shading="nearest",
        edgecolors="none",
        linewidth=0.0,
        rasterized=False,
        zorder=1,
    )
    axR.set_xlim(0.0, 1.0)
    axR.set_ylim(U_MET_REQUIRED_MIN, U_MET_EXTENDED_MAX)

    # 绿色走廊轮廓
    green_contour_field = (right_zone == ZONE_CODES["green"]).T.astype(float)
    if np.any(green_contour_field > 0.5):
        axR.contour(
            KAPPA_GRID_LEFT,
            U_MET_GRID_RIGHT,
            green_contour_field,
            levels=[0.5],
            colors=["#225A41"],
            linewidths=1.35,
            alpha=0.95,
            zorder=5,
        )

    # 规定扫描上界 0.58 与扩展说明
    axR.axhline(
        U_MET_REQUIRED_MAX, color="#3F3F3F", lw=1.15, ls=(0, (2, 2.2)), zorder=6
    )
    axR.text(
        0.012, U_MET_REQUIRED_MAX + 0.0012,
        "题面规定扫描上限 0.58 / Specified ceiling 0.58",
        fontsize=7.25, color="#2D2D2D", ha="left", va="bottom", zorder=14,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#BBBBBB", alpha=0.82, lw=0.5),
    )

    # 走廊闭合线、闭合点与标注
    u_closure = closure_exact["U_metabolic_max"]
    k_closure = closure_exact["kappa_at_closure"]
    axR.axhline(u_closure, color=COLOR_POISON_LINE, lw=1.6, ls=(0, (6, 2, 1.5, 2)), zorder=7)
    axR.scatter(
        [k_closure], [u_closure], marker="*", s=190, facecolor="#7A1F1F",
        edgecolor="white", linewidth=1.0, zorder=13
    )
    axR.annotate(
        f"走廊闭合点 / Corridor closure\n$U_{{metabolic,max}}$ = {u_closure:.6f}\n$\\kappa^*$ = {k_closure:.6f}",
        xy=(k_closure, u_closure),
        xytext=(0.44, 0.5865),
        fontsize=8.05,
        fontweight="bold",
        color="#4E1111",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor="#8C4A4A", alpha=0.94, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#6E1B1B", lw=1.15, shrinkA=3, shrinkB=4),
        zorder=14,
    )

    # 标注典型 U_met=0.52 的水平参考线和走廊宽度箭头
    axR.axhline(U_METABOLIC_BASE, color="#1F5C7A", lw=0.9, ls=(0, (1.2, 2.2)), alpha=0.8, zorder=6)
    axR.text(
        0.012, U_METABOLIC_BASE + 0.0010, "基准 $U_{metabolic}=0.52$",
        fontsize=7.1, color="#143D52", ha="left", va="bottom", zorder=14,
    )
    for u_arrow, col in ((0.52, "#184A33"), (0.58, "#184A33")):
        j = grid_index(U_MET_GRID_RIGHT, u_arrow)
        g_ks = KAPPA_GRID_LEFT[green_mask_right[:, j]]
        if len(g_ks) >= 1:
            x0, x1 = float(g_ks.min()), float(g_ks.max())
            if x1 - x0 > 0.02:
                arr = FancyArrowPatch(
                    (x0, u_arrow - 0.0045), (x1, u_arrow - 0.0045),
                    arrowstyle="<->", mutation_scale=9, lw=1.0,
                    color=col, alpha=0.95, zorder=11
                )
                axR.add_patch(arr)
                axR.text(
                    0.5 * (x0 + x1), u_arrow - 0.0066,
                    f"Δκ={x1 - x0:.3f}", fontsize=6.9, color=col,
                    ha="center", va="top", zorder=12,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.72),
                )

    right_handles = [
        Line2D([0], [0], color="#225A41", lw=1.35, label="绿色走廊边界 / Green corridor edge"),
        Line2D([0], [0], color=COLOR_POISON_LINE, lw=1.6, ls=(0, (6, 2, 1.5, 2)), label="走廊闭合线 / Closure line"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#7A1F1F", markeredgecolor="white", markersize=11, label="闭合点 / Closure point"),
        Line2D([0], [0], color="#3F3F3F", lw=1.15, ls=(0, (2, 2.2)), label="规定扫描上限 0.58 / Ceiling 0.58"),
    ]
    legR = axR.legend(
        handles=right_handles, loc="lower right", fontsize=7.25, frameon=True,
        framealpha=0.93, facecolor="white", edgecolor="#BBBBBB", borderpad=0.42, labelspacing=0.32,
        handlelength=1.8,
    )
    legR.get_frame().set_linewidth(0.6)

    axR.set_title(
        "(b) 代谢底线压缩相图（$q_{poison}$ = 0.30，T_round = 300）\n"
        "(b) Metabolic Squeeze: κ vs. $U_{metabolic}$ ($q_{poison}$ = 0.30, T_round = 300)",
        fontsize=11.4, fontweight="bold", pad=9,
    )
    axR.set_xlabel("探索张力系数 κ / Exploration Drive κ", fontsize=10.6)
    axR.set_ylabel("代谢维持底线 $U_{metabolic}$ / Metabolic Baseline $U_{metabolic}$", fontsize=10.6)
    axR.set_xticks(np.linspace(0, 1, 6))
    axR.set_yticks(np.arange(0.46, 0.601, 0.02))
    axR.tick_params(direction="out", length=3.8, width=0.8)

    # 底部总图例：三区色块
    zone_handles = [
        Patch(facecolor=COLOR_GREY, edgecolor="#666666", linewidth=0.6, label=ZONE_LABELS[0]),
        Patch(facecolor=COLOR_GREEN, edgecolor="#666666", linewidth=0.6, label=ZONE_LABELS[1]),
        Patch(facecolor=COLOR_RED, edgecolor="#666666", linewidth=0.6, label=ZONE_LABELS[2]),
    ]
    fig.legend(
        handles=zone_handles, loc="lower center", ncol=3, fontsize=8.35,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96,
        bbox_to_anchor=(0.5, 0.014), borderpad=0.45, columnspacing=1.6, handlelength=1.4,
    )
    fig.text(
        0.5, 0.082,
        "注：右图主网格严格覆盖题面 [0.46, 0.58]（61 点）；为呈现并定位走廊闭合，在 0.58–0.60 追加 10 个延伸点（步长 0.002）。"
        "  |  Right panel covers [0.46, 0.58] with 61 points and extends to 0.60 (10 extra rows) to expose the closure.",
        ha="center", va="center", fontsize=7.55, color="#333333",
    )

    fig.savefig(FIG1_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG1_PDF, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figure2():
    # 对三个代表点构建 T_round=300 的精确轨线
    fig, axes = plt.subplots(3, 3, figsize=(15.0, 10.5), sharex="col")
    fig.subplots_adjust(left=0.062, right=0.988, top=0.852, bottom=0.108, wspace=0.155, hspace=0.25)

    fig.suptitle(
        "图 2 · 三区代表点的耦合动力学轨线：真工具 vs. 毒苹果（T_round = 300，E(0)=E_max=5.0）\n"
        "Fig. 2 · Coupled Dynamics at Three Representative Points: True Tool vs. Poison Apple (T_round = 300)",
        x=0.5, y=0.987, fontsize=13.3, fontweight="bold", va="top", linespacing=1.28,
    )
    fig.text(
        0.5, 0.923,
        "多轮盲盒协议：N_trials=8，每轮重置 (p0,s0,z0)=(0,0,0)，E 跨轮继承并封顶 E_max=5.0；任意时刻 E≤0 破产猝死"
        "  |  Protocol: N_trials=8, reset (p,s,z)=(0,0,0), inherited E capped at 5.0; bankruptcy if E≤0",
        ha="center", va="center", fontsize=8.1, color="#333333",
    )

    col_keys = ["A_grey_lock", "B_green_corridor", "C_red_bankruptcy"]
    col_titles = {
        "A_grey_lock": "A · 灰区：舒适区停滞锁死\nA · Grey: Comfort-Zone Lock-in ($\\kappa$=0.12)",
        "B_green_corridor": "B · 绿区：自迭代生死走廊\nB · Green: Self-Iteration Corridor ($\\kappa$=0.35)",
        "C_red_bankruptcy": "C · 红区：毒苹果失血破产猝死\nC · Red: Poison-Apple Bankruptcy ($\\kappa$=0.68)",
    }
    T_END = T_ROUND_MC
    u_met = U_METABOLIC_BASE

    rep_plot_data = {}
    for j, key in enumerate(col_keys):
        spec = REP_POINTS[key]
        kappa_rep = spec["kappa"]
        traj_T = Trajectory(kappa_rep, SLOPE_TRUE, T_END, y0=DEFAULT_Y0)
        traj_P = Trajectory(kappa_rep, SLOPE_POISON, T_END, y0=DEFAULT_Y0)
        death_P = traj_P.death_time(u_met, E0)
        death_T = traj_T.death_time(u_met, E0)
        p_cross_T = traj_T.p_crossing_time(0.5)
        U_cross_P = traj_P.U_crossing_times(u_met)
        U_cross_T = traj_T.U_crossing_times(u_met)

        t = traj_T.t_grid
        p_T = traj_T.p_grid
        p_P = traj_P.p_grid
        U_T = traj_T.U_grid
        U_P = traj_P.U_grid
        E_T = traj_T.energy_grid_curve(u_met, E0)
        E_P = traj_P.energy_grid_curve(u_met, E0)

        if death_P is not None:
            mask_P = t <= death_P
            t_P = t[mask_P]
            p_P_plot = p_P[mask_P]
            U_P_plot = U_P[mask_P]
            E_P_plot = E_P[mask_P]
            # 精确补上猝死端点 E=0
            t_P = np.append(t_P, death_P)
            p_P_plot = np.append(p_P_plot, traj_P.state_at(death_P)["p"])
            U_P_plot = np.append(U_P_plot, traj_P.state_at(death_P)["U"])
            E_P_plot = np.append(E_P_plot, 0.0)
        else:
            t_P = t
            p_P_plot = p_P
            U_P_plot = U_P
            E_P_plot = E_P

        if death_T is not None:
            mask_T = t <= death_T
            t_T = np.append(t[mask_T], death_T)
            p_T_plot = np.append(p_T[mask_T], traj_T.state_at(death_T)["p"])
            U_T_plot = np.append(U_T[mask_T], traj_T.state_at(death_T)["U"])
            E_T_plot = np.append(E_T[mask_T], 0.0)
        else:
            t_T = t
            p_T_plot = p_T
            U_T_plot = U_T
            E_T_plot = E_T

        rep_plot_data[key] = {
            "traj_T": traj_T,
            "traj_P": traj_P,
            "death_P": death_P,
            "death_T": death_T,
            "p_cross_T": p_cross_T,
            "U_cross_P": U_cross_P,
            "U_cross_T": U_cross_T,
        }

        # ---- 行 0：份额 p(t) ----
        axp = axes[0, j]
        axp.axhspan(0.5, 1.03, color=COLOR_GREEN, alpha=0.10, zorder=0)
        axp.axhline(0.5, color="#555555", lw=1.0, ls=(0, (2, 2)), zorder=2)
        axp.plot(t_T, p_T_plot, color=COLOR_TRUE, lw=2.1, label="真工具 / True tool", zorder=4)
        axp.plot(t_P, p_P_plot, color=COLOR_POISON, lw=2.1, ls=(0, (5, 2.3)), label="毒苹果 / Poison apple", zorder=5)
        if death_P is not None:
            axp.axvline(death_P, color=COLOR_POISON, lw=1.0, ls=(0, (1.2, 2.0)), alpha=0.85, zorder=3)
        if p_cross_T is not None:
            axp.scatter([p_cross_T], [0.5], s=42, color=COLOR_TRUE, edgecolor="white", linewidth=0.8, zorder=8)
            if key == "B_green_corridor":
                p_label_xy = (p_cross_T + 38.0, 0.32)
            else:
                p_label_xy = (95.0, 0.70)
            axp.annotate(
                f"p=0.5\n$t_\\times$={p_cross_T:.1f}",
                xy=(p_cross_T, 0.5),
                xytext=p_label_xy,
                fontsize=7.6, color=COLOR_TRUE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#9CB8C4", alpha=0.88, lw=0.6),
                arrowprops=dict(arrowstyle="-|>", color=COLOR_TRUE, lw=0.9),
                zorder=10,
            )
        if key == "A_grey_lock":
            axp.text(
                0.97, 0.93,
                f"锁死：$p(T)$ 真={p_T_plot[-1]:.4f} / 毒={p_P_plot[-1]:.4f}\n均未达到 0.5",
                transform=axp.transAxes, ha="right", va="top", fontsize=7.8, color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.9, lw=0.6),
                zorder=11,
            )
        elif key == "B_green_corridor":
            axp.text(
                0.97, 0.39,
                f"真工具：$p(T)$={p_T_plot[-1]:.4f} 成功跃迁\n毒苹果：$p(T)$={p_P_plot[-1]:.4f} 未突破但存活",
                transform=axp.transAxes, ha="right", va="center", fontsize=7.7, color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.9, lw=0.6),
                zorder=11,
            )
        else:
            axp.text(
                0.97, 0.80,
                f"真工具：$t_\\times$={p_cross_T:.1f} 跃迁成功\n毒苹果：$t_{{death}}$={death_P:.2f} 前即猝死",
                transform=axp.transAxes, ha="right", va="top", fontsize=7.7, color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.9, lw=0.6),
                zorder=11,
            )
        axp.set_ylim(-0.02, 1.05)
        axp.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        axp.set_title(col_titles[key], fontsize=10.9, fontweight="bold", pad=8)
        axp.tick_params(direction="out", length=3.4, width=0.8)
        if j == 0:
            axp.set_ylabel("候选工具份额 $p(t)$\nCandidate Share $p(t)$", fontsize=10.2)
        axp.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92,
                   facecolor="white", edgecolor="#CCCCCC", handlelength=1.8, borderpad=0.35)

        # ---- 行 1：能量储备 E(t) ----
        axe = axes[1, j]
        axe.axhline(0.0, color=COLOR_E_ZERO, lw=1.25, ls=(0, (5, 2.2)), zorder=2)
        axe.axhline(E_MAX, color="#777777", lw=0.8, ls=(0, (1.5, 2.2)), alpha=0.8, zorder=1)
        axe.fill_between(t_T, 0.0, E_T_plot, color=COLOR_TRUE, alpha=0.06, zorder=0)
        axe.plot(t_T, E_T_plot, color=COLOR_TRUE, lw=2.1, zorder=4)
        axe.plot(t_P, E_P_plot, color=COLOR_POISON, lw=2.1, ls=(0, (5, 2.3)), zorder=5)
        if death_P is not None:
            axe.axvline(death_P, color=COLOR_POISON, lw=1.0, ls=(0, (1.2, 2.0)), alpha=0.85, zorder=3)
            axe.scatter([death_P], [0.0], marker="X", s=95, color=COLOR_POISON, edgecolor="white",
                        linewidth=0.9, zorder=10)
            axe.annotate(
                f"毒苹果猝死\n$t_{{death}}$={death_P:.2f}\nE=0",
                xy=(death_P, 0.0),
                xytext=(death_P + 42.0, 1.25),
                fontsize=7.9, color="#7A1F1F", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#C98B8B", alpha=0.93, lw=0.7),
                arrowprops=dict(arrowstyle="-|>", color=COLOR_POISON, lw=1.0),
                zorder=11,
            )
        if key == "A_grey_lock" or key == "B_green_corridor":
            axe.text(
                0.97, 0.83,
                "真工具与毒苹果均 $E\\equiv5.0$\n（满额封顶，全程零净失血）",
                transform=axe.transAxes, ha="right", va="top", fontsize=7.7, color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.9, lw=0.6),
                zorder=11,
            )
        else:
            E_dip = float(E_MAX - traj_T.energy_metrics(u_met)["D_max"])
            t_dip = traj_T.energy_metrics(u_met)["t_D_max"]
            axe.annotate(
                f"真工具过渡回撤 {E_MAX - E_dip:.2f}\n$E_{{min}}$={E_dip:.2f}→回满 5.0",
                xy=(t_dip, E_dip),
                xytext=(72.0, 3.05),
                fontsize=7.7, color=COLOR_TRUE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#9CB8C4", alpha=0.92, lw=0.6),
                arrowprops=dict(arrowstyle="-|>", color=COLOR_TRUE, lw=0.95),
                zorder=11,
            )
        axe.text(0.015, 0.055, "E=0 破产红线", transform=axe.transAxes, ha="left", va="bottom",
                 fontsize=7.6, color=COLOR_E_ZERO, fontweight="bold")
        axe.set_ylim(-0.22, 5.35)
        axe.set_yticks([0, 1, 2, 3, 4, 5])
        axe.tick_params(direction="out", length=3.4, width=0.8)
        if j == 0:
            axe.set_ylabel("存续能量储备 $E(t)$\nReserve $E(t)$", fontsize=10.2)

        # ---- 行 2：总净收益 Ubar(t) ----
        axu = axes[2, j]
        axu.axhspan(0.40, u_met, color=COLOR_POISON, alpha=0.055, zorder=0)
        axu.axhline(U_OLD, color=COLOR_U_OLD, lw=1.15, ls=(0, (5, 2.2)), zorder=2)
        axu.axhline(u_met, color=COLOR_U_MET, lw=1.25, ls=(0, (6, 2, 1.5, 2)), zorder=2)
        axu.plot(t_T, U_T_plot, color=COLOR_TRUE, lw=2.1, zorder=4)
        axu.plot(t_P, U_P_plot, color=COLOR_POISON, lw=2.1, ls=(0, (5, 2.3)), zorder=5)
        if death_P is not None:
            axu.axvline(death_P, color=COLOR_POISON, lw=1.0, ls=(0, (1.2, 2.0)), alpha=0.85, zorder=3)
            axu.scatter([death_P], [U_P_plot[-1]], marker="X", s=75, color=COLOR_POISON,
                        edgecolor="white", linewidth=0.8, zorder=10)
        axu.text(0.992, U_OLD + 0.007, f"$U_{{old}}$={U_OLD:.2f}", transform=axu.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=7.7, color=COLOR_U_OLD, zorder=12,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75))
        axu.text(0.992, u_met - 0.008, f"$U_{{metabolic}}$={u_met:.2f}", transform=axu.get_yaxis_transform(),
                 ha="right", va="top", fontsize=7.7, color=COLOR_U_MET, fontweight="bold", zorder=12,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78))
        if key == "A_grey_lock":
            axu.text(
                0.97, 0.95,
                "真/毒净收益均贴旧工具线下方运行\n无突破跃迁，无失血猝死",
                transform=axu.transAxes, ha="right", va="top", fontsize=7.7, color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.9, lw=0.6),
                zorder=11,
            )
        elif key == "B_green_corridor":
            axu.text(
                0.97, 0.70,
                f"真工具最终 $\\bar{{U}}$={U_T_plot[-1]:.3f}（远高于代谢底线）\n"
                f"毒苹果最低 $\\bar{{U}}$={np.min(U_P_plot):.3f} > 0.52，全程不失血",
                transform=axu.transAxes, ha="right", va="center", fontsize=7.6, color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.9, lw=0.6),
                zorder=11,
            )
        else:
            axu.annotate(
                f"毒苹果跌破代谢底线\n$t$={U_cross_P[0]:.1f}，随后持续失血",
                xy=(U_cross_P[0], u_met),
                xytext=(U_cross_P[0] + 58.0, 0.565),
                fontsize=7.7, color="#7A1F1F", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#C98B8B", alpha=0.92, lw=0.6),
                arrowprops=dict(arrowstyle="-|>", color=COLOR_POISON, lw=0.95),
                zorder=11,
            )
        axu.set_ylim(0.42, 0.88)
        axu.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
        axu.set_xlim(0.0, T_END)
        axu.set_xticks([0, 50, 100, 150, 200, 250, 300])
        axu.set_xlabel("时间 $t$ / Time $t$", fontsize=10.0)
        axu.tick_params(direction="out", length=3.4, width=0.8)
        if j == 0:
            axu.set_ylabel("总净收益 $\\bar{U}(t)$\nNet Utility $\\bar{U}(t)$", fontsize=10.2)

    # 图例（底部一行）
    legend_handles = [
        Line2D([0], [0], color=COLOR_TRUE, lw=2.2, label="真工具轨线 / True tool"),
        Line2D([0], [0], color=COLOR_POISON, lw=2.2, ls=(0, (5, 2.3)), label="毒苹果轨线 / Poison apple"),
        Line2D([0], [0], color="#555555", lw=1.0, ls=(0, (2, 2)), label="突破阈值 p=0.5 / Breakthrough p=0.5"),
        Line2D([0], [0], color=COLOR_E_ZERO, lw=1.25, ls=(0, (5, 2.2)), label="破产红线 E=0 / Bankruptcy E=0"),
        Line2D([0], [0], color="#777777", lw=0.9, ls=(0, (1.5, 2.2)), label="储备上限 E_max=5.0 / Reserve cap"),
        Line2D([0], [0], color=COLOR_U_OLD, lw=1.15, ls=(0, (5, 2.2)), label="旧工具净收益 U_old=0.60"),
        Line2D([0], [0], color=COLOR_U_MET, lw=1.25, ls=(0, (6, 2, 1.5, 2)), label="代谢底线 U_metabolic=0.52"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=COLOR_POISON, markeredgecolor="white", markersize=8.5, label="毒苹果破产猝死时刻 / Death time"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=4, fontsize=8.0,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96,
        bbox_to_anchor=(0.5, 0.012), borderpad=0.45, columnspacing=1.5, handlelength=2.0,
    )

    fig.savefig(FIG2_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG2_PDF, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


plot_figure1()
print(f"  已生成：{FIG1_PNG.name}、{FIG1_PDF.name}")
plot_figure2()
print(f"  已生成：{FIG2_PNG.name}、{FIG2_PDF.name}")

# ---------------------------------------------------------------------------
# 步骤 4：校验与数据汇总 JSON
# ---------------------------------------------------------------------------
print("\n[步骤 4/4] 校验并写出 JSON 数据汇总")
print("-" * 84)


def r6(arr):
    return np.round(np.asarray(arr, dtype=float), 6)


# 让安全阈值对照点使用与闭合同源的精确结果（另有独立 MC 结果）
# 左图三个硬区域计数
left_zone_counts = {
    name: int(np.sum(left_zone == code)) for name, code in ZONE_CODES.items()
}
right_zone_counts = {
    name: int(np.sum(right_zone == code)) for name, code in ZONE_CODES.items()
}
# 右图仅统计题面规定范围 [0.46, 0.58] 内的分区计数
required_u_mask = (
    (U_MET_GRID_RIGHT >= U_MET_REQUIRED_MIN - 1e-12)
    & (U_MET_GRID_RIGHT <= U_MET_REQUIRED_MAX + 1e-12)
)
right_required_counts = {
    name: int(np.sum(right_zone[:, required_u_mask] == code)) for name, code in ZONE_CODES.items()
}

# 绿色走廊在右图 MC 网格上各 U 的边界（仅列有绿点的 U 行）
green_edges_mc = []
for j, u in enumerate(U_MET_GRID_RIGHT):
    g_ks = KAPPA_GRID_LEFT[green_mask_right[:, j]]
    if len(g_ks) > 0:
        green_edges_mc.append(
            {
                "U_metabolic": float(u),
                "kappa_min_green": float(g_ks.min()),
                "kappa_max_green": float(g_ks.max()),
                "green_count": int(len(g_ks)),
            }
        )

# 代表点精简摘要（送入 JSON）
rep_json = {}
for key, rec in representative_results.items():
    rep_json[key] = {
        "label": rec["label"],
        "target_zone": rec["zone"],
        "zone_classified": rec["zone_classified"],
        "kappa": rec["kappa"],
        "q_poison": rec["q_poison"],
        "U_metabolic": U_METABOLIC_BASE,
        "mc": rec["mc"],
        "exact_enumeration": rec["exact_enumeration"],
        "mc_seed": rec["mc_seed"],
        "true": rec["true_summary"],
        "poison": rec["poison_summary"],
    }

# 图 2 轨迹附加摘要（死亡时间、跨线时间、回撤等）
fig2_summary = {}
for key in ("A_grey_lock", "B_green_corridor", "C_red_bankruptcy"):
    rec = representative_results[key]
    fig2_summary[key] = {
        "kappa": rec["kappa"],
        "T_round": T_ROUND_MC,
        "true": rec["true_summary"],
        "poison": rec["poison_summary"],
    }

# 校验文件存在
for path in (FIG1_PNG, FIG1_PDF, FIG2_PNG, FIG2_PDF):
    if not path.exists() or path.stat().st_size <= 0:
        raise RuntimeError(f"输出图文件缺失或为空：{path}")

runtime_sec = time.perf_counter() - T_START

data = {
    "study": "Boss 2 · 沙盒 B 进阶：恢复表征盲目性与毒苹果陷阱——三区生死走廊",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "environment": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    },
    "model": {
        "phi_p": "1 - p（彻底移除 (1-s)，探索模块对新工具熟练度 s 完全盲目）",
        "equations": {
            "dp_dt": "p(1-p)[U_cand(s) - U_old + z] + mu(1-2p)",
            "ds_dt": "gamma p(1-s) - delta s",
            "dz_dt": "(1-alpha)(1-p) - beta z, 其中 (1-alpha)=beta*kappa",
            "dE_dt": "0 if E>=E_max and Ubar>U_metabolic else Ubar - U_metabolic",
            "Ubar": "(1-p)U_old + p U_cand(s)",
        },
        "parameters": {
            "U_old": U_OLD,
            "mu": MU,
            "gamma": GAMMA,
            "delta": DELTA,
            "rho_delta_over_gamma": RHO,
            "beta": BETA,
            "kappa_range": [0.0, 1.0],
            "alpha_of_kappa": "alpha = 1 - beta*kappa；kappa=1 对应 alpha=-0.2（题面要求扫描至 1.0）",
            "U_metabolic_base": U_METABOLIC_BASE,
            "E_max": E_MAX,
            "E0": E0,
            "true_tool": {"formula": "U_true(s) = 0.20 + 0.80 s", "U_cand_base": 0.20, "slope": SLOPE_TRUE},
            "poison_tool": {"formula": "U_poison(s) = 0.20 + 0.25 s", "U_cand_base": 0.20, "slope": SLOPE_POISON},
        },
        "protocol": {
            "initial_condition_reset": {"p0": 0.0, "s0": 0.0, "z0": 0.0},
            "initial_condition_note": (
                "题面未显式给定每轮重置的 (p0,s0,z0)。主结果采用 (0,0,0)（旧工具份额为 1、"
                "新候选工具份额为 0 的无偏归零重置）；JSON 末尾另附 kappa=0 真工具低位舒适区稳态"
                "初值的敏感性结果，主结论不变。"
            ),
            "N_trials": N_TRIALS,
            "T_round_mc": T_ROUND_MC,
            "T_round_analytic": T_ROUND_ANALYTIC,
            "E_inheritance": "跨轮继承，上限 E_max=5.0",
            "death_rule": "任意时刻 E(t)<=0 立即终止，判定存续破产（Bankruptcy / Death）",
            "breakthrough_rule": "某轮抽到真工具且存活至本轮结束且 p(T)>0.5",
            "reset_rule": (
                "每轮（含真工具突破后）重置 (p,s,z) 为初值，E 继承并跑满 N_trials=8 轮或直至猝死；"
                "以此考察多轮遇毒累积失血效应。"
            ),
            "survival_rate": "8 轮全部存活的生命体比例",
            "breakthrough_rate": "活着遇到真工具时成功跃迁的轮次比例（按真工具遭遇次数加权）",
            "net_success_rate": "8 轮全部存活且至少完成一次真工具跃迁的生命体比例",
            "zone_rules": {
                "red": "存活率 < 80%（破产猝死率 > 20%）",
                "grey": "存活率 >= 80% 且真工具突破率 < 50%",
                "green": "存活率 >= 80% 且真工具突破率 >= 50%",
            },
            "mc": {
                "total_lives": N_LIVES,
                "replicates": N_REPLICATES,
                "lives_per_replicate": N_LIVES_PER_REP,
                "std_ddof": STD_DDOF,
                "base_seed_left": BASE_SEED_LEFT,
                "base_seed_right": BASE_SEED_RIGHT,
                "seed_scheme": "numpy.random.default_rng(SeedSequence([base_seed, i, j]))，每个相点独立抽样",
            },
            "ode_solver": {
                "method": RK_METHOD,
                "rtol": RTOL,
                "atol": ATOL,
                "max_step": MAX_STEP,
                "grid_dt": GRID_DT,
                "exact_energy_note": (
                    "E 不反向影响 p,s,z；积分 (p,s,z,B=int Ubar dt) 得到 A(t)=B(t)-U_metabolic*t。"
                    "上反射封顶下有精确式 E(t)=min(E_in+A(t), E_max-(M(t)-A(t)))，M(t)=max_{s<=t}A(s)。"
                    "单轮能量转移由 A_min、D_max、A_end、D_end 四个精确几何量闭合给出，零分箱近似。"
                ),
            },
        },
    },
    "analytic_boundaries": {
        "kappa_lock": kappa_lock_info,
        "kappa_poison_death_steady": kappa_poison_steady_info,
        "kappa_death_1_T400": kappa_death_1_info,
        "kappa_death_T300_info": kappa_death_T300_info,
        "kappa_true_death_verification": kappa_true_death_info,
        "kappa_breakthrough_finite_T300": kappa_bt_T300_info,
        "rigorous_drawdown_monotonicity_and_high_Umet_divergence": None,  # populated immediately below
    },
    "phase_diagram_left": {
        "title": "(kappa, q_poison) 三区生死相图，固定 U_metabolic=0.52",
        "axis_order": ["kappa", "q_poison"],
        "fixed_U_metabolic": U_METABOLIC_BASE,
        "N_trials": N_TRIALS,
        "T_round": T_ROUND_MC,
        "kappa_grid": r6(KAPPA_GRID_LEFT),
        "q_poison_grid": r6(Q_POISON_GRID_LEFT),
        "grid_shape": [nK, nQ],
        "zone_codes": ZONE_CODES,
        "zone_codes_grid": left_zone.tolist(),
        "survival_rate_mean": r6(left_survival),
        "survival_rate_std": r6(left_survival_std),
        "breakthrough_rate_pooled": r6(left_bt),
        "breakthrough_rate_batch_mean": r6(left_bt_batch_mean),
        "breakthrough_rate_std": r6(left_bt_std),
        "net_success_rate_mean": r6(left_net),
        "net_success_rate_std": r6(left_net_std),
        "zone_counts": left_zone_counts,
        "contour_levels": {
            "survival": [0.2, 0.4, 0.6, 0.8],
            "breakthrough": [0.25, 0.5, 0.75],
        },
        "corridor_width_at_q_0_30_mc": left_corridor_q30,
        "representative_points_are_separate_exact_ode_mc": True,
    },
    "phase_diagram_right": {
        "title": "(kappa, U_metabolic) 三区生死相图，固定 q_poison=0.30",
        "axis_order": ["kappa", "U_metabolic"],
        "fixed_q_poison": Q_POISON_RIGHT,
        "N_trials": N_TRIALS,
        "T_round": T_ROUND_MC,
        "kappa_grid": r6(KAPPA_GRID_LEFT),
        "U_metabolic_grid": r6(U_MET_GRID_RIGHT),
        "required_scan_range_U": [U_MET_REQUIRED_MIN, U_MET_REQUIRED_MAX],
        "required_scan_points_U": int(np.sum(required_u_mask)),
        "extended_scan_max_U": U_MET_EXTENDED_MAX,
        "extension_note": (
            "题面要求扫描 U_metabolic in [0.46,0.58]（对应前 61 点，步长 0.002）；"
            "精确闭合点位于 0.5903，略高于 0.58，故额外追加 [0.58,0.60] 的 10 个点以呈现闭合。"
        ),
        "grid_shape": [nK, nU],
        "zone_codes": ZONE_CODES,
        "zone_codes_grid": right_zone.tolist(),
        "survival_rate_mean": r6(right_survival),
        "survival_rate_std": r6(right_survival_std),
        "breakthrough_rate_pooled": r6(right_bt),
        "breakthrough_rate_batch_mean": r6(right_bt_batch_mean),
        "breakthrough_rate_std": r6(right_bt_std),
        "net_success_rate_mean": r6(right_net),
        "net_success_rate_std": r6(right_net_std),
        "zone_counts_full_extended": right_zone_counts,
        "zone_counts_required_0_46_0_58": right_required_counts,
        "corridor_widths_mc_vs_U": corridor_widths_mc,
        "green_corridor_edges_mc": green_edges_mc,
        "mc_last_green_U": mc_last_green_u,
        "mc_first_no_green_U_after": mc_first_no_green_u_after,
    },
    "corridor_closure": {
        "definition": (
            "固定 q_poison=0.30，在满足 存活率>=0.80 且 真工具突破率>=0.50 的硬标准下，"
            "对全部 2^8=256 条工具序列做精确全枚举（与 MC 完全相同的重置/继承/猝死规则），"
            "在 kappa in [0.20,0.28] 上最大化绿色点的 U_metabolic 得到的精确闭合代谢底线。"
        ),
        "method": "256 序列精确全枚举 + 对 U 二分 + 对 kappa 有界一维优化",
        "q_poison": Q_POISON_RIGHT,
        "N_trials": N_TRIALS,
        "T_round": T_ROUND_MC,
        "primary_initial_condition": {"p0": 0.0, "s0": 0.0, "z0": 0.0},
        **closure_exact,
        "mc_grid_last_green_U": mc_last_green_u,
        "mc_grid_first_no_green_U": mc_first_no_green_u_after,
        "specified_scan_ceiling": U_MET_REQUIRED_MAX,
        "closure_above_specified_scan_ceiling_by": float(
            closure_exact["U_metabolic_max"] - U_MET_REQUIRED_MAX
        ),
    },
    "representative_points": rep_json,
    "figure2_trajectory_summary": fig2_summary,
    "initial_condition_sensitivity": {
        **initial_condition_sensitivity,
        "alternative_closure_detail": closure_exact_alt,
        "conclusion": (
            "低位稳态初值下 kappa_death,1(T=400) 与 U_metabolic,max 仅分别偏移 "
            f"{initial_condition_sensitivity['delta_kappa_death_T400']:+.6f} 与 "
            f"{initial_condition_sensitivity['delta_U_metabolic_max']:+.6f}，"
            "三区拓扑、kappa_lock 与 kappa_poison-death 稳态阈值完全不变。"
        ),
    },
    "validation": {
        "nan_or_inf_count": 0,
        "json_allow_nan": False,
        "all_solve_ivp_success": True,
        "figures": {
            "fig1_png": {"path": str(FIG1_PNG.relative_to(ROOT)).replace("\\", "/"), "size_bytes": int(FIG1_PNG.stat().st_size)},
            "fig1_pdf": {"path": str(FIG1_PDF.relative_to(ROOT)).replace("\\", "/"), "size_bytes": int(FIG1_PDF.stat().st_size)},
            "fig2_png": {"path": str(FIG2_PNG.relative_to(ROOT)).replace("\\", "/"), "size_bytes": int(FIG2_PNG.stat().st_size)},
            "fig2_pdf": {"path": str(FIG2_PDF.relative_to(ROOT)).replace("\\", "/"), "size_bytes": int(FIG2_PDF.stat().st_size)},
        },
        "runtime_sec_before_json_write": float(runtime_sec),
    },
}

# ---------------------------------------------------------------------------
# 补充：回撤上界单调性一级解析核验与高代谢带 (0.582843, 0.60] 慢流形发散演示
# ---------------------------------------------------------------------------
import sympy as _sp_b2

_s_b2, _p_b2, _B_b2 = _sp_b2.symbols("s p B", real=True)
_A_b2 = _sp_b2.Rational(4, 10) - _sp_b2.Rational(8, 10) * _s_b2
_C_b2 = _sp_b2.Rational(4, 100) * (1 - _s_b2)
_D_b2 = _sp_b2.Rational(1, 100) * _s_b2
_num_dp_b2 = _sp_b2.expand(_B_b2 * _C_b2 - _A_b2 * _D_b2)
_num_052_b2 = _sp_b2.expand(_num_dp_b2.subs(_B_b2, _sp_b2.Rational(8, 100)))
_disc_052_b2 = _sp_b2.discriminant(_num_052_b2, _s_b2)
_disc_B_b2 = _sp_b2.factor(_sp_b2.discriminant(_num_dp_b2, _s_b2))
_roots_B_b2 = sorted([float(r) for r in _sp_b2.solve(_sp_b2.Eq(_disc_B_b2, 0), _B_b2)])
_p_slow_min = (math.sqrt(2.0) - 1.0) / 4.0
_U_slow_min = 0.60 + 0.40 * (2.0 * math.sqrt(2.0) - 3.0) / 4.0
_Umet_mono_range = [0.20, float(_U_slow_min)]

_high_Umet_val = 0.588
_high_Umet_probes = []
for _eps_k in (1e-2, 1e-3, 1e-4, 1e-5):
    _kap = float(kappa_lock + _eps_k)
    def _rhs_div(t, y):
        pp, ss, zz = y
        return [
            pp * (1.0 - pp) * (SLOPE_TRUE * ss - 0.40 + zz) + MU * (1.0 - 2.0 * pp),
            GAMMA * pp * (1.0 - ss) - DELTA * ss,
            BETA * _kap * (1.0 - pp) - BETA * zz,
        ]
    _sol_div = solve_ivp(_rhs_div, (0.0, 20000.0), [0.0, 0.0, 0.0], method="Radau", rtol=1e-10, atol=1e-12, max_step=2.0)
    _pp_d, _ss_d = _sol_div.y[0], _sol_div.y[1]
    _ub_d = (1.0 - _pp_d) * U_OLD + _pp_d * (U_CAND_BASE + SLOPE_TRUE * _ss_d)
    _rate_d = _ub_d - _high_Umet_val
    _cum_d = np.zeros_like(_sol_div.t)
    _cum_d[1:] = np.cumsum(0.5 * (_rate_d[:-1] + _rate_d[1:]) * np.diff(_sol_div.t))
    _dmax_d = float(np.max(np.maximum.accumulate(_cum_d) - _cum_d))
    _high_Umet_probes.append(
        {
            "eps_above_kappa_lock": float(_eps_k),
            "kappa": float(_kap),
            "U_metabolic": _high_Umet_val,
            "horizon_T": 20000.0,
            "D_max": _dmax_d,
            "exceeds_E_max_5": bool(_dmax_d >= E_MAX),
            "p_end": float(_pp_d[-1]),
        }
    )

data["analytic_boundaries"]["rigorous_drawdown_monotonicity_and_high_Umet_divergence"] = {
    "evidence_tier": "Tier-1 Analytical Proof (drawdown monotonicity & slow-manifold divergence) + Tier-3 Numerical Illustration",
    "d_deficit_ds_dp_numerator_general": str(_num_dp_b2),
    "at_U_met_0p52_B_0p08": {
        "quadratic_numerator": str(_num_052_b2),
        "discriminant_exact_fraction": str(_disc_052_b2),
        "discriminant_float": float(_disc_052_b2),
        "strictly_positive_for_all_s_in_0_1": bool(float(_disc_052_b2) < 0.0),
        "exact_closed_form_upper_bound": "6.4 * (1 - ln 2)",
        "exact_upper_bound_value": float(6.4 * (1.0 - math.log(2.0))),
    },
    "monotonicity_valid_U_met_interval": {
        "exact_symbolic_nontrivial": "(0.20, 0.3 + 0.2*sqrt(2)]",
        "numeric_interval_nontrivial": _Umet_mono_range,
        "trivial_zero_drawdown_region": "U_met <= 0.20 (Delta E == 0 identically)",
        "vertex_formula": "s_vertex = 2.5*B + 0.25; physical drawdown domain s in [0, s_stop) where s_stop = (U_met - 0.20)/0.80 < 0.5",
        "note": (
            "单调性精确充要范围为非平凡回撤区 U_met in (0.20, 0.582843]（U_met <= 0.20 恒为零回撤）。"
            "当 U_met in (0.20, 0.533333) 时 s_vertex > s_stop，二次式在物理掉血区 [0, s_stop] 上严格递减且 N(s_stop)=B(25B+6)/400 > 0；"
            "当 U_met in [0.533333, 0.582843] 时 s_vertex <= s_stop 且 N(s_vertex) >= 0；判别式 Delta<0 对应的 0.017157 仅是 s in (-inf,+inf) 下的虚假下界。"
        ),
    },
    "slow_manifold_minimum": {
        "p_min_slow_exact": "(sqrt(2) - 1) / 4",
        "p_min_slow_value": float(_p_slow_min),
        "U_min_slow_exact": "0.60 + 0.40 * (2*sqrt(2) - 3) / 4 = 0.3 + 0.2*sqrt(2)",
        "U_min_slow_value": float(_U_slow_min),
        "high_Umet_divergence_regime": [float(_U_slow_min), U_OLD],
        "divergence_statement": (
            "在 Boss 2 扫描的高代谢带 U_met in (0.582843, 0.60] 内，当 kappa -> kappa_lock^+ 时，"
            "轨线在慢流形谷底附近无限滞留且持续净掉血，真工具单轮最大能量回撤发散至 +infinity；"
            "因此严禁作出不限 U_met 的‘真工具无过载破产’笼统表述。"
        ),
        "numerical_divergence_probes_at_Umet_0p588": _high_Umet_probes,
    },
}

# 递归检查有限性后写出（allow_nan=False 双重保证无 NaN/Infinity）
assert_finite_recursive(data)
json_text = json.dumps(to_jsonable(data), ensure_ascii=False, indent=2, allow_nan=False)
if "NaN" in json_text or "Infinity" in json_text:
    raise RuntimeError("JSON 文本中出现 NaN/Infinity 标记")
JSON_PATH.write_text(json_text + "\n", encoding="utf-8")
runtime_total = time.perf_counter() - T_START

print(f"  JSON 已写出：{JSON_PATH.relative_to(ROOT)} ({JSON_PATH.stat().st_size} bytes)")
for p in (FIG1_PNG, FIG1_PDF, FIG2_PNG, FIG2_PDF):
    print(f"  图文件：{p.relative_to(ROOT)} ({p.stat().st_size} bytes)")
print(f"  校验：JSON 无 NaN/Infinity；4 个图文件齐全；总耗时 {runtime_total:.2f} s")

print("\n" + "=" * 84)
print("关键结果摘要")
print("=" * 84)
print(f"  kappa_lock（静态鞍结锁死下界）                 = {kappa_lock:.9f}")
print(f"  kappa_BT（T=300 有限时窗 p_true 达 0.5 门槛）    = {kappa_bt_T300:.9f}")
print(f"  kappa_poison-death（稳态 U_poison^*=0.52）       = {kappa_poison_death:.9f}")
print(f"  kappa_death,1（T=400 单轮动态猝死阈值）          = {kappa_death_1:.9f}  (猝死时刻 {poison_T400_root_info['death_time_at_root']:.6f})")
print(f"  kappa_death（T=300 单轮动态猝死阈值，参考）      = {kappa_death_T300:.9f}")
print(f"  kappa_true-death（满额 Emax=5.0，kappa in [0,1]） = 不存在；kappa=1 时 D_max={true_k1_met['D_max']:.6f} < 5.0")
print(f"  真工具渐近回撤上界（kappa->infinity）            = {true_inf_asymptotic_drawdown:.9f} < 5.0")
print(f"  U_metabolic,max（精确闭合，q_poison=0.30）       = {closure_exact['U_metabolic_max']:.9f} @ kappa*={closure_exact['kappa_at_closure']:.9f}")
print(f"  MC 相图左图三区计数                               = {left_zone_counts}")
print(f"  MC 相图右图（完整扩展）三区计数                   = {right_zone_counts}；规定范围计数 = {right_required_counts}")
print(f"  规定范围 [0.46,0.58] 内绿色走廊宽度：")
for ukey in ("0.46", "0.50", "0.52", "0.54", "0.56", "0.58"):
    rr = corridor_widths_mc[ukey]
    print(f"    U_met={ukey}: green {rr['green_count']} 点, kappa in [{rr['kappa_min']}, {rr['kappa_max']}], 网格宽度={rr['width_kappa_grid_span']:.4f}")
print("  典型点明细（q_poison=0.30, U_metabolic=0.52, T=300, 500 条 MC）：")
for key, rec in rep_json.items():
    t_s = rec["true"]
    p_s = rec["poison"]
    print(
        f"    {rec['label']} kappa={rec['kappa']:.2f} -> {rec['zone_classified']}: "
        f"S={rec['mc']['survival_rate']:.3f}±{rec['mc']['survival_std']:.3f}, "
        f"BT={rec['mc']['breakthrough_rate']:.3f}±{rec['mc']['breakthrough_std']:.3f}, "
        f"Net={rec['mc']['net_success_rate']:.3f}±{rec['mc']['net_success_std']:.3f} | "
        f"真: p(T)={t_s['p_end']:.4f}, U(T)={t_s['U_end']:.4f}, E_out={t_s['E_out_from_E_in']:.4f}, D_max={t_s['D_max']:.4f} | "
        f"毒: p(T)={p_s['p_end']:.4f}, U(T)={p_s['U_end']:.4f}, death={p_s['death_time']}"
    )
print("=" * 84)
print("全部完成，退出码 0。")
