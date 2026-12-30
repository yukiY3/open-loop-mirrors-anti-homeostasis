# -*- coding: utf-8 -*-
"""
沙盒 C：纯盲对称双模块加权投票动力学、稳健自迭代走廊与三代共存接力

严格实现数学规格：
  模块 1/2：纯盲对称双模块（完全不读取熟练度 s，完全对称不区分新旧工具），
            反稳态张力 z 按对称单边垄断度 (1 - 2p)^2 积累，投票方向指向当前少数派。
  模块 3：  统一 M 代单纯形纯盲方程，M=2 时逐项退化回模块 1；两阶段三代共存接力。

输出（仅以下三个结果文件）：
  outputs/sandbox_c_blind_and_corridor.png  (300 dpi)
  outputs/sandbox_c_multigen_relay.png      (300 dpi)
  outputs/sandbox_c_results.json
"""

from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.ticker import FormatStrFormatter
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

# ---------------------------------------------------------------------------
# 路径、绘图全局设置
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
DATA_DIR = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

FIG1 = FIG_DIR / "sandbox_c_blind_and_corridor.png"
FIG1_PDF = FIG_DIR / "sandbox_c_blind_and_corridor.pdf"
FIG2 = FIG_DIR / "sandbox_c_multigen_relay.png"
FIG2_PDF = FIG_DIR / "sandbox_c_multigen_relay.pdf"
JSON_PATH = DATA_DIR / "sandbox_c_results.json"

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11.0,
        "legend.fontsize": 8.7,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.solid_capstyle": "round",
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)

# ---------------------------------------------------------------------------
# 锁定参数（严格按数学规格）
# ---------------------------------------------------------------------------
U_OLD = 0.60
U_FLOOR = 0.54
U_LOSS_LIMIT = U_OLD - U_FLOOR  # 0.06

MU = 0.005
GAMMA = 0.04
DELTA = 0.01
RHO = DELTA / GAMMA  # 0.25
BETA = 1.30

DELTA0_BASE = 0.40
SLOPE_OFFSET = 0.40  # U_true(s) = (U_old - Delta0) + (0.40 + Delta0) * s

U3_BASE = 0.52
U3_SLOPE = 0.88

RTOL = 1e-10
ATOL = 1e-12
RK_METHOD = "RK45"

T_TRAJ = 5000.0
T_BISECT = 40000.0
BISECT_ROUNDS = 18
T_STAGE1 = 350.0
T_STAGE2_END = 1000.0
T_STAGE2_LONG_EXTRA = 10000.0
T_REF_LONG_EXTRA = 40000.0

KAPPA_ALPHA0 = 1.0 / BETA

# 柔和配色（全图统一）
COL_T1 = "#1f4e79"      # 深蓝：真创新 / 旧工具 T1
COL_TRUE = "#1f4e79"
COL_T2 = "#d97706"      # 琥珀：伪创新 / T2
COL_FALSE = "#d97706"
COL_T3 = "#2e7d32"      # 绿：T3
COL_LOCK = "#c0392b"    # 红：止痛锁死
COL_REF = "#7f8c8d"     # 灰：补充冻结参考


# ---------------------------------------------------------------------------
# 数值与 JSON 工具
# ---------------------------------------------------------------------------
def _check_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")
    elif isinstance(obj, np.ndarray):
        _check_finite(obj.tolist(), path)
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"非有限数值出现在 {path}: {obj}")


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"非有限数值: {val}")
        return val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"非有限数值: {obj}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return obj


def assert_close(a, b, tol=1e-7, msg=""):
    diff = abs(float(a) - float(b))
    if diff > tol:
        raise AssertionError(f"{msg}: |{a} - {b}| = {diff} > {tol}")
    return diff


# ---------------------------------------------------------------------------
# 基础数学函数：纯盲对称双模块
# ---------------------------------------------------------------------------
def s_of_p(p):
    return GAMMA * p / (DELTA + GAMMA * p)


def u_true(s, delta0=DELTA0_BASE):
    return (U_OLD - delta0) + (SLOPE_OFFSET + delta0) * s


def u_false(s=None, delta0=DELTA0_BASE):
    return U_OLD - delta0


def g_true(p, delta0=DELTA0_BASE):
    return u_true(s_of_p(p), delta0) - U_OLD


def F_true(p, kappa, delta0=DELTA0_BASE):
    """真创新静态方程（z* = kappa (1-2p)^2 已代入）。"""
    return (
        p * (1.0 - p) * (g_true(p, delta0) + kappa * (1.0 - 2.0 * p) ** 3)
        + MU * (1.0 - 2.0 * p)
    )


def F_false(p, kappa, delta0=DELTA0_BASE):
    """伪创新静态方程（U_false 恒为 U_old - delta0）。"""
    return (
        p * (1.0 - p) * (-delta0 + kappa * (1.0 - 2.0 * p) ** 3)
        + MU * (1.0 - 2.0 * p)
    )


def rhs_true_2mod(t, y, alpha, delta0=DELTA0_BASE):
    p, s, z = y
    u_diff = u_true(s, delta0) - U_OLD
    dp = p * (1.0 - p) * (u_diff + z * (1.0 - 2.0 * p)) + MU * (1.0 - 2.0 * p)
    ds = GAMMA * p * (1.0 - s) - DELTA * s
    dz = (1.0 - alpha) * (1.0 - 2.0 * p) ** 2 - BETA * z
    return [dp, ds, dz]


def rhs_false_2mod(t, y, alpha, delta0=DELTA0_BASE):
    p, s, z = y
    dp = p * (1.0 - p) * (-delta0 + z * (1.0 - 2.0 * p)) + MU * (1.0 - 2.0 * p)
    ds = GAMMA * p * (1.0 - s) - DELTA * s
    dz = (1.0 - alpha) * (1.0 - 2.0 * p) ** 2 - BETA * z
    return [dp, ds, dz]


def rhs_m2_simplex(t, y, alpha, delta0=DELTA0_BASE):
    """统一 M 代单纯形方程在 M=2 时的状态 [p2, s2, z]（p1 = 1 - p2）。"""
    p2, s2, z = y
    p1 = 1.0 - p2
    U1 = U_OLD
    U2 = u_true(s2, delta0)
    f1 = U1 + z * (0.5 - p1)
    f2 = U2 + z * (0.5 - p2)
    fbar = p1 * f1 + p2 * f2
    dp1 = p1 * (f1 - fbar) + MU * (1.0 - 2.0 * p1)
    dp2 = p2 * (f2 - fbar) + MU * (1.0 - 2.0 * p2)
    ds2 = GAMMA * p2 * (1.0 - s2) - DELTA * s2
    phi_h = (2.0 * (p1 * p1 + p2 * p2) - 1.0) / (2.0 - 1.0)
    dz = (1.0 - alpha) * phi_h - BETA * z
    return [dp2, ds2, dz]


def rhs_m3(t, y, alpha):
    """统一 M=3 单纯形方程；状态 [p1, p2, s2, s3, z]，p3 = 1 - p1 - p2，s1 ≡ 1。"""
    p1, p2, s2, s3, z = y
    p3 = 1.0 - p1 - p2
    U1 = U_OLD
    U2 = u_true(s2, DELTA0_BASE)
    U3 = U3_BASE + U3_SLOPE * s3
    f1 = U1 + z * (1.0 / 3.0 - p1)
    f2 = U2 + z * (1.0 / 3.0 - p2)
    f3 = U3 + z * (1.0 / 3.0 - p3)
    fbar = p1 * f1 + p2 * f2 + p3 * f3
    dp1 = p1 * (f1 - fbar) + MU * (1.0 - 3.0 * p1)
    dp2 = p2 * (f2 - fbar) + MU * (1.0 - 3.0 * p2)
    ds2 = GAMMA * p2 * (1.0 - s2) - DELTA * s2
    ds3 = GAMMA * p3 * (1.0 - s3) - DELTA * s3
    phi_h = (3.0 * (p1 * p1 + p2 * p2 + p3 * p3) - 1.0) / (3.0 - 1.0)
    dz = (1.0 - alpha) * phi_h - BETA * z
    return [dp1, dp2, ds2, ds3, dz]


def jacobian_true(p, s, z, alpha, delta0=DELTA0_BASE):
    u_diff = u_true(s, delta0) - U_OLD
    f_p = (
        (1.0 - 2.0 * p) * (u_diff + z * (1.0 - 2.0 * p))
        + p * (1.0 - p) * (-2.0 * z)
        - 2.0 * MU
    )
    f_s = p * (1.0 - p) * (SLOPE_OFFSET + delta0)
    f_z = p * (1.0 - p) * (1.0 - 2.0 * p)
    return np.array(
        [
            [f_p, f_s, f_z],
            [GAMMA * (1.0 - s), -GAMMA * p - DELTA, 0.0],
            [-4.0 * (1.0 - alpha) * (1.0 - 2.0 * p), 0.0, -BETA],
        ],
        dtype=float,
    )


def stability_info(p, s, z, alpha, delta0=DELTA0_BASE):
    eigvals = np.linalg.eigvals(jacobian_true(p, s, z, alpha, delta0))
    order = np.argsort(-eigvals.real)
    eigvals = eigvals[order]
    max_real = float(np.max(eigvals.real))
    if max_real < -1e-8:
        cls = "stable"
    elif max_real > 1e-8:
        cls = "unstable_saddle"
    else:
        cls = "marginal"
    return {
        "eigenvalues_real": [float(v.real) for v in eigvals],
        "eigenvalues_imag": [float(v.imag) for v in eigvals],
        "max_real_eigenvalue": max_real,
        "classification": cls,
        "stable": bool(max_real < 0.0),
    }


def find_roots_scan(func, lo=1e-9, hi=1.0 - 1e-9, n=20001):
    xs = np.linspace(lo, hi, n)
    vals = np.array([func(float(x)) for x in xs])
    roots = []
    for i in range(len(xs) - 1):
        fa, fb = vals[i], vals[i + 1]
        if fa == 0.0:
            roots.append(float(xs[i]))
        elif fa * fb < 0.0:
            roots.append(
                float(
                    brentq(
                        func,
                        float(xs[i]),
                        float(xs[i + 1]),
                        xtol=1e-14,
                        rtol=1e-14,
                    )
                )
            )
    # 去重
    uniq = []
    for r in sorted(roots):
        if not uniq or abs(r - uniq[-1]) > 1e-9:
            uniq.append(r)
    return uniq


def true_eq_record(p, delta0=DELTA0_BASE, kappa=0.0):
    s = s_of_p(p)
    z = kappa * (1.0 - 2.0 * p) ** 2
    u_cand = u_true(s, delta0)
    u_bar = (1.0 - p) * U_OLD + p * u_cand
    return {
        "p": float(p),
        "old_share": float(1.0 - p),
        "s": float(s),
        "z": float(z),
        "U_cand": float(u_cand),
        "U_bar": float(u_bar),
    }


def false_p_star(kappa, delta0=DELTA0_BASE):
    return float(
        brentq(
            lambda p: F_false(p, kappa, delta0),
            1e-12,
            0.5 - 1e-10,
            xtol=1e-14,
            rtol=1e-14,
        )
    )


def false_eq_record(p, kappa, delta0=DELTA0_BASE):
    s = s_of_p(p)
    z = kappa * (1.0 - 2.0 * p) ** 2
    u_cand = u_false(delta0=delta0)
    u_bar = (1.0 - p) * U_OLD + p * u_cand
    return {
        "p": float(p),
        "old_share": float(1.0 - p),
        "s": float(s),
        "z": float(z),
        "U_cand": float(u_cand),
        "U_bar": float(u_bar),
        "trial_tax": float(U_OLD - u_bar),
    }


# ---------------------------------------------------------------------------
# 静态鞍结分岔（下界 kappa_c）与伪创新容忍上界（kappa_upper）
# ---------------------------------------------------------------------------
def kappa_required_true(p, delta0):
    g = g_true(p, delta0)
    m = MU * (1.0 - 2.0 * p) / (p * (1.0 - p))
    return (-g - m) / (1.0 - 2.0 * p) ** 3


def fold_condition(p, delta0):
    """d(kappa)/dp = 0 的等价条件：N'(p) D(p) - N(p) D'(p) = 0。"""
    g = g_true(p, delta0)
    gp = (SLOPE_OFFSET + delta0) * RHO / (p + RHO) ** 2
    denom_r = p * (1.0 - p)
    m = MU * (1.0 - 2.0 * p) / denom_r
    m_prime = (
        MU * (-2.0 * p * (1.0 - p) - (1.0 - 2.0 * p) ** 2) / denom_r**2
    )
    N = -g - m
    N_prime = -gp - m_prime
    D = (1.0 - 2.0 * p) ** 3
    D_prime = -6.0 * (1.0 - 2.0 * p) ** 2
    return N_prime * D - N * D_prime


def static_saddle_node(delta0):
    p_sn = float(
        brentq(
            lambda p: fold_condition(p, delta0),
            1e-4,
            0.49999,
            xtol=1e-14,
            rtol=1e-14,
        )
    )
    kappa_c = float(kappa_required_true(p_sn, delta0))
    # 用 minimize_scalar 独立交叉核对
    res = minimize_scalar(
        lambda p: -kappa_required_true(p, delta0),
        bounds=(1e-4, 0.499),
        method="bounded",
        options={"xatol": 1e-14},
    )
    if abs(res.fun + kappa_c) > 1e-7:
        raise AssertionError(
            f"鞍结分岔交叉核对失败: delta0={delta0}, kc={kappa_c}, min={-res.fun}"
        )
    return p_sn, kappa_c


def kappa_upper(delta0, u_floor=U_FLOOR):
    """伪创新稳态净收益刚好触及 u_floor 时的最大 kappa；等价 p_false* delta0 = 0.06。"""
    p_target = (U_OLD - u_floor) / delta0
    if p_target >= 0.5:
        raise ValueError("p_target >= 0.5，当前范围不适用")
    k = float(
        brentq(
            lambda kk: false_p_star(kk, delta0) - p_target,
            0.0,
            500.0,
            xtol=1e-13,
            rtol=1e-13,
        )
    )
    return k, p_target


def integrate_true_2mod(y0, alpha, t_end, dense=False, delta0=DELTA0_BASE):
    sol = solve_ivp(
        rhs_true_2mod,
        (0.0, t_end),
        y0,
        args=(alpha, delta0),
        method=RK_METHOD,
        rtol=RTOL,
        atol=ATOL,
        dense_output=dense,
    )
    if not sol.success:
        raise RuntimeError(f"真创新 ODE 积分失败: {sol.message}")
    return sol


def integrate_false_2mod(y0, alpha, t_end, dense=False, delta0=DELTA0_BASE):
    sol = solve_ivp(
        rhs_false_2mod,
        (0.0, t_end),
        y0,
        args=(alpha, delta0),
        method=RK_METHOD,
        rtol=RTOL,
        atol=ATOL,
        dense_output=dense,
    )
    if not sol.success:
        raise RuntimeError(f"伪创新 ODE 积分失败: {sol.message}")
    return sol


def integrate_m3(y0, alpha, t_end, dense=False):
    sol = solve_ivp(
        rhs_m3,
        (T_STAGE1, t_end),
        y0,
        args=(alpha,),
        method=RK_METHOD,
        rtol=RTOL,
        atol=ATOL,
        dense_output=dense,
    )
    if not sol.success:
        raise RuntimeError(f"M=3 ODE 积分失败: {sol.message}")
    return sol


def m3_record(y):
    p1, p2, s2, s3, z = [float(v) for v in y]
    p3 = 1.0 - p1 - p2
    U1 = U_OLD
    U2 = float(u_true(s2, DELTA0_BASE))
    U3 = float(U3_BASE + U3_SLOPE * s3)
    U_bar = p1 * U1 + p2 * U2 + p3 * U3
    Phi_H = (3.0 * (p1 * p1 + p2 * p2 + p3 * p3) - 1.0) / 2.0
    return {
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "s1": 1.0,
        "s2": s2,
        "s3": s3,
        "z": z,
        "Phi_H": float(Phi_H),
        "U1": U1,
        "U2": U2,
        "U3": U3,
        "U_bar": float(U_bar),
    }


def m3_ubar_at(sol, t):
    return m3_record(sol.sol(t))["U_bar"]


def m3_p3_at(sol, t):
    y = sol.sol(t)
    return float(1.0 - y[0] - y[1])


def first_crossing(sol, func, t_grid):
    vals = np.array([func(float(t)) for t in t_grid])
    idx = np.where(vals >= 0.0)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(t_grid[0])
    return float(
        brentq(
            lambda tt: func(float(tt)),
            float(t_grid[i - 1]),
            float(t_grid[i]),
            xtol=1e-12,
            rtol=1e-12,
        )
    )


# ===========================================================================
# 计算部分
# ===========================================================================
print("=" * 78)
print("沙盒 C：纯盲对称双模块加权投票动力学、稳健自迭代走廊与三代共存接力")
print("=" * 78)

# ---------------------------------------------------------------------------
# 1. 基准参数、alpha=1 的 3 个不动点、静态/动态临界点
# ---------------------------------------------------------------------------
print("\n[1] 真创新固定点、静态与动态临界点（Delta0=0.40, beta=1.3）")

roots_alpha1 = find_roots_scan(lambda p: F_true(p, 0.0, DELTA0_BASE))
if len(roots_alpha1) != 3:
    raise AssertionError(f"alpha=1 应恰有 3 个不动点，实际: {roots_alpha1}")

fixed_points_alpha1 = []
for i, p_root in enumerate(roots_alpha1):
    rec = true_eq_record(p_root, DELTA0_BASE, 0.0)
    rec["alpha"] = 1.0
    rec["label"] = ["low", "middle", "high"][i]
    rec["stability"] = stability_info(p_root, rec["s"], 0.0, 1.0, DELTA0_BASE)
    residual = rhs_true_2mod(0.0, [p_root, rec["s"], 0.0], 1.0, DELTA0_BASE)
    rec["rhs_residual_max"] = float(np.max(np.abs(residual)))
    fixed_points_alpha1.append(rec)
    print(
        f"  不动点 {i+1} ({rec['label']}): p={rec['p']:.10f}, s={rec['s']:.10f}, "
        f"Ubar={rec['U_bar']:.10f}, 分类={rec['stability']['classification']}"
    )

p_low = fixed_points_alpha1[0]["p"]
s_low = fixed_points_alpha1[0]["s"]
y0_low = [p_low, s_low, 0.0]

p_sn, kappa_c = static_saddle_node(DELTA0_BASE)
alpha_c_stat = 1.0 - BETA * kappa_c
fold_residual = abs(F_true(p_sn, kappa_c, DELTA0_BASE))
print(
    f"  静态鞍结分岔: p_SN={p_sn:.10f}, kappa_c={kappa_c:.10f}, "
    f"alpha_c_stat=1-beta*kappa_c={alpha_c_stat:.10f}"
)
print(f"  静态残差 |F(p_SN, kappa_c)|={fold_residual:.3e}")

# 18 轮高精度二分：动态临界 alpha_c_dyn（T=40000）
lo, hi = 0.60, 0.70
sol_lo_chk = integrate_true_2mod(y0_low, lo, T_BISECT)
sol_hi_chk = integrate_true_2mod(y0_low, hi, T_BISECT)
p_end_lo = float(sol_lo_chk.y[0, -1])
p_end_hi = float(sol_hi_chk.y[0, -1])
if not (p_end_lo > 0.5 and p_end_hi < 0.5):
    raise AssertionError("动态临界二分初始括号无效")

dyn_iterations = []
for rnd in range(1, BISECT_ROUNDS + 1):
    mid = 0.5 * (lo + hi)
    sol_mid = integrate_true_2mod(y0_low, mid, T_BISECT)
    p_end_mid = float(sol_mid.y[0, -1])
    jumped = bool(p_end_mid > 0.5)
    dyn_iterations.append(
        {
            "round": rnd,
            "alpha_mid": float(mid),
            "p_end": float(p_end_mid),
            "outcome": "high_breakout" if jumped else "low_locked",
        }
    )
    if jumped:
        lo = mid
    else:
        hi = mid

alpha_c_dyn = 0.5 * (lo + hi)
print(
    f"  动态二分（{BISECT_ROUNDS} 轮, T={T_BISECT:.0f}）: "
    f"alpha_c_dyn={alpha_c_dyn:.10f}, 静态-动态差={alpha_c_stat - alpha_c_dyn:.3e}"
)
print(
    f"  最终括号: [{lo:.10f}, {hi:.10f}], "
    f"端点检查 p_end(0.60)={p_end_lo:.6f}, p_end(0.70)={p_end_hi:.6f}"
)

# ---------------------------------------------------------------------------
# 2. 基准 alpha=0 同参对照：真创新 / 真创新 alpha=0.72 锁死 / 伪创新
# ---------------------------------------------------------------------------
print("\n[2] 同参对照：Delta0=0.40, alpha=0 (kappa=1/1.3=0.76923077) 与止痛 alpha=0.72")

sol_true_a0 = integrate_true_2mod(y0_low, 0.0, T_TRAJ, dense=True)
ts_grid_true = np.linspace(0.0, T_TRAJ, 20001)
p_true_grid = np.empty_like(ts_grid_true)
s_true_grid = np.empty_like(ts_grid_true)
for i, tt in enumerate(ts_grid_true):
    yy = sol_true_a0.sol(float(tt))
    p_true_grid[i] = yy[0]
    s_true_grid[i] = yy[1]
ubar_true_grid = (1.0 - p_true_grid) * U_OLD + p_true_grid * u_true(s_true_grid, DELTA0_BASE)
imin = int(np.argmin(ubar_true_grid))
t_imin_bracket = (
    max(0.0, float(ts_grid_true[imin]) - 5.0),
    min(T_TRAJ, float(ts_grid_true[imin]) + 5.0),
)
res_min_true = minimize_scalar(
    lambda tt: (1.0 - float(sol_true_a0.sol(float(tt))[0])) * U_OLD
    + float(sol_true_a0.sol(float(tt))[0])
    * float(u_true(float(sol_true_a0.sol(float(tt))[1]), DELTA0_BASE)),
    bounds=t_imin_bracket,
    method="bounded",
    options={"xatol": 1e-12},
)
t_min_true = float(res_min_true.x)
min_ubar_true = float(res_min_true.fun)
state_min_true = [float(v) for v in sol_true_a0.sol(t_min_true)]
if min_ubar_true > ubar_true_grid[imin] + 1e-12:
    min_ubar_true = float(ubar_true_grid[imin])

t_cross_true = float(
    brentq(
        lambda tt: float(sol_true_a0.sol(float(tt))[0]) - 0.5,
        0.0,
        500.0,
        xtol=1e-12,
        rtol=1e-12,
    )
)
final_true_a0 = [float(v) for v in sol_true_a0.y[:, -1]]
rec_final_true = true_eq_record(final_true_a0[0], DELTA0_BASE, KAPPA_ALPHA0)
rec_final_true_traj = {
    "p": final_true_a0[0],
    "old_share": 1.0 - final_true_a0[0],
    "s": final_true_a0[1],
    "z": final_true_a0[2],
    "U_cand": float(u_true(final_true_a0[1], DELTA0_BASE)),
    "U_bar": float((1.0 - final_true_a0[0]) * U_OLD + final_true_a0[0] * u_true(final_true_a0[1], DELTA0_BASE)),
}
res_final_true_eq = abs(rec_final_true_traj["p"] - rec_final_true["p"])
print(
    f"  真创新 alpha=0: 谷底 Ubar={min_ubar_true:.10f} @ t={t_min_true:.6f}, "
    f"p(谷底)={state_min_true[0]:.6f}, s(谷底)={state_min_true[1]:.6f}, z(谷底)={state_min_true[2]:.6f}"
)
print(
    f"    末态(T={T_TRAJ:.0f}): p_H={rec_final_true_traj['p']:.10f}, "
    f"旧工具留底=1-p_H={rec_final_true_traj['old_share']:.10f}, "
    f"s_H={rec_final_true_traj['s']:.10f}, z_H={rec_final_true_traj['z']:.10f}"
)
print(
    f"    U_cand_H={rec_final_true_traj['U_cand']:.10f}, "
    f"Ubar_H={rec_final_true_traj['U_bar']:.10f}, "
    f"与静态根差={res_final_true_eq:.3e}, 跃迁过半数时间={t_cross_true:.6f}"
)

# 止痛 alpha=0.72 锁死
alpha_lock = 0.72
kappa_lock = (1.0 - alpha_lock) / BETA
sol_true_lock = integrate_true_2mod(y0_low, alpha_lock, T_BISECT)
final_lock = [float(v) for v in sol_true_lock.y[:, -1]]
roots_lock = find_roots_scan(lambda p: F_true(p, kappa_lock, DELTA0_BASE))
if len(roots_lock) != 3:
    raise AssertionError(f"alpha=0.72 应保持 3 个不动点，实际: {roots_lock}")
rec_lock_low = true_eq_record(roots_lock[0], DELTA0_BASE, kappa_lock)
rec_lock_mid = true_eq_record(roots_lock[1], DELTA0_BASE, kappa_lock)
rec_lock_high = true_eq_record(roots_lock[2], DELTA0_BASE, kappa_lock)
rec_lock_low["stability"] = stability_info(roots_lock[0], rec_lock_low["s"], rec_lock_low["z"], alpha_lock, DELTA0_BASE)
rec_lock_high["stability"] = stability_info(roots_lock[2], rec_lock_high["s"], rec_lock_high["z"], alpha_lock, DELTA0_BASE)
final_lock_record = {
    "p": final_lock[0],
    "old_share": 1.0 - final_lock[0],
    "s": final_lock[1],
    "z": final_lock[2],
    "U_cand": float(u_true(final_lock[1], DELTA0_BASE)),
    "U_bar": float((1.0 - final_lock[0]) * U_OLD + final_lock[0] * u_true(final_lock[1], DELTA0_BASE)),
}
print(
    f"  真创新 alpha={alpha_lock} (kappa={kappa_lock:.6f} < kappa_c): "
    f"末态 p={final_lock_record['p']:.10f}, s={final_lock_record['s']:.10f}, "
    f"z={final_lock_record['z']:.10f}, Ubar={final_lock_record['U_bar']:.10f}"
)
print(
    f"    解析低/中/高根: p_L={roots_lock[0]:.8f}, p_M={roots_lock[1]:.8f}, "
    f"p_H={roots_lock[2]:.8f}; 低位锁定误差={abs(final_lock_record['p']-roots_lock[0]):.3e}"
)

# 伪创新 alpha=0
sol_false_a0 = integrate_false_2mod(y0_low, 0.0, T_TRAJ, dense=True)
final_false = [float(v) for v in sol_false_a0.y[:, -1]]
p_false_eq = false_p_star(KAPPA_ALPHA0, DELTA0_BASE)
rec_false_eq = false_eq_record(p_false_eq, KAPPA_ALPHA0, DELTA0_BASE)
final_false_record = {
    "p": final_false[0],
    "old_share": 1.0 - final_false[0],
    "s": final_false[1],
    "z": final_false[2],
    "U_cand": float(u_false(delta0=DELTA0_BASE)),
    "U_bar": float((1.0 - final_false[0]) * U_OLD + final_false[0] * u_false(delta0=DELTA0_BASE)),
    "trial_tax": float(U_OLD - ((1.0 - final_false[0]) * U_OLD + final_false[0] * u_false(delta0=DELTA0_BASE))),
}
print(
    f"  伪创新 alpha=0: 自动止损 p_false={final_false_record['p']:.10f}, "
    f"旧工具留底={final_false_record['old_share']:.10f}, "
    f"Ubar_false={final_false_record['U_bar']:.10f} (>0.55: {final_false_record['U_bar'] > 0.55}), "
    f"试错税={final_false_record['trial_tax']:.10f}"
)
print(
    f"    解析稳态: p*={rec_false_eq['p']:.10f}, Ubar*={rec_false_eq['U_bar']:.10f}, "
    f"s={rec_false_eq['s']:.10f}, z={rec_false_eq['z']:.10f}, "
    f"轨迹-解析 p 差={abs(final_false_record['p']-rec_false_eq['p']):.3e}"
)

# ---------------------------------------------------------------------------
# 3. 一维 kappa 扫描（Delta0=0.40, kappa in [0,2]）
# ---------------------------------------------------------------------------
print("\n[3] 一维探索强度扫描（kappa in [0, 2.0], Delta0=0.40）")

kappa_scan = np.linspace(0.0, 2.0, 401)
p_true_scan = np.empty_like(kappa_scan)
p_false_scan = np.empty_like(kappa_scan)
ubar_true_scan = np.empty_like(kappa_scan)
ubar_false_scan = np.empty_like(kappa_scan)
for i, kk in enumerate(kappa_scan):
    if kk < kappa_c:
        p_t = float(
            brentq(
                lambda p: F_true(p, float(kk), DELTA0_BASE),
                1e-12,
                p_sn,
                xtol=1e-14,
                rtol=1e-14,
            )
        )
        branch = "low"
    else:
        p_t = float(
            brentq(
                lambda p: F_true(p, float(kk), DELTA0_BASE),
                0.5,
                1.0 - 1e-12,
                xtol=1e-14,
                rtol=1e-14,
            )
        )
        branch = "high"
    rec_t = true_eq_record(p_t, DELTA0_BASE, float(kk))
    p_true_scan[i] = p_t
    ubar_true_scan[i] = rec_t["U_bar"]
    p_f = false_p_star(float(kk), DELTA0_BASE)
    rec_f = false_eq_record(p_f, float(kk), DELTA0_BASE)
    p_false_scan[i] = p_f
    ubar_false_scan[i] = rec_f["U_bar"]

kappa_up, p_target_up = kappa_upper(DELTA0_BASE, U_FLOOR)
rec_false_at_up = false_eq_record(false_p_star(kappa_up, DELTA0_BASE), kappa_up, DELTA0_BASE)
rec_true_at_up = true_eq_record(
    float(
        brentq(
            lambda p: F_true(p, kappa_up, DELTA0_BASE),
            0.5,
            1.0 - 1e-12,
            xtol=1e-14,
            rtol=1e-14,
        )
    ),
    DELTA0_BASE,
    kappa_up,
)
rec_true_at_k0 = true_eq_record(rec_final_true["p"], DELTA0_BASE, KAPPA_ALPHA0)
rec_false_at_k0 = false_eq_record(p_false_eq, KAPPA_ALPHA0, DELTA0_BASE)
print(
    f"  kappa_c={kappa_c:.10f}, kappa_upper={kappa_up:.10f} "
    f"(目标 p_false={p_target_up:.6f}, 核对 p={rec_false_at_up['p']:.10f}, "
    f"Ubar={rec_false_at_up['U_bar']:.10f})"
)
print(
    f"  基准 kappa=1/beta={KAPPA_ALPHA0:.10f}: 真创新 p*={rec_true_at_k0['p']:.6f}, "
    f"Ubar*={rec_true_at_k0['U_bar']:.6f}; 伪创新 p*={rec_false_at_k0['p']:.6f}, "
    f"Ubar*={rec_false_at_k0['U_bar']:.6f}"
)
print(
    f"  kappa_upper 处: 真创新 p*={rec_true_at_up['p']:.6f}, Ubar*={rec_true_at_up['U_bar']:.6f}; "
    f"伪创新 p*={rec_false_at_up['p']:.6f}, Ubar*={rec_false_at_up['U_bar']:.6f}"
)
print(
    f"  kappa=2.0: 真创新 p*={p_true_scan[-1]:.6f}, Ubar*={ubar_true_scan[-1]:.6f}; "
    f"伪创新 p*={p_false_scan[-1]:.6f}, Ubar*={ubar_false_scan[-1]:.6f}"
)

# ---------------------------------------------------------------------------
# 4. 二维稳健自迭代走廊相图：Delta0 in [0.15, 0.55]
# ---------------------------------------------------------------------------
print("\n[4] 二维相图：稳健自迭代走廊（Delta0 in [0.15, 0.70], 56 网格点，含走廊闭合极限）")

delta_grid = np.linspace(0.15, 0.70, 56)
kc_grid = np.empty_like(delta_grid)
psn_grid = np.empty_like(delta_grid)
kupper_grid = np.empty_like(delta_grid)
ptarget_grid = np.empty_like(delta_grid)
margin_grid = np.empty_like(delta_grid)
for i, dd in enumerate(delta_grid):
    psn_i, kc_i = static_saddle_node(float(dd))
    ku_i, pt_i = kappa_upper(float(dd), U_FLOOR)
    psn_grid[i] = psn_i
    kc_grid[i] = kc_i
    kupper_grid[i] = ku_i
    ptarget_grid[i] = pt_i
    margin_grid[i] = ku_i - max(0.0, kc_i)

imin_margin = int(np.argmin(kupper_grid - kc_grid))
closed_mask = kc_grid >= kupper_grid
closure_exists_in_scan = bool(np.any(closed_mask))
min_margin_raw = {
    "delta0": float(delta_grid[imin_margin]),
    "kappa_c": float(kc_grid[imin_margin]),
    "kappa_upper": float(kupper_grid[imin_margin]),
    "margin_kappa_upper_minus_kappa_c": float(kupper_grid[imin_margin] - kc_grid[imin_margin]),
}

# 精确求解真实走廊闭合极限 Delta0_max（kappa_c == kappa_upper）
closure_extended = {
    "exists": False,
    "search_interval": [0.55, 0.70],
}
def closure_gap(dd):
    _, kc_d = static_saddle_node(float(dd))
    ku_d, _ = kappa_upper(float(dd), U_FLOOR)
    return kc_d - ku_d

gap_055 = closure_gap(0.55)
gap_070 = closure_gap(0.70)
if gap_055 < 0.0 < gap_070:
    dmax = float(
        brentq(closure_gap, 0.55, 0.70, xtol=1e-12, rtol=1e-12)
    )
    psn_max, kc_max = static_saddle_node(dmax)
    ku_max, pt_max = kappa_upper(dmax, U_FLOOR)
    closure_extended = {
        "exists": True,
        "search_interval": [0.55, 0.70],
        "Delta0_max": dmax,
        "kappa_at_closure": float(kc_max),
        "kappa_upper_at_closure": float(ku_max),
        "p_sn_at_closure": float(psn_max),
        "p_false_target_at_closure": float(pt_max),
        "closure_residual_kc_minus_kupper": float(kc_max - ku_max),
        "location_note": "两线在 Delta0_max≈0.6464 精确相交闭合（[0.15,0.55] 内未闭合，已延展横轴至 0.70 完整呈现）",
    }
else:
    closure_extended["endpoint_gap_055"] = float(gap_055)
    closure_extended["endpoint_gap_070"] = float(gap_070)

print(
    f"  扫描区间内闭合? {closure_exists_in_scan}; 最小原始余量(kupper-kc)="
    f"{min_margin_raw['margin_kappa_upper_minus_kappa_c']:.6f} @ Delta0={min_margin_raw['delta0']:.3f}"
)
print(
    f"  基准 Delta0=0.40: kc={np.interp(0.40, delta_grid, kc_grid):.10f}, "
    f"kupper={np.interp(0.40, delta_grid, kupper_grid):.10f}, "
    f"走廊宽度={np.interp(0.40, delta_grid, kupper_grid-kc_grid):.10f}"
)
if closure_extended["exists"]:
    print(
        f"  区间外延核验: 两线在 Delta0_max={closure_extended['Delta0_max']:.10f} 相交, "
        f"kappa={closure_extended['kappa_at_closure']:.10f}, p_SN={closure_extended['p_sn_at_closure']:.10f}"
    )
else:
    print("  区间外延核验: 未发现闭合点")

# ---------------------------------------------------------------------------
# 5. 模块 3：统一单纯形方程验证、阶段 I/II、分支 A/B、临界值
# ---------------------------------------------------------------------------
print("\n[5] 模块 3：统一单纯形三代共存接力（M=3: T1 -> T2 -> T3）")

# M=2 退化一致性验证
equiv_diffs = []
test_states = [
    [0.02, 0.05, 0.0],
    [0.15, 0.20, 0.10],
    [0.45, 0.50, 0.30],
    [0.82, 0.76, 0.30],
]
for alpha_test in [0.0, 0.3, 0.7, 1.0]:
    for y_test in test_states:
        r1 = np.array(rhs_true_2mod(0.0, y_test, alpha_test, DELTA0_BASE))
        r2 = np.array(rhs_m2_simplex(0.0, y_test, alpha_test, DELTA0_BASE))
        equiv_diffs.append(float(np.max(np.abs(r1 - r2))))
m2_equiv_max_diff = max(equiv_diffs)
if m2_equiv_max_diff > 1e-14:
    raise AssertionError(f"M=2 统一单纯形退化不一致: {m2_equiv_max_diff}")
print(f"  M=2 统一方程与模块 1 逐项最大差: {m2_equiv_max_diff:.3e}")

# 阶段 I：M=2, t in [0, 350], alpha=0，T1 成熟 s1=1，从 T1 舒适区低位稳态出发
sol_stage1 = solve_ivp(
    rhs_m2_simplex,
    (0.0, T_STAGE1),
    y0_low,
    args=(0.0, DELTA0_BASE),
    method=RK_METHOD,
    rtol=RTOL,
    atol=ATOL,
    dense_output=True,
)
if not sol_stage1.success:
    raise RuntimeError(f"阶段 I 积分失败: {sol_stage1.message}")

stage1_end = [float(v) for v in sol_stage1.y[:, -1]]
p2_s1_end, s2_s1_end, z_s1_end = stage1_end
p1_s1_end = 1.0 - p2_s1_end
U2_s1_end = float(u_true(s2_s1_end, DELTA0_BASE))
Ubar_s1_end = p1_s1_end * U_OLD + p2_s1_end * U2_s1_end

ts_s1_grid = np.linspace(0.0, T_STAGE1, 3501)
ubar_s1_grid = np.array(
    [
        (1.0 - float(sol_stage1.sol(float(tt))[0])) * U_OLD
        + float(sol_stage1.sol(float(tt))[0])
        * float(u_true(float(sol_stage1.sol(float(tt))[1]), DELTA0_BASE))
        for tt in ts_s1_grid
    ]
)
i_s1 = int(np.argmin(ubar_s1_grid))
res_s1 = minimize_scalar(
    lambda tt: (
        (1.0 - float(sol_stage1.sol(float(tt))[0])) * U_OLD
        + float(sol_stage1.sol(float(tt))[0])
        * float(u_true(float(sol_stage1.sol(float(tt))[1]), DELTA0_BASE))
    ),
    bounds=(max(0.0, float(ts_s1_grid[i_s1]) - 3.0), min(T_STAGE1, float(ts_s1_grid[i_s1]) + 3.0)),
    method="bounded",
    options={"xatol": 1e-12},
)
t_min_s1 = float(res_s1.x)
min_ubar_s1 = float(res_s1.fun)
st_min_s1 = [float(v) for v in sol_stage1.sol(t_min_s1)]
t_cross_s1 = float(
    brentq(
        lambda tt: float(sol_stage1.sol(float(tt))[0]) - 0.5,
        0.0,
        500.0,
        xtol=1e-12,
        rtol=1e-12,
    )
)
print(
    f"  阶段 I 末态(t=350): p1={p1_s1_end:.8f}, p2={p2_s1_end:.8f}, s2={s2_s1_end:.8f}, "
    f"z={z_s1_end:.8f}, U2={U2_s1_end:.8f}, Ubar={Ubar_s1_end:.8f}"
)
print(
    f"    阶段 I 谷底 Ubar={min_ubar_s1:.10f} @ t={t_min_s1:.6f}; "
    f"p2 过半数时间={t_cross_s1:.6f}"
)
print(
    f"    与模块 1 alpha=0 轨线在 t=350 的 p2 差={abs(p2_s1_end - float(sol_true_a0.sol(T_STAGE1)[0])):.3e}"
)

# 阶段 II 初始状态：引入 T3（p3=0.01），p1,p2 按原比例微缩至和为 0.99
p1_pre = p1_s1_end
p2_pre = p2_s1_end
p1_post = 0.99 * p1_pre
p2_post = 0.99 * p2_pre
p3_post = 0.01
y0_m3 = [p1_post, p2_post, s2_s1_end, 0.0, z_s1_end]
stage2_initial_record = m3_record(y0_m3)
Ubar_pre_intro = Ubar_s1_end
Ubar_post_intro = stage2_initial_record["U_bar"]
print(
    f"  阶段 II 引入 T3 @ t=350: p=({p1_post:.8f}, {p2_post:.8f}, {p3_post:.2f}), "
    f"s3=0, z={z_s1_end:.8f}; Ubar 由 {Ubar_pre_intro:.8f} 变为 {Ubar_post_intro:.8f}"
)

# 分支 A：alpha=0，积分到 t=1000（绘图窗口）与 t=350+10000（长时稳态核验）
t_long_A = T_STAGE1 + T_STAGE2_LONG_EXTRA
sol_m3_A = integrate_m3(y0_m3, 0.0, t_long_A, dense=True)
rec_A_t1000 = m3_record(sol_m3_A.sol(T_STAGE2_END))
rec_A_long = m3_record(sol_m3_A.y[:, -1])

ts_s2_grid = np.linspace(T_STAGE1, T_STAGE2_END, 2601)
ubar_A_grid = np.array([m3_ubar_at(sol_m3_A, float(tt)) for tt in ts_s2_grid])
i_A = int(np.argmin(ubar_A_grid))
res_A = minimize_scalar(
    lambda tt: m3_ubar_at(sol_m3_A, float(tt)),
    bounds=(max(T_STAGE1, float(ts_s2_grid[i_A]) - 2.0), min(T_STAGE2_END, float(ts_s2_grid[i_A]) + 2.0)),
    method="bounded",
    options={"xatol": 1e-12},
)
t_min_A = float(res_A.x)
min_ubar_A = float(res_A.fun)
rec_A_min = m3_record(sol_m3_A.sol(t_min_A))
t_cross_A = first_crossing(
    sol_m3_A,
    lambda tt: m3_p3_at(sol_m3_A, tt) - 0.5,
    np.linspace(T_STAGE1, T_STAGE2_END, 1301),
)
if t_cross_A is None:
    raise AssertionError("分支 A 应在 t<=1000 内完成 T3 过半数跃迁")

# 守恒与边界检查（分支 A 抽样）
sample_t = np.linspace(T_STAGE1, T_STAGE2_END, 651)
sample_y = np.array([sol_m3_A.sol(float(tt)) for tt in sample_t])
sample_p3 = 1.0 - sample_y[:, 0] - sample_y[:, 1]
min_positive_share_A = float(min(sample_y[:, 0].min(), sample_y[:, 1].min(), sample_p3.min()))
sum_p_A = sample_y[:, 0] + sample_y[:, 1] + sample_p3
max_sum_p_drift_A = float(np.max(np.abs(sum_p_A - 1.0)))

print(
    f"  分支 A (alpha=0) t=1000: p=({rec_A_t1000['p1']:.6f}, {rec_A_t1000['p2']:.6f}, "
    f"{rec_A_t1000['p3']:.6f}), s2={rec_A_t1000['s2']:.6f}, s3={rec_A_t1000['s3']:.6f}, "
    f"z={rec_A_t1000['z']:.6f}, Ubar={rec_A_t1000['U_bar']:.6f}"
)
print(
    f"    长时稳态(t={t_long_A:.0f}): p=({rec_A_long['p1']:.6f}, {rec_A_long['p2']:.6f}, "
    f"{rec_A_long['p3']:.6f}), U2={rec_A_long['U2']:.6f}, U3={rec_A_long['U3']:.6f}, "
    f"Ubar={rec_A_long['U_bar']:.6f}"
)
print(
    f"    阶段 II 谷底 Ubar={min_ubar_A:.10f} @ t={t_min_A:.6f}; "
    f"T3 过半数时间={t_cross_A:.6f}; 最小正份额={min_positive_share_A:.6e}"
)

# 分支 B：t=350 起 alpha=0.70
alpha_B = 0.70
sol_m3_B = integrate_m3(y0_m3, alpha_B, t_long_A, dense=True)
rec_B_t1000 = m3_record(sol_m3_B.sol(T_STAGE2_END))
rec_B_long = m3_record(sol_m3_B.y[:, -1])
ubar_B_grid = np.array([m3_ubar_at(sol_m3_B, float(tt)) for tt in ts_s2_grid])
i_B = int(np.argmin(ubar_B_grid))
res_B = minimize_scalar(
    lambda tt: m3_ubar_at(sol_m3_B, float(tt)),
    bounds=(max(T_STAGE1, float(ts_s2_grid[i_B]) - 2.0), min(T_STAGE2_END, float(ts_s2_grid[i_B]) + 2.0)),
    method="bounded",
    options={"xatol": 1e-12},
)
t_min_B = float(res_B.x)
min_ubar_B = float(res_B.fun)
t_cross_B = first_crossing(
    sol_m3_B,
    lambda tt: m3_p3_at(sol_m3_B, tt) - 0.5,
    np.linspace(T_STAGE1, T_STAGE2_END, 1301),
)
print(
    f"  分支 B (alpha={alpha_B}) t=1000: p=({rec_B_t1000['p1']:.6f}, {rec_B_t1000['p2']:.6f}, "
    f"{rec_B_t1000['p3']:.6f}), s2={rec_B_t1000['s2']:.6f}, s3={rec_B_t1000['s3']:.6f}, "
    f"z={rec_B_t1000['z']:.6f}, Ubar={rec_B_t1000['U_bar']:.6f}"
)
print(
    f"    长时稳态(t={t_long_A:.0f}): p=({rec_B_long['p1']:.6f}, {rec_B_long['p2']:.6f}, "
    f"{rec_B_long['p3']:.6f}), U3={rec_B_long['U3']:.6f}, Ubar={rec_B_long['U_bar']:.6f}"
)
print(
    f"    阶段 II 最小 Ubar={min_ubar_B:.10f} @ t={t_min_B:.6f}; "
    f"T3 过半数时间={t_cross_B if t_cross_B is None else f'{t_cross_B:.6f}'}; "
    f"冻结于 T2 时代? {bool(rec_B_t1000['p3'] < 0.5 and t_cross_B is None)}"
)

# 补充：严格冻结参考分支 alpha=0.90（位于真实临界值之上）
alpha_ref = 0.90
sol_m3_ref_plot = integrate_m3(y0_m3, alpha_ref, T_STAGE2_END, dense=True)
sol_m3_ref_long = integrate_m3(y0_m3, alpha_ref, T_STAGE1 + T_REF_LONG_EXTRA, dense=False)
rec_ref_t1000 = m3_record(sol_m3_ref_plot.sol(T_STAGE2_END))
rec_ref_long = m3_record(sol_m3_ref_long.y[:, -1])
t_cross_ref = first_crossing(
    sol_m3_ref_plot,
    lambda tt: m3_p3_at(sol_m3_ref_plot, tt) - 0.5,
    np.linspace(T_STAGE1, T_STAGE2_END, 1301),
)
print(
    f"  冻结参考分支 (alpha={alpha_ref}) t=1000: p=({rec_ref_t1000['p1']:.6f}, "
    f"{rec_ref_t1000['p2']:.6f}, {rec_ref_t1000['p3']:.6f}), Ubar={rec_ref_t1000['U_bar']:.6f}"
)
print(
    f"    长时(t={T_STAGE1 + T_REF_LONG_EXTRA:.0f}): p3={rec_ref_long['p3']:.6f}, "
    f"Ubar={rec_ref_long['U_bar']:.6f}, T3 过半数时间={t_cross_ref}"
)

# 阶段 II 的 alpha 临界值：18 轮二分（T=40000），括号 [0.85, 0.88]
def stage2_final_p3(alpha_val):
    sol_tmp = solve_ivp(
        rhs_m3,
        (T_STAGE1, T_STAGE1 + T_BISECT),
        y0_m3,
        args=(float(alpha_val),),
        method=RK_METHOD,
        rtol=RTOL,
        atol=ATOL,
    )
    if not sol_tmp.success:
        raise RuntimeError(f"阶段 II 二分积分失败: {sol_tmp.message}")
    return float(1.0 - sol_tmp.y[0, -1] - sol_tmp.y[1, -1])

lo2, hi2 = 0.85, 0.88
p3_lo2 = stage2_final_p3(lo2)
p3_hi2 = stage2_final_p3(hi2)
if not (p3_lo2 > 0.5 and p3_hi2 < 0.5):
    raise AssertionError(f"阶段 II 二分初始括号无效: p3(0.85)={p3_lo2}, p3(0.88)={p3_hi2}")

alpha2_iterations = []
for rnd in range(1, BISECT_ROUNDS + 1):
    mid2 = 0.5 * (lo2 + hi2)
    p3_mid2 = stage2_final_p3(mid2)
    jumped2 = bool(p3_mid2 > 0.5)
    alpha2_iterations.append(
        {
            "round": rnd,
            "alpha_mid": float(mid2),
            "p3_end": float(p3_mid2),
            "outcome": "T3_takeover" if jumped2 else "T2_locked",
        }
    )
    if jumped2:
        lo2 = mid2
    else:
        hi2 = mid2
alpha_c_2to3 = 0.5 * (lo2 + hi2)
print(
    f"  阶段 II 分岔阈值（{BISECT_ROUNDS} 轮二分, T={T_BISECT:.0f}）: "
    f"alpha_c^(2->3)={alpha_c_2to3:.10f}, 括号=[{lo2:.10f}, {hi2:.10f}]"
)
print(
    f"    端点检查 p3_end(0.85)={p3_lo2:.6f}, p3_end(0.88)={p3_hi2:.6f}; "
    f"分支 B alpha=0.70 低于阈值 -> 实际仍发生跃迁 (t={t_cross_B:.3f})"
)

# 阶段 II 精细 alpha 扫描（21 点，alpha in [0.70, 0.90]，T=40000）
alpha_scan2 = np.linspace(0.70, 0.90, 21)
scan2_p3 = np.empty_like(alpha_scan2)
scan2_s3 = np.empty_like(alpha_scan2)
scan2_ubar = np.empty_like(alpha_scan2)
scan2_takeover = []
for i, aa in enumerate(alpha_scan2):
    sol_tmp = solve_ivp(
        rhs_m3,
        (T_STAGE1, T_STAGE1 + T_BISECT),
        y0_m3,
        args=(float(aa),),
        method=RK_METHOD,
        rtol=RTOL,
        atol=ATOL,
    )
    if not sol_tmp.success:
        raise RuntimeError(f"阶段 II alpha 扫描积分失败: {sol_tmp.message}")
    rec_tmp = m3_record(sol_tmp.y[:, -1])
    scan2_p3[i] = rec_tmp["p3"]
    scan2_s3[i] = rec_tmp["s3"]
    scan2_ubar[i] = rec_tmp["U_bar"]
    scan2_takeover.append(bool(rec_tmp["p3"] > 0.5))
    print(
        f"    scan alpha={aa:.4f}: p3_end={rec_tmp['p3']:.6f}, s3_end={rec_tmp['s3']:.6f}, "
        f"Ubar_end={rec_tmp['U_bar']:.6f}, {'T3跃迁' if rec_tmp['p3']>0.5 else 'T2锁定'}"
    )

# ---------------------------------------------------------------------------
# 6. 动态终态标记（用于分岔图）
# ---------------------------------------------------------------------------
print("\n[6] 分岔图动态终态点计算")
pH_alpha1 = fixed_points_alpha1[2]["p"]
sH_alpha1 = fixed_points_alpha1[2]["s"]
y0_high = [pH_alpha1, sH_alpha1, 0.0]

lower_mark_alphas = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
upper_mark_alphas = [0.00, 0.15, 0.30, 0.45, 0.60, 0.70, 0.80, 0.90, 1.00]
lower_dyn_points = []
for aa in lower_mark_alphas:
    sol_tmp = integrate_true_2mod(y0_low, aa, T_TRAJ)
    rec_tmp = true_eq_record(float(sol_tmp.y[0, -1]), DELTA0_BASE, (1.0 - aa) / BETA)
    lower_dyn_points.append(
        {"alpha": aa, "p": rec_tmp["p"], "U_bar": rec_tmp["U_bar"], "s": rec_tmp["s"]}
    )

upper_dyn_points = []
for aa in upper_mark_alphas:
    sol_tmp = integrate_true_2mod(y0_high, aa, T_TRAJ)
    rec_tmp = true_eq_record(float(sol_tmp.y[0, -1]), DELTA0_BASE, (1.0 - aa) / BETA)
    upper_dyn_points.append(
        {"alpha": aa, "p": rec_tmp["p"], "U_bar": rec_tmp["U_bar"], "s": rec_tmp["s"]}
    )
print(f"  下支动态终态点 {len(lower_dyn_points)} 个；上支动态终态点 {len(upper_dyn_points)} 个")


# ===========================================================================
# 绘图部分
# ===========================================================================
def true_branches_for_bifurcation(delta0):
    """解析稳定下支/鞍点支/稳定上支：返回 (alpha_array, p_array, stability_tag)。"""
    pL = fixed_points_alpha1[0]["p"]
    pM = fixed_points_alpha1[1]["p"]
    pH1 = fixed_points_alpha1[2]["p"]
    psn, _ = static_saddle_node(delta0)
    pH0 = rec_final_true["p"]

    p_low_arr = np.linspace(pL, psn, 280)
    a_low = 1.0 - BETA * np.array([kappa_required_true(float(pp), delta0) for pp in p_low_arr])
    p_mid_arr = np.linspace(psn, pM, 260)
    a_mid = 1.0 - BETA * np.array([kappa_required_true(float(pp), delta0) for pp in p_mid_arr])
    p_high_arr = np.linspace(pH0, pH1, 400)
    a_high = 1.0 - BETA * np.array([kappa_required_true(float(pp), delta0) for pp in p_high_arr])
    return (a_low, p_low_arr), (a_mid, p_mid_arr), (a_high, p_high_arr)


col_low, col_mid, col_high = true_branches_for_bifurcation(DELTA0_BASE)

# 伪创新自动止损线（alpha in [0,1]）
alpha_false_line = np.linspace(0.0, 1.0, 241)
p_false_line = np.array(
    [false_p_star((1.0 - float(aa)) / BETA, DELTA0_BASE) for aa in alpha_false_line]
)

# 图 1 的轨迹数据（0..500 时间窗）
t_show = np.linspace(0.0, 500.0, 2001)
true_a0_p = np.array([float(sol_true_a0.sol(float(tt))[0]) for tt in t_show])
true_a0_s = np.array([float(sol_true_a0.sol(float(tt))[1]) for tt in t_show])
true_a0_u = (1.0 - true_a0_p) * U_OLD + true_a0_p * u_true(true_a0_s, DELTA0_BASE)

sol_lock_show = integrate_true_2mod(y0_low, alpha_lock, 500.0, dense=True)
lock_p = np.array([float(sol_lock_show.sol(float(tt))[0]) for tt in t_show])
lock_s = np.array([float(sol_lock_show.sol(float(tt))[1]) for tt in t_show])
lock_u = (1.0 - lock_p) * U_OLD + lock_p * u_true(lock_s, DELTA0_BASE)

false_a0_p = np.array([float(sol_false_a0.sol(float(tt))[0]) for tt in t_show])
false_a0_u = U_OLD - DELTA0_BASE * false_a0_p

# 图 1：2x2
fig = plt.figure(figsize=(16, 12), facecolor="white")
gs = fig.add_gridspec(
    2, 2, left=0.065, right=0.965, top=0.925, bottom=0.065, hspace=0.30, wspace=0.22
)
fig.suptitle(
    "纯盲对称双模块加权投票动力学：反稳态张力、稳健自迭代走廊与单边垄断度",
    fontsize=15.5,
    fontweight="bold",
    y=0.978,
)

# ------------------------- (1,1) 同参对照 -------------------------
inner = gs[0, 0].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.10)
ax1 = fig.add_subplot(inner[0])
ax1u = fig.add_subplot(inner[1], sharex=ax1)

ax1.set_title(
    "(1) 同参对照：真创新与伪创新（α=0）及止痛对照（α=0.72）",
    loc="left",
    fontsize=11.8,
    fontweight="bold",
    pad=7,
)
ax1.plot(t_show, true_a0_p, color=COL_TRUE, lw=2.5, label="真创新 α=0（跃迁至高位共存）")
ax1.plot(t_show, lock_p, color=COL_LOCK, lw=2.1, ls="--", label="真创新 α=0.72（止痛锁死低位）")
ax1.plot(t_show, false_a0_p, color=COL_FALSE, lw=2.3, ls="-.", label="伪创新 α=0（自动止损）")
ax1.axhline(0.5, color="#7f8c8d", lw=0.9, ls=":", alpha=0.8)
ax1.set_ylabel("份额 $p(t)$")
ax1.set_ylim(-0.01, 0.96)
ax1.set_xlim(0.0, 500.0)
ax1.legend(loc="upper left", framealpha=0.92, fontsize=8.4)
ax1.text(
    0.43,
    0.45,
    f"真创新 α=0 末态：$p_H^*$={rec_final_true['p']:.4f}，旧工具留底 {rec_final_true['old_share']*100:.2f}%\n"
    f"止痛 α=0.72：$p^*$={rec_lock_low['p']:.4f}（锁死）\n"
    f"伪创新 α=0：$p_{{false}}^*$={rec_false_eq['p']:.4f}（自动止损）",
    transform=ax1.transAxes,
    fontsize=8.2,
    va="center",
    ha="left",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.93),
)
plt.setp(ax1.get_xticklabels(), visible=False)

ax1u.axhline(U_OLD, color="#555555", lw=1.1, ls=":", label="旧工具基准 $U_{old}$=0.60")
ax1u.plot(t_show, true_a0_u, color=COL_TRUE, lw=2.5)
ax1u.plot(t_show, lock_u, color=COL_LOCK, lw=2.1, ls="--")
ax1u.plot(t_show, false_a0_u, color=COL_FALSE, lw=2.3, ls="-.")
ax1u.scatter([t_min_true], [min_ubar_true], color=COL_TRUE, s=42, zorder=5, edgecolor="white", linewidth=0.8)
ax1u.annotate(
    f"真创新阵痛谷底 {min_ubar_true:.4f}\n(t={t_min_true:.2f})",
    xy=(t_min_true, min_ubar_true),
    xytext=(62, 0.548),
    fontsize=8.3,
    arrowprops=dict(arrowstyle="->", color=COL_TRUE, lw=1.0),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
)
ax1u.annotate(
    f"伪创新止损失血 {rec_false_eq['U_bar']:.4f}（>0.55）",
    xy=(500, rec_false_eq["U_bar"]),
    xytext=(285, 0.536),
    fontsize=8.1,
    arrowprops=dict(arrowstyle="->", color=COL_FALSE, lw=0.9),
)
ax1u.annotate(
    f"稳态 {rec_final_true['U_bar']:.4f}",
    xy=(500, rec_final_true["U_bar"]),
    xytext=(395, 0.742),
    fontsize=8.2,
    color=COL_TRUE,
)
ax1u.set_xlabel("时间 $t$")
ax1u.set_ylabel("总净收益 $\\bar{U}(t)$")
ax1u.set_ylim(0.532, 0.802)
ax1u.set_xlim(0.0, 500.0)
ax1u.legend(loc="center right", framealpha=0.92, fontsize=8.2)

# ------------------------- (1,2) 止痛分岔图 -------------------------
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title(
    "(2) 纯盲对称模型的福利止痛分岔图（$p^*$ vs α）",
    loc="left",
    fontsize=11.8,
    fontweight="bold",
    pad=7,
)
ax2.plot(col_low[0], col_low[1], color=COL_TRUE, lw=2.4, label="解析稳定下支")
ax2.plot(col_mid[0], col_mid[1], color=COL_TRUE, lw=1.7, ls="--", label="解析鞍点支（不稳定）")
ax2.plot(col_high[0], col_high[1], color=COL_TRUE, lw=2.4, label="解析稳定上支")
ax2.plot(
    alpha_false_line,
    p_false_line,
    color=COL_FALSE,
    lw=2.0,
    ls="-.",
    label="伪创新自动止损线 $p_{false}^*(α)$",
)
ax2.scatter(
    [pt["alpha"] for pt in lower_dyn_points],
    [pt["p"] for pt in lower_dyn_points],
    s=40,
    facecolor="white",
    edgecolor=COL_LOCK,
    linewidth=1.6,
    zorder=6,
    label="动态终态（下支）",
)
ax2.scatter(
    [pt["alpha"] for pt in upper_dyn_points],
    [pt["p"] for pt in upper_dyn_points],
    s=38,
    marker="^",
    facecolor="#f7f9fc",
    edgecolor=COL_TRUE,
    linewidth=1.4,
    zorder=5,
    label="动态终态（上支）",
)
ax2.axvline(alpha_c_stat, color=COL_LOCK, lw=1.5, ls="-", label=f"静态临界 $α_{{c,stat}}$={alpha_c_stat:.6f}")
ax2.axvline(alpha_c_dyn, color="#e67e22", lw=1.7, ls="--", label=f"动态临界 $α_{{c,dyn}}$={alpha_c_dyn:.6f}")
ax2.scatter(
    [alpha_c_stat],
    [p_sn],
    marker="*",
    s=170,
    color=COL_LOCK,
    edgecolor="white",
    linewidth=0.8,
    zorder=8,
)
ax2.annotate(
    f"静态鞍结\n($α_{{c,stat}}$={alpha_c_stat:.6f}, $p_{{SN}}$={p_sn:.5f})",
    xy=(alpha_c_stat, p_sn),
    xytext=(0.325, 0.235),
    fontsize=8.2,
    arrowprops=dict(arrowstyle="->", color=COL_LOCK, lw=1.0),
    bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
)
ax2.scatter([0.0], [rec_final_true["p"]], color=COL_TRUE, s=38, zorder=6)
ax2.scatter([0.0], [rec_false_eq["p"]], color=COL_FALSE, s=38, zorder=6)
ax2.annotate(
    f"$p_H^*$={rec_final_true['p']:.4f}",
    xy=(0.0, rec_final_true["p"]),
    xytext=(0.05, 0.895),
    fontsize=8.2,
    color=COL_TRUE,
    arrowprops=dict(arrowstyle="->", color=COL_TRUE, lw=0.9),
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cccccc", alpha=0.92),
)
ax2.annotate(
    f"$p_{{false}}^*$={rec_false_eq['p']:.4f}",
    xy=(0.0, rec_false_eq["p"]),
    xytext=(0.06, 0.165),
    fontsize=8.2,
    color="#b35a00",
    arrowprops=dict(arrowstyle="->", color=COL_FALSE, lw=0.9),
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#e0c9a6", alpha=0.92),
)
ax2.set_xlim(-0.03, 1.03)
ax2.set_ylim(-0.02, 1.04)
ax2.set_xlabel("止痛/抑制探索参数 $α$（$κ=(1-α)/β$）")
ax2.set_ylabel("稳态份额 $p^*$")
ax2.legend(
    loc="center left",
    bbox_to_anchor=(0.012, 0.53),
    fontsize=7.3,
    framealpha=0.93,
    ncol=1,
)

# 局部放大插图：展示静态/动态临界线的微小间距与折叠点
ins = ax2.inset_axes([0.57, 0.40, 0.39, 0.33])
p_ins_low = np.linspace(p_sn - 0.0030, p_sn, 220)
a_ins_low = 1.0 - BETA * np.array(
    [kappa_required_true(float(pp), DELTA0_BASE) for pp in p_ins_low]
)
p_ins_mid = np.linspace(p_sn, p_sn + 0.0030, 220)
a_ins_mid = 1.0 - BETA * np.array(
    [kappa_required_true(float(pp), DELTA0_BASE) for pp in p_ins_mid]
)
ins.plot(a_ins_low, p_ins_low, color=COL_TRUE, lw=1.8)
ins.plot(a_ins_mid, p_ins_mid, color=COL_TRUE, lw=1.2, ls="--")
ins.axvline(alpha_c_stat, color=COL_LOCK, lw=1.3)
ins.axvline(alpha_c_dyn, color="#e67e22", lw=1.4, ls="--")
ins.scatter([alpha_c_stat], [p_sn], marker="*", s=80, color=COL_LOCK, edgecolor="white", zorder=6)
ins.set_xlim(alpha_c_dyn - 4.5e-5, alpha_c_stat + 4.5e-5)
ins.set_ylim(p_sn - 0.0045, p_sn + 0.0045)
ins.xaxis.set_major_formatter(FormatStrFormatter("%.5f"))
ins.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
ins.tick_params(labelsize=6.8)
ins.set_title("分岔点局部放大", fontsize=8.0, pad=3)
ins.text(
    0.30,
    0.96,
    f"动态\n{alpha_c_dyn:.6f}",
    transform=ins.transAxes,
    fontsize=5.8,
    color="#b35a00",
    ha="center",
    va="top",
)
ins.text(
    0.70,
    0.96,
    f"静态\n{alpha_c_stat:.6f}",
    transform=ins.transAxes,
    fontsize=5.8,
    color=COL_LOCK,
    ha="center",
    va="top",
)
ins.set_facecolor("#fbfbfb")

# ------------------------- (2,1) 一维 kappa 扫描 -------------------------
ax3 = fig.add_subplot(gs[1, 0])
ax3.set_title(
    "(3) 一维探索强度扫描（Δ0=0.40，κ∈[0, 2.0]）：真/伪创新终态与三大区间",
    loc="left",
    fontsize=11.8,
    fontweight="bold",
    pad=7,
)
ax3.axvspan(0.0, kappa_c, color="#f4cccc", alpha=0.72, zorder=0)
ax3.axvspan(kappa_c, kappa_up, color="#d9ead3", alpha=0.76, zorder=0)
ax3.axvspan(kappa_up, 2.0, color="#fce5cd", alpha=0.78, zorder=0)
ax3.axvline(kappa_c, color=COL_LOCK, lw=1.5, ls="--")
ax3.axvline(kappa_up, color=COL_FALSE, lw=1.5, ls="--")
ax3.axvline(KAPPA_ALPHA0, color="#555555", lw=1.1, ls=":", alpha=0.85)

ax3.plot(kappa_scan, ubar_true_scan, color=COL_TRUE, lw=2.5, label="真创新终态净收益 $\\bar{U}_{true}^*(κ)$")
ax3.plot(kappa_scan, ubar_false_scan, color=COL_FALSE, lw=2.4, label="伪创新终态净收益 $\\bar{U}_{false}^*(κ)$")
ax3.axhline(U_OLD, color="#555555", lw=1.1, ls=":", label=f"旧工具基准 $U_{{old}}$={U_OLD:.2f}")
ax3.axhline(U_FLOOR, color=COL_LOCK, lw=1.3, ls="--", label=f"生存容忍底线 $U_{{floor}}$={U_FLOOR:.2f}")

ax3.text(
    kappa_c * 0.5,
    0.861,
    "止痛/停滞\n锁死区",
    ha="center",
    va="top",
    fontsize=8.7,
    color="#7b241c",
    fontweight="bold",
)
ax3.text(
    0.5 * (kappa_c + kappa_up),
    0.861,
    "稳健自迭代走廊",
    ha="center",
    va="top",
    fontsize=9.1,
    color="#1e5631",
    fontweight="bold",
)
ax3.text(
    0.5 * (kappa_up + 2.0),
    0.861,
    "过度探索\n失血区",
    ha="center",
    va="top",
    fontsize=8.7,
    color="#7e4a12",
    fontweight="bold",
)
ax3.text(
    kappa_c + 0.03,
    0.514,
    f"$κ_c$={kappa_c:.4f}",
    ha="left",
    va="bottom",
    fontsize=8.0,
    color=COL_LOCK,
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#e6b0aa", alpha=0.92),
)
ax3.text(
    kappa_up + 0.03,
    0.514,
    f"$κ_{{upper}}$={kappa_up:.4f}",
    ha="left",
    va="bottom",
    fontsize=8.0,
    color="#a85a00",
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#f0c999", alpha=0.92),
)
ax3.scatter([KAPPA_ALPHA0], [rec_true_at_k0["U_bar"]], color=COL_TRUE, s=46, edgecolor="white", zorder=6)
ax3.scatter([KAPPA_ALPHA0], [rec_false_at_k0["U_bar"]], color=COL_FALSE, s=46, edgecolor="white", zorder=6)
ax3.annotate(
    f"基准工作点\nκ={KAPPA_ALPHA0:.4f}\n真创新 {rec_true_at_k0['U_bar']:.4f}\n伪创新 {rec_false_at_k0['U_bar']:.4f}",
    xy=(KAPPA_ALPHA0, rec_true_at_k0["U_bar"]),
    xytext=(0.93, 0.786),
    fontsize=7.9,
    arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
    bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#bbbbbb", alpha=0.93),
)
ax3.set_xlim(0.0, 2.0)
ax3.set_ylim(0.500, 0.875)
ax3.set_xlabel("有效探索强度 $κ=(1-α)/β$")
ax3.set_ylabel("终态净收益 $\\bar{U}^*(κ)$")

ax3b = ax3.twinx()
ax3b.plot(kappa_scan, p_true_scan, color=COL_TRUE, lw=1.2, ls=":", alpha=0.72, label="真创新份额 $p_{true}^*(κ)$（右轴）")
ax3b.plot(kappa_scan, p_false_scan, color=COL_FALSE, lw=1.2, ls=":", alpha=0.80, label="伪创新份额 $p_{false}^*(κ)$（右轴）")
ax3b.set_ylim(0.0, 1.20)
ax3b.set_ylabel("终态份额 $p^*(κ)$")
ax3b.grid(False)
ax3b.tick_params(labelsize=9.0)

handles3, labels3 = ax3.get_legend_handles_labels()
handles3b, labels3b = ax3b.get_legend_handles_labels()
ax3.legend(
    handles3 + handles3b,
    labels3 + labels3b,
    loc="lower center",
    bbox_to_anchor=(0.56, 0.285),
    fontsize=7.2,
    ncol=2,
    framealpha=0.93,
)

# ------------------------- (2,2) 二维走廊相图 -------------------------
ax4 = fig.add_subplot(gs[1, 1])
ax4.set_title(
    "(4) 二维稳健自迭代走廊相图（Δ0∈[0.15, 0.70]，含闭合极限）",
    loc="left",
    fontsize=11.8,
    fontweight="bold",
    pad=7,
)
kc_eff = np.maximum(kc_grid, 0.0)
ku_clip = np.clip(kupper_grid, 0.0, 1.8)
kc_clip = np.clip(kc_eff, 0.0, 1.8)
open_mask = kc_clip <= ku_clip
closed_plot_mask = kc_clip >= ku_clip
ax4.fill_between(delta_grid, 0.0, np.minimum(kc_clip, ku_clip), color="#f4cccc", alpha=0.85, zorder=1)
ax4.fill_between(delta_grid, kc_clip, ku_clip, where=open_mask, interpolate=True, color="#d9ead3", alpha=0.88, zorder=1)
ax4.fill_between(delta_grid, np.maximum(kc_clip, ku_clip), 1.8, color="#fce5cd", alpha=0.90, zorder=1)
ax4.fill_between(delta_grid, ku_clip, kc_clip, where=closed_plot_mask, interpolate=True, color="#e1d5e7", alpha=0.90, zorder=2)
ax4.plot(delta_grid, kc_clip, color=COL_LOCK, lw=2.5, zorder=4, label="下界红线 $κ_c(Δ_0)$（有效非负）")
ax4.plot(delta_grid, kupper_grid, color="#1f4e79", lw=2.5, zorder=4, label="上界蓝线 $κ_{upper}(Δ_0)$")
ax4.axhline(1.8, color="none")
ax4.scatter(
    [DELTA0_BASE],
    [KAPPA_ALPHA0],
    marker="*",
    s=240,
    color="#ffd966",
    edgecolor="#333333",
    linewidth=1.0,
    zorder=8,
    label="基准工作点 (0.40, 0.769)",
)
if closure_extended["exists"]:
    d_cl = closure_extended["Delta0_max"]
    k_cl = closure_extended["kappa_at_closure"]
    ax4.scatter(
        [d_cl],
        [k_cl],
        marker="D",
        s=95,
        color="#6c3483",
        edgecolor="white",
        linewidth=1.1,
        zorder=9,
        label=f"走廊闭合极限 ($Δ_{{0,max}}$={d_cl:.4f})",
    )
    ax4.annotate(
        f"走廊闭合极限\n$Δ_{{0,max}}$={d_cl:.4f}, $κ$={k_cl:.3f}\n（超此鸿沟盲探索失效）",
        xy=(d_cl, k_cl),
        xytext=(0.555, 1.44),
        fontsize=7.7,
        ha="center",
        color="#4a235a",
        arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f2fc", edgecolor="#a569bd", alpha=0.95),
        zorder=10,
    )
ax4.annotate(
    f"基准工作点\nΔ0=0.40, κ={KAPPA_ALPHA0:.3f}\n真创新 {rec_true_at_k0['U_bar']:.4f} / 伪创新 {rec_false_at_k0['U_bar']:.4f}",
    xy=(DELTA0_BASE, KAPPA_ALPHA0),
    xytext=(0.275, 0.76),
    fontsize=7.8,
    ha="center",
    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
    bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#bbbbbb", alpha=0.94),
)
ax4.text(0.565, 0.24, "止痛/停滞\n锁死区", ha="center", va="center", fontsize=9.0, color="#7b241c", fontweight="bold")
ax4.text(0.295, 1.24, "稳健自迭代走廊", ha="center", va="center", fontsize=9.6, color="#1e5631", fontweight="bold")
ax4.text(0.415, 1.56, "过度探索失血区", ha="center", va="center", fontsize=9.0, color="#7e4a12", fontweight="bold")
ax4.set_xlim(0.15, 0.70)
ax4.set_ylim(0.0, 1.8)
ax4.set_xlabel("真创新初期阵痛鸿沟深度 $Δ_0$")
ax4.set_ylabel("有效探索强度 $κ=(1-α)/β$")
ax4.legend(loc="lower left", fontsize=7.5, framealpha=0.94)

fig1_artists = (fig,)
fig.savefig(FIG1, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(FIG1_PDF, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"\n[绘图] 已保存 {FIG1.name}")

# ---------------------------------------------------------------------------
# 图 2：三代工具单纯形共存接力
# ---------------------------------------------------------------------------
fig2, (axL, axR) = plt.subplots(1, 2, figsize=(16, 6.5), facecolor="white")
fig2.subplots_adjust(left=0.06, right=0.975, top=0.86, bottom=0.12, wspace=0.23)
fig2.suptitle(
    "三代工具单纯形纯盲共存接力：两阶段份额演化与总净收益阶梯跃迁",
    fontsize=15.0,
    fontweight="bold",
    y=0.965,
)

# 阶段 I 与阶段 II 采样
t_s1_plot = np.linspace(0.0, T_STAGE1, 701)
p2_s1_plot = np.array([float(sol_stage1.sol(float(tt))[0]) for tt in t_s1_plot])
p1_s1_plot = 1.0 - p2_s1_plot

t_s2_plot = np.linspace(T_STAGE1, T_STAGE2_END, 651)
pA_1 = np.array([sol_m3_A.sol(float(tt))[0] for tt in t_s2_plot])
pA_2 = np.array([sol_m3_A.sol(float(tt))[1] for tt in t_s2_plot])
pA_3 = 1.0 - pA_1 - pA_2
uA_s2 = np.array([m3_ubar_at(sol_m3_A, float(tt)) for tt in t_s2_plot])

pB_1 = np.array([sol_m3_B.sol(float(tt))[0] for tt in t_s2_plot])
pB_2 = np.array([sol_m3_B.sol(float(tt))[1] for tt in t_s2_plot])
pB_3 = 1.0 - pB_1 - pB_2
uB_s2 = np.array([m3_ubar_at(sol_m3_B, float(tt)) for tt in t_s2_plot])

pR_1 = np.array([sol_m3_ref_plot.sol(float(tt))[0] for tt in t_s2_plot])
pR_2 = np.array([sol_m3_ref_plot.sol(float(tt))[1] for tt in t_s2_plot])
pR_3 = 1.0 - pR_1 - pR_2
uR_s2 = np.array([m3_ubar_at(sol_m3_ref_plot, float(tt)) for tt in t_s2_plot])

# 左图：份额接力
axL.set_title("(1) 三代工具单纯形份额接力演化（t∈[0, 1000]）", loc="left", fontsize=12.2, fontweight="bold", pad=8)
axL.plot(t_s1_plot, p1_s1_plot, color=COL_T1, lw=2.2, label="分支 A 全程 α=0：T1")
axL.plot(t_s1_plot, p2_s1_plot, color=COL_T2, lw=2.2, label="分支 A 全程 α=0：T2")
axL.plot(t_s2_plot, pA_3, color=COL_T3, lw=2.6, label="分支 A 全程 α=0：T3")
axL.plot(t_s2_plot, pA_1, color=COL_T1, lw=2.2)
axL.plot(t_s2_plot, pA_2, color=COL_T2, lw=2.2)
axL.plot(t_s2_plot, pB_1, color=COL_T1, lw=1.5, ls="--", alpha=0.82, label="分支 B α=0.70（虚线）：T1/T2/T3")
axL.plot(t_s2_plot, pB_2, color=COL_T2, lw=1.5, ls="--", alpha=0.82)
axL.plot(t_s2_plot, pB_3, color=COL_T3, lw=1.8, ls="--", alpha=0.88)
axL.plot(t_s2_plot, pR_1, color=COL_REF, lw=1.3, ls=":", alpha=0.75)
axL.plot(t_s2_plot, pR_2, color=COL_REF, lw=1.3, ls=":", alpha=0.75)
axL.plot(t_s2_plot, pR_3, color=COL_REF, lw=1.7, ls=":", alpha=0.95, label="冻结参考 α=0.90（点线）：T1/T2/T3")
axL.axvline(T_STAGE1, color="#555555", lw=1.3, ls="--", alpha=0.85)
axL.text(
    T_STAGE1 + 10,
    0.985,
    "t=350 引入 T3\n$p_3$=0.01（止痛分岔）",
    fontsize=7.8,
    va="top",
    ha="left",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
)
if t_cross_A is not None:
    axL.scatter([t_cross_A], [0.5], color=COL_T3, s=38, edgecolor="white", zorder=8)
    axL.annotate(
        f"A 接力 {t_cross_A:.1f}",
        xy=(t_cross_A, 0.5),
        xytext=(195, 0.61),
        fontsize=7.9,
        color=COL_T3,
        arrowprops=dict(arrowstyle="->", color=COL_T3, lw=0.9),
    )
if t_cross_B is not None:
    axL.scatter([t_cross_B], [0.5], color=COL_T2, marker="s", s=34, edgecolor="white", zorder=8)
    axL.annotate(
        f"B 延迟接力 {t_cross_B:.1f}\n（α=0.70 未冻结）",
        xy=(t_cross_B, 0.5),
        xytext=(445, 0.345),
        fontsize=7.9,
        color="#9a4a00",
        arrowprops=dict(arrowstyle="->", color=COL_T2, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#e0c9a6", alpha=0.9),
    )
axL.text(
    0.02,
    0.988,
    f"A: T3 {pA_3[-1]:.3f} | T1 {pA_1[-1]:.3f} | T2 {pA_2[-1]:.3f}\n"
    f"B(α=.70): T3 {pB_3[-1]:.3f} | T1 {pB_1[-1]:.3f} | T2 {pB_2[-1]:.3f}\n"
    f"α=.90: T2 {pR_2[-1]:.3f} | T3 {pR_3[-1]:.3f} | T1 {pR_1[-1]:.3f}",
    transform=axL.transAxes,
    fontsize=6.7,
    va="top",
    ha="left",
    bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#bbbbbb", alpha=0.94),
    zorder=10,
)
axL.set_xlim(0.0, T_STAGE2_END)
axL.set_ylim(-0.015, 1.02)
axL.set_xlabel("时间 $t$")
axL.set_ylabel("单纯形份额 $p_i(t)$")
axL.legend(loc="center right", bbox_to_anchor=(0.992, 0.68), fontsize=7.4, framealpha=0.93)

# 右图：总净收益
t_s1_plot_u = np.linspace(0.0, T_STAGE1, 701)
u_s1_plot = np.array(
    [
        (1.0 - float(sol_stage1.sol(float(tt))[0])) * U_OLD
        + float(sol_stage1.sol(float(tt))[0])
        * float(u_true(float(sol_stage1.sol(float(tt))[1]), DELTA0_BASE))
        for tt in t_s1_plot_u
    ]
)
# 用 t=350 前后两个点显式表示引入 T3 造成的微小稀释跳变
tA_full = np.concatenate([t_s1_plot_u, [T_STAGE1], t_s2_plot])
uA_full = np.concatenate([u_s1_plot, [Ubar_post_intro], uA_s2])
uB_full = np.concatenate([u_s1_plot, [Ubar_post_intro], uB_s2])
uR_full = np.concatenate([u_s1_plot, [Ubar_post_intro], uR_s2])

axR.set_title("(2) 两阶段总净收益 $\\bar{U}(t)$：阶梯跃迁与过渡阵痛对照", loc="left", fontsize=12.2, fontweight="bold", pad=8)
axR.axhline(U_OLD, color="#555555", lw=1.0, ls=":", alpha=0.85, label="旧工具基准 0.60")
axR.plot(tA_full, uA_full, color=COL_TRUE, lw=2.5, label="分支 A 全程 α=0（两次跃迁）")
axR.plot(
    tA_full,
    uB_full,
    color=COL_FALSE,
    lw=2.2,
    ls="--",
    label="分支 B 在 t=350 起 α=0.70（实际：延迟后仍跃迁）",
)
axR.plot(
    tA_full,
    uR_full,
    color=COL_REF,
    lw=1.8,
    ls=":",
    label="冻结参考：t=350 起 α=0.90（锁死在 T2 平台）",
)
axR.scatter([t_min_s1], [min_ubar_s1], color=COL_TRUE, s=44, edgecolor="white", zorder=8)
axR.annotate(
    f"第一轮阵痛谷底\n{min_ubar_s1:.4f} @ t={t_min_s1:.2f}",
    xy=(t_min_s1, min_ubar_s1),
    xytext=(55, 0.575),
    fontsize=8.0,
    arrowprops=dict(arrowstyle="->", color=COL_TRUE, lw=0.9),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
)
axR.scatter([t_min_A], [min_ubar_A], color=COL_T3, s=44, edgecolor="white", zorder=8)
axR.annotate(
    f"第二轮阵痛谷底\n{min_ubar_A:.4f} @ t={t_min_A:.2f}",
    xy=(t_min_A, min_ubar_A),
    xytext=(360, 0.660),
    fontsize=8.0,
    arrowprops=dict(arrowstyle="->", color=COL_T3, lw=0.9),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
)
axR.axvline(T_STAGE1, color="#555555", lw=1.3, ls="--", alpha=0.85)
axR.text(T_STAGE1 - 13, 0.985, "t=350\n引入 T3", fontsize=8.0, ha="right", va="top", color="#444444")
axR.axhline(Ubar_s1_end, color=COL_T2, lw=1.0, ls=":", alpha=0.7)
axR.axhline(rec_A_t1000["U_bar"], color=COL_T3, lw=1.0, ls=":", alpha=0.65)
axR.text(
    0.015,
    0.985,
    f"分支 A：0.60 → 阶段 I 平台 {Ubar_s1_end:.3f}（候选 $U_2$={U2_s1_end:.3f}）→ 阶段 II {rec_A_t1000['U_bar']:.3f}\n"
    f"分支 B：α=0.70 未触发第二轮冻结，t≈{t_cross_B:.1f} 仍跃迁至 {rec_B_t1000['U_bar']:.3f}\n"
    f"冻结参考：α=0.90 稳守 T2 平台 {rec_ref_t1000['U_bar']:.3f}（$p_3$={rec_ref_t1000['p3']:.3f}）",
    transform=axR.transAxes,
    fontsize=7.4,
    va="top",
    ha="left",
    bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
    zorder=11,
)
axR.text(
    0.992,
    0.035,
    f"第二轮止痛分岔阈值：$α_c^{{(2→3)}}$={alpha_c_2to3:.6f}（T={T_BISECT:.0f}，{BISECT_ROUNDS} 轮二分）\n"
    f"α=0.70 < $α_c^{{(2→3)}}$，精确方程下不会永久冻结于 T2 时代",
    transform=axR.transAxes,
    fontsize=8.0,
    va="bottom",
    ha="right",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff8ef", edgecolor=COL_T2, alpha=0.96),
    zorder=11,
)
axR.set_xlim(0.0, T_STAGE2_END)
axR.set_ylim(0.530, 1.275)
axR.set_xlabel("时间 $t$")
axR.set_ylabel("总净收益 $\\bar{U}(t)$")
axR.legend(loc="upper left", bbox_to_anchor=(0.012, 0.855), fontsize=7.4, framealpha=0.93)

fig2.savefig(FIG2, dpi=300, bbox_inches="tight", facecolor="white")
fig2.savefig(FIG2_PDF, bbox_inches="tight", facecolor="white")
plt.close(fig2)
print(f"[绘图] 已保存 {FIG2.name}")


# ===========================================================================
# JSON 汇总
# ===========================================================================
results = {
    "metadata": {
        "script": "experiments/sandbox_c_blind_symmetry_and_corridor.py",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "ode_method": RK_METHOD,
        "rtol": RTOL,
        "atol": ATOL,
        "figures": [FIG1.name, FIG2.name],
        "terminology": "纯盲对称双模块加权投票动力学 / 反稳态张力 / 稳健自迭代走廊 / 单边垄断度",
    },
    "parameters": {
        "U_old": U_OLD,
        "U_floor": U_FLOOR,
        "U_loss_limit": U_LOSS_LIMIT,
        "mu": MU,
        "gamma": GAMMA,
        "delta": DELTA,
        "rho": RHO,
        "beta": BETA,
        "Delta0_base": DELTA0_BASE,
        "kappa_alpha0": KAPPA_ALPHA0,
        "true_utility_formula": "U_true(s) = (U_old - Delta0) + (0.40 + Delta0) * s",
        "false_utility_formula": "U_false(s) = U_old - Delta0",
        "u3_parameters": {"base": U3_BASE, "slope": U3_SLOPE},
    },
    "module1_blind_two_module": {
        "alpha1_fixed_points": fixed_points_alpha1,
        "initial_low_steady": {
            "p": p_low,
            "s": s_low,
            "z": 0.0,
            "U_bar": fixed_points_alpha1[0]["U_bar"],
        },
        "static_saddle_node": {
            "Delta0": DELTA0_BASE,
            "p_SN": p_sn,
            "kappa_c": kappa_c,
            "alpha_c_stat": alpha_c_stat,
            "fold_residual_abs_F": float(fold_residual),
            "theory_kappa_c_reference": 0.2514,
            "theory_alpha_c_stat_reference": 0.6732,
        },
        "dynamic_saddle_node_bisection": {
            "T": T_BISECT,
            "rounds": BISECT_ROUNDS,
            "initial_bracket": [0.60, 0.70],
            "endpoint_p_end": {"0.60": p_end_lo, "0.70": p_end_hi},
            "alpha_c_dyn": alpha_c_dyn,
            "final_bracket": [float(lo), float(hi)],
            "bracket_width": float(hi - lo),
            "static_minus_dynamic": float(alpha_c_stat - alpha_c_dyn),
            "relative_difference_vs_static": float((alpha_c_stat - alpha_c_dyn) / alpha_c_stat),
            "iterations": dyn_iterations,
        },
        "baseline_comparison_alpha0": {
            "kappa0": KAPPA_ALPHA0,
            "initial_condition": [p_low, s_low, 0.0],
            "true_alpha0": {
                "t_end": T_TRAJ,
                "min_Ubar": min_ubar_true,
                "t_min": t_min_true,
                "state_at_min": {
                    "p": state_min_true[0],
                    "s": state_min_true[1],
                    "z": state_min_true[2],
                },
                "Ubar_at_min": min_ubar_true,
                "transition_time_p_half": t_cross_true,
                "final": rec_final_true_traj,
                "analytic_equilibrium": rec_final_true,
                "final_minus_analytic_p": float(res_final_true_eq),
                "final_rhs_residual_max": float(
                    np.max(
                        np.abs(
                            rhs_true_2mod(0.0, final_true_a0, 0.0, DELTA0_BASE)
                        )
                    )
                ),
            },
            "true_alpha0_72_locked": {
                "alpha": alpha_lock,
                "kappa": kappa_lock,
                "T": T_BISECT,
                "final": final_lock_record,
                "analytic_low": rec_lock_low,
                "analytic_middle_saddle": rec_lock_mid,
                "analytic_high": rec_lock_high,
                "final_minus_low_p": float(abs(final_lock_record["p"] - roots_lock[0])),
                "locked_in_low": bool(final_lock_record["p"] < 0.1),
            },
            "false_alpha0": {
                "t_end": T_TRAJ,
                "final": final_false_record,
                "analytic_equilibrium": rec_false_eq,
                "final_minus_analytic_p": float(abs(final_false_record["p"] - rec_false_eq["p"])),
                "U_bar_gt_0_55": bool(final_false_record["U_bar"] > 0.55),
                "trial_tax_le_0_10": bool(final_false_record["trial_tax"] <= 0.10),
                "final_rhs_residual_max": float(
                    np.max(
                        np.abs(
                            rhs_false_2mod(0.0, final_false, 0.0, DELTA0_BASE)
                        )
                    )
                ),
            },
        },
        "kappa_scan_1d": {
            "Delta0": DELTA0_BASE,
            "kappa_range": [0.0, 2.0],
            "n_points": int(len(kappa_scan)),
            "kappa_c": kappa_c,
            "kappa_upper": kappa_up,
            "p_false_target_at_upper": p_target_up,
            "U_floor": U_FLOOR,
            "baseline_kappa": {
                "kappa": KAPPA_ALPHA0,
                "alpha_equivalent": 0.0,
                "true": rec_true_at_k0,
                "false": rec_false_at_k0,
            },
            "at_kappa_c_high_branch": {
                "p": float(
                    brentq(
                        lambda p: F_true(p, kappa_c, DELTA0_BASE),
                        0.5,
                        1.0 - 1e-12,
                        xtol=1e-14,
                        rtol=1e-14,
                    )
                ),
                "note": "鞍结分岔处高位支起点；下方为低位支终点 p_SN",
                "p_SN_low_branch": p_sn,
            },
            "at_kappa_upper": {
                "true": rec_true_at_up,
                "false": rec_false_at_up,
                "alpha_equivalent": float(1.0 - BETA * kappa_up),
                "p_false_equals_target_residual": float(abs(rec_false_at_up["p"] - p_target_up)),
            },
            "at_kappa_2": {
                "true": true_eq_record(float(p_true_scan[-1]), DELTA0_BASE, 2.0),
                "false": false_eq_record(float(p_false_scan[-1]), 2.0, DELTA0_BASE),
            },
            "zones": {
                "locked_stagnation": {"kappa_interval": [0.0, kappa_c]},
                "robust_corridor": {"kappa_interval": [kappa_c, kappa_up]},
                "overexploration_loss": {"kappa_interval": [kappa_up, 2.0]},
                "U_floor_criterion": "伪创新稳态净收益低于 U_floor=0.54 ⇔ p_false*·Delta0 > 0.06",
            },
            "arrays": {
                "kappa": kappa_scan,
                "p_true": p_true_scan,
                "p_false": p_false_scan,
                "U_bar_true": ubar_true_scan,
                "U_bar_false": ubar_false_scan,
            },
        },
        "corridor_phase_diagram": {
            "delta0_range": [0.15, 0.70],
            "n_delta": int(len(delta_grid)),
            "kappa_y_range": [0.0, 1.8],
            "delta0_grid": delta_grid,
            "p_sn_grid": psn_grid,
            "kappa_c_raw_grid": kc_grid,
            "kappa_c_effective_nonnegative_grid": kc_eff,
            "kappa_upper_grid": kupper_grid,
            "p_false_target_grid": ptarget_grid,
            "corridor_margin_kupper_minus_max_kc_grid": margin_grid,
            "closure_within_scan": {
                "exists": closure_exists_in_scan,
                "min_raw_margin": min_margin_raw,
                "note": "在 [0.15, 0.55] 内两线不相交；延展至 [0.15, 0.70] 后完整呈现真实闭合点 Delta0_max≈0.6464",
            },
            "closure_extended": closure_extended,
        },
    },
    "module3_multigeneration_relay": {
        "simplex_m2_equivalence_check": {
            "max_abs_diff_rhs": m2_equiv_max_diff,
            "exact_reduction_verified": bool(m2_equiv_max_diff < 1e-14),
            "formula": "Phi_H(M=2) = (2(p1^2+p2^2)-1)/(2-1) = (1-2p2)^2",
        },
        "stage1": {
            "T": T_STAGE1,
            "M": 2,
            "alpha": 0.0,
            "initial_condition": {"p2": p_low, "s2": s_low, "z": 0.0, "p1": 1.0 - p_low},
            "terminal_t350": {
                "p1": p1_s1_end,
                "p2": p2_s1_end,
                "s2": s2_s1_end,
                "z": z_s1_end,
                "U1": U_OLD,
                "U2": U2_s1_end,
                "U_bar": Ubar_s1_end,
            },
            "min_Ubar": min_ubar_s1,
            "t_min": t_min_s1,
            "state_at_min": {
                "p2": st_min_s1[0],
                "s2": st_min_s1[1],
                "z": st_min_s1[2],
                "p1": 1.0 - st_min_s1[0],
            },
            "transition_time_p2_half": t_cross_s1,
            "p2_t350_minus_module1_p2_t350": float(
                abs(p2_s1_end - float(sol_true_a0.sol(T_STAGE1)[0]))
            ),
        },
        "stage2_setup": {
            "t_intro": T_STAGE1,
            "p3_seed": 0.01,
            "post_intro_state": stage2_initial_record,
            "Ubar_pre_intro": Ubar_pre_intro,
            "Ubar_post_intro": Ubar_post_intro,
            "intro_dilution_drop": float(Ubar_pre_intro - Ubar_post_intro),
        },
        "branch_A_alpha0": {
            "alpha": 0.0,
            "final_t1000": rec_A_t1000,
            "long_horizon_t": t_long_A,
            "long_horizon_final": rec_A_long,
            "min_Ubar_stage2_t350_1000": min_ubar_A,
            "t_min_stage2": t_min_A,
            "state_at_min_stage2": rec_A_min,
            "t3_majority_time": t_cross_A,
            "min_positive_share_t350_1000": min_positive_share_A,
            "max_sum_p_drift": max_sum_p_drift_A,
            "three_generation_positive_coexistence": bool(
                rec_A_t1000["p1"] > 0.0 and rec_A_t1000["p2"] > 0.0 and rec_A_t1000["p3"] > 0.0
            ),
            "U_bar_gt_1": bool(rec_A_t1000["U_bar"] > 1.0),
        },
        "branch_B_alpha0_70": {
            "alpha": alpha_B,
            "T_window": [T_STAGE1, T_STAGE2_END],
            "final_t1000": rec_B_t1000,
            "long_horizon_t": t_long_A,
            "long_horizon_final": rec_B_long,
            "min_Ubar_stage2_t350_1000": min_ubar_B,
            "t_min_stage2": t_min_B,
            "t3_majority_time": t_cross_B,
            "frozen_in_T2_era": bool(rec_B_t1000["p3"] < 0.5 and t_cross_B is None),
            "anomaly": (
                "按规格精确方程与 alpha=0.70 运行，系统并未被永久冻结在 T2 时代："
                f"T3 在 t≈{t_cross_B:.3f} 仍越过 0.5 份额，t=1000 时 p3={rec_B_t1000['p3']:.6f}、"
                f"Ubar={rec_B_t1000['U_bar']:.6f}，长时收敛到 T3 主导稳态。"
                f"真实第二轮动态分岔阈值 alpha_c^(2->3)={alpha_c_2to3:.6f}，高于 0.70。"
            ),
        },
        "reference_frozen_alpha0_90": {
            "alpha": alpha_ref,
            "purpose": "补充对照：使用高于 alpha_c^(2->3) 的 alpha=0.90 展示真正冻结于 T2 平台的现象",
            "final_t1000": rec_ref_t1000,
            "long_horizon_t": T_STAGE1 + T_REF_LONG_EXTRA,
            "long_horizon_final": rec_ref_long,
            "t3_majority_time": t_cross_ref,
            "frozen_in_T2_era": bool(rec_ref_t1000["p3"] < 0.5 and t_cross_ref is None),
        },
        "alpha_c_2to3_bisection": {
            "T": T_BISECT,
            "rounds": BISECT_ROUNDS,
            "initial_bracket": [0.85, 0.88],
            "endpoint_p3_end": {"0.85": p3_lo2, "0.88": p3_hi2},
            "alpha_c_2to3": alpha_c_2to3,
            "final_bracket": [float(lo2), float(hi2)],
            "bracket_width": float(hi2 - lo2),
            "iterations": alpha2_iterations,
            "branch_B_alpha_0_70_below_threshold": bool(0.70 < alpha_c_2to3),
        },
        "alpha_scan_stage2": {
            "alpha_range": [0.70, 0.90],
            "n_points": int(len(alpha_scan2)),
            "horizon_T": T_BISECT,
            "alphas": alpha_scan2,
            "p3_end": scan2_p3,
            "s3_end": scan2_s3,
            "U_bar_end": scan2_ubar,
            "T3_takeover": scan2_takeover,
        },
    },
    "findings_and_anomalies": {
        "baseline_true_vs_false": (
            f"Delta0=0.40, alpha=0 时：真创新跨过阵痛谷底 {min_ubar_true:.6f} 后跃迁至 "
            f"p_H={rec_final_true['p']:.6f}（旧工具自然保留 {rec_final_true['old_share']*100:.2f}% 生态位），"
            f"U_bar_H={rec_final_true['U_bar']:.6f}，z_H={rec_final_true['z']:.6f}；"
            f"同参伪创新自动止损于 p_false={rec_false_eq['p']:.6f}，"
            f"U_bar_false={rec_false_eq['U_bar']:.6f}（>0.55，未交出主导权）。"
        ),
        "static_vs_dynamic_threshold": (
            f"alpha_c_stat={alpha_c_stat:.10f}，alpha_c_dyn(T=40000, 18轮二分)={alpha_c_dyn:.10f}，"
            f"静态-动态差={alpha_c_stat-alpha_c_dyn:.3e}；动态有限时间阈值略低于静态阈值，符合瓶颈慢化规律。"
        ),
        "corridor_closure": (
            "在要求的 Delta0∈[0.15,0.55] 扫描区间内，下界与上界两线不相交（最小余量 "
            f"{min_margin_raw['margin_kappa_upper_minus_kappa_c']:.6f}，位于 Delta0={min_margin_raw['delta0']:.3f}）；"
            + (
                f"区间外延核验得到基准参数截面下的数值闭合边界（三级数值观测）Delta0_max={closure_extended['Delta0_max']:.6f}，"
                f"对应 kappa≈{closure_extended['kappa_at_closure']:.6f}，位于原显示区间之外。"
                if closure_extended["exists"]
                else "区间外延未发现闭合点。"
            )
        ),
        "m_generation_scaling_pathology_O_1_over_M": {
            "evidence_tier": "Tier-1 Analytical Limitation",
            "mechanism": (
                "在 M 代推广方程 f_i = U_i(s_i) + z*(1/M - p_i) 中，当新工具从低份额 p_new -> 0 起步且其余 M-1 个"
                "旧/淘汰工具占据主份额时，归一化赫芬达尔指数 Phi_H(p) <= 1 导致稳态张力 z <= kappa；"
                "然而新工具获得的直接探索推力上界为 z*(1/M - p_new) <= kappa / M = O(1/M) -> 0（当 M -> infinity）。"
                "因此，向系统不断追加无关的已淘汰历史工具会以 O(1/M) 速率稀释新工具推力，该推广不具备对冗余历史工具的尺度不变性。"
            ),
            "scaling_table": [
                {
                    "M": int(M_val),
                    "max_new_tool_push_at_base_kappa": float(KAPPA_ALPHA0 / M_val),
                    "min_kappa_needed_to_offset_Delta0_0p40_ignoring_old_push": float(DELTA0_BASE * M_val),
                }
                for M_val in (2, 3, 5, 10, 20, 50)
            ],
        },
        "stage2_p1_gt_p2_mechanism": (
            "三代共存接力稳态中 p1 (5.93%) > p2 (1.19%) 的物理成因在于 T1 具有无遗忘的恒定底盘收益 U1 ≡ 0.60，"
            "而 T2 在失去主导权后因自然遗忘率 delta=0.01 导致熟练度 s2 衰减至低位，使其收益跌落至 U2(s2) < 0.60，故长期兜底生态位由无遗忘的 T1 占据主导。"
        ),
        "stage2_branch_B_contradiction": (
            f"重要异常：按严格数学方程与 alpha=0.70，分支 B 在 t=350 开启止痛后并未冻结在 T2 时代，"
            f"而是延迟到 t≈{t_cross_B:.3f} 仍完成 T2→T3 跃迁，t=1000 末态 p3={rec_B_t1000['p3']:.6f}、"
            f"U_bar={rec_B_t1000['U_bar']:.6f}。精确二分得到第二轮跃迁阈值 "
            f"alpha_c^(2->3)={alpha_c_2to3:.6f}（T=40000, 18轮），0.70 显著低于该阈值。"
            "已保留 alpha=0.70 的真实结果，并额外补充 alpha=0.90 的严格冻结参考分支，未篡改方程或参数。"
        ),
        "stage1_step_clarification": (
            f"阶段 I 末态候选工具自身收益 U2={U2_s1_end:.6f}≈0.81，但因 T1 仍保留 "
            f"{p1_s1_end*100:.2f}% 份额，按定义加权后的总净收益 Ubar={Ubar_s1_end:.6f}≈0.773；"
            f"阶段 II 分支 A 总净收益平台为 {rec_A_t1000['U_bar']:.6f}>1.0。"
        ),
    },
}

_check_finite(results)
with open(JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(to_jsonable(results), f, ensure_ascii=False, indent=2, allow_nan=False)
print(f"[数据] 已保存 {JSON_PATH.name}")

# 运行后自检：零 NaN / 输出文件存在
for path in (FIG1, FIG2, JSON_PATH):
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"输出文件缺失或为空: {path}")
print("\n全部计算、绘图与 JSON 汇总完成。")
print("核心汇总：")
print(
    f"  - 基准真创新: p_H={rec_final_true['p']:.6f}, 旧工具留底={rec_final_true['old_share']:.6f}, "
    f"U_bar_H={rec_final_true['U_bar']:.6f}, z_H={rec_final_true['z']:.6f}, 谷底={min_ubar_true:.6f}"
)
print(
    f"  - 基准伪创新: p_false={rec_false_eq['p']:.6f}, U_bar_false={rec_false_eq['U_bar']:.6f}, "
    f"trial_tax={rec_false_eq['trial_tax']:.6f}"
)
print(
    f"  - 临界值: kappa_c={kappa_c:.6f}, alpha_c_stat={alpha_c_stat:.6f}, "
    f"alpha_c_dyn={alpha_c_dyn:.6f}, kappa_upper={kappa_up:.6f}"
)
if closure_extended["exists"]:
    print(
        f"  - 走廊闭合: 扫描区间 [0.15,0.55] 内未闭合；外延闭合极限 "
        f"Delta0_max={closure_extended['Delta0_max']:.6f} (kappa≈{closure_extended['kappa_at_closure']:.6f})"
    )
else:
    print("  - 走廊闭合: 未发现闭合点")
print(
    f"  - 三代接力分支 A t=1000: p=({rec_A_t1000['p1']:.4f}, {rec_A_t1000['p2']:.4f}, "
    f"{rec_A_t1000['p3']:.4f}), U_bar={rec_A_t1000['U_bar']:.6f}, 第二轮谷底={min_ubar_A:.6f}"
)
print(
    f"  - 三代接力分支 B(α=0.70) t=1000: p=({rec_B_t1000['p1']:.4f}, {rec_B_t1000['p2']:.4f}, "
    f"{rec_B_t1000['p3']:.4f}), U_bar={rec_B_t1000['U_bar']:.6f}, T3过半数时间={t_cross_B:.3f}（异常：未冻结）"
)
print(f"  - 第二轮分岔阈值: alpha_c^(2->3)={alpha_c_2to3:.6f}")
