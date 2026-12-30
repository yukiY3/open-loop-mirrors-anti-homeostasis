#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
沙盒 A：信息论前缀反转标度律（Prefix Reversal Scaling）—— 1.1 跨架构普适性版本

严格按给定数学规格实现：
  - 符号集 Sigma={0,1,X}（0=0, 1=1, X=2），无 BOS/额外特殊符号。
  - 双几何停机源 S/F，每条轨迹独立以 50% 概率抽源（期望出生比 1:1，消除交替周期），
    无固定截断，轨迹直接拼接，末端 X 为自然分隔符。
  - 流式均匀随机偏移切窗 W=10。
  - 架构 A（循环态）：纯 NumPy GRU（H=24，V=3，可学习 h0，线性输出头）；
    位置 0 由 h0 预测 x0，位置 t>=1 用 GRU(h_{t-1}, onehot(x_{t-1})) 预测 x_t。
  - 架构 B（自注意力）：纯 NumPy 1 层因果自注意力 Transformer（D=24，2 头，RMSNorm，
    tanh MLP D->2D->D，可学习窗口起点向量 e_start，绝对位置编码 P[0..W-1]，线性输出头）；
    位置 0 输入 e_start+P[0] 预测 x0，位置 t>=1 输入 E[x_{t-1}]+P[t] 预测 x_t。
    e_start 是“均匀随机流式切窗起点”的固定特征向量，绝非轨迹开头 <BOS>。
  - 两种架构在同一组 12 个独立随机流式语料上并列训练、评估与对比；
    向量化 mini-batch 精确反传 + Adam + 梯度裁剪。
  - 裸前缀评估 p(.|1^k)（k=0..6）以及 L=1000 的 X+1^k 先验对照。
  - 启动全网格前对两种架构的全部标量参数执行 float64 中心差分梯度检验。
  - 输出 300 dpi PNG 与 JSON 结果汇总（仅此单脚本，无额外文档）。

运行：
    python experiments/sandbox_a_prefix_reversal.py
"""
from __future__ import annotations

import os

# 必须在导入 NumPy 之前设置，避免多进程与 OpenBLAS 线程过度订阅。
for _thread_env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_env] = "1"

import json
import math
import platform
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 路径与全局常量
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs"
PNG_PATH = OUTPUT_DIR / "sandbox_a_scaling_and_delta.png"
JSON_PATH = OUTPUT_DIR / "sandbox_a_results.json"

VOCAB_SIZE = 3
TOKEN_ZERO, TOKEN_ONE, TOKEN_X = 0, 1, 2
SYMBOLS = ("0", "1", "X")
L_GRID = [10, 50, 200, 1000]
EPS_GRID = [0.01, 0.05, 0.15]
K_EVAL = list(range(0, 7))  # k = 0,1,2,3,4,5,6
K_MAX = K_EVAL[-1]
WINDOW = 10

# 失败源 F：P_F(0)=0.08, P_F(1)=0.72, P_F(X)=0.20；h_F=0.20；r=P_F(1)/(1-h_F)=0.90
H_F = 0.20
P_F_PROBS = np.array([0.08, 0.72, 0.20], dtype=np.float64)
R_F_CONSISTENCY = 0.90

H_DIM = 24
PARAM_KEYS = (
    "Ez", "Er", "En",
    "Uz", "Ur", "Un",
    "bz", "br", "bn",
    "h0", "Wout", "bout",
)

# 轻量级 1 层因果自注意力 Transformer 常量
TF_D_MODEL = 24
TF_N_HEADS = 2
TF_D_HEAD = TF_D_MODEL // TF_N_HEADS
TF_D_FF = 2 * TF_D_MODEL
TF_N_LAYERS = 1
TF_RMS_EPS = 1.0e-5
TF_PARAM_KEYS = (
    "e_start", "E", "P", "gamma1", "gamma2",
    "Wq", "Wk", "Wv", "Wo", "bq", "bv", "bo",
    "W1", "b1", "W2", "b2",
    "Wout", "bout",
)

# 语料规模：目标约 1e6 token；但为保证 L=1000 时也有数千条完整 S 与 F 轨迹，
# 每源轨迹数下限设为 12000（L=1000 时实际约 1.2e7 token；原因见 JSON anomaly_notes）。
TARGET_TOKENS = 1_000_000
MIN_PAIRS_PER_SOURCE = 12000
CHUNK_PAIRS = 2048

BASE_SEED = 20261230
GRAD_CHECK_SEED = 7
GRAD_CHECK_STEP = 1e-4
GRAD_CHECK_TOL = 1e-5

# 最终训练配置（脚本主流程使用；GRU 与 Transformer 使用相同语料、相同窗口偏移种子）
TRAIN_COMMON_CONFIG: Dict[str, Any] = {
    "batch_size": 1024,
    "window": WINDOW,
    "optimizer": "Adam",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-8,
    "grad_clip": 5.0,
}

GRU_TRAIN_CONFIG: Dict[str, Any] = {
    **TRAIN_COMMON_CONFIG,
    "architecture": "gru",
    "steps": 20000,
    "lr_max": 5.0e-3,
    "lr_min": 1.0e-5,
    "warmup_steps": 100,
    "eval_every": 1000,
    "hidden_dim": H_DIM,
    "dtype": "float32",
}

TRANSFORMER_TRAIN_CONFIG: Dict[str, Any] = {
    **TRAIN_COMMON_CONFIG,
    "architecture": "causal_transformer_1layer",
    "steps": 20000,
    "lr_max": 5.0e-3,
    "lr_min": 1.0e-5,
    "warmup_steps": 200,
    "eval_every": 1000,
    "d_model": TF_D_MODEL,
    "n_heads": TF_N_HEADS,
    "d_head": TF_D_HEAD,
    "d_ff": TF_D_FF,
    "n_layers": TF_N_LAYERS,
    "norm": "RMSNorm",
    "norm_eps": TF_RMS_EPS,
    "activation": "tanh",
    "dtype": "float32",
}

FINAL_TRAIN_CONFIG: Dict[str, Any] = {
    "corpus": {
        "target_tokens": TARGET_TOKENS,
        "min_pairs_per_source": MIN_PAIRS_PER_SOURCE,
        "chunk_pairs": CHUNK_PAIRS,
        "base_seed": BASE_SEED,
        "source_sampling": "i.i.d. Bernoulli(0.5) per trajectory via rng.random(n_cycles) < 0.5",
    },
    "gru": GRU_TRAIN_CONFIG,
    "transformer": TRANSFORMER_TRAIN_CONFIG,
}


# ---------------------------------------------------------------------------
# 一、精确解析公式
# ---------------------------------------------------------------------------
def source_probs(L: float, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """返回 P_S=(P_S(0),P_S(1),P_S(X)) 与 P_F=(0.08,0.72,0.20)。"""
    L = float(L)
    eps = float(eps)
    q = 1.0 - 1.0 / L
    p_s = np.array([q * (1.0 - eps), q * eps, 1.0 / L], dtype=np.float64)
    p_f = P_F_PROBS.copy()
    return p_s, p_f


def growth_factor_a(L: float, eps: float) -> float:
    """单个 1 的似然比增长因子 a = 0.72 / ((1 - 1/L) * eps)。"""
    return 0.72 / ((1.0 - 1.0 / float(L)) * float(eps))


def odds_exact(
    k: Any,
    L: float,
    eps: float,
    prior_odds: float | None = None,
    x_reset: bool = False,
) -> Any:
    """
    后验赔率 R(k,L) = prior_odds * a^k。
    默认 prior_odds=5/L（流式均匀偏移先验）；x_reset=True 时 prior_odds=1（喂过 X 后的出生比 1:1）。
    """
    if prior_odds is None:
        prior_odds = 1.0 if x_reset else 5.0 / float(L)
    a = growth_factor_a(L, eps)
    k_arr = np.asarray(k, dtype=np.float64)
    R = float(prior_odds) * np.power(a, k_arr)
    if np.ndim(k) == 0:
        return float(R)
    return R


def p0_given_1k_exact(
    k: Any,
    L: float,
    eps: float,
    prior_odds: float | None = None,
    x_reset: bool = False,
) -> Any:
    """p_exact(0 | 1^k) = (P_S(0) + R(k,L) P_F(0)) / (1 + R(k,L))。"""
    p_s, p_f = source_probs(L, eps)
    R = odds_exact(k, L, eps, prior_odds=prior_odds, x_reset=x_reset)
    p0 = (p_s[0] + R * p_f[0]) / (1.0 + R)
    if np.ndim(k) == 0:
        return float(p0)
    return np.asarray(p0, dtype=np.float64)


def delta_from_p0(p0: Any) -> Any:
    """连续对数似然比 Delta = ln((1-p)/p)，p = p(0|prefix)。"""
    p0_arr = np.asarray(p0, dtype=np.float64)
    if np.any((p0_arr <= 0.0) | (p0_arr >= 1.0)) or not np.all(np.isfinite(p0_arr)):
        raise ValueError(f"p0 超出 (0,1) 或非有限: {p0_arr}")
    delta = np.log((1.0 - p0_arr) / p0_arr)
    if np.ndim(p0) == 0:
        return float(delta)
    return np.asarray(delta, dtype=np.float64)


def delta_exact(
    k: Any,
    L: float,
    eps: float,
    prior_odds: float | None = None,
    x_reset: bool = False,
) -> Any:
    return delta_from_p0(
        p0_given_1k_exact(k, L, eps, prior_odds=prior_odds, x_reset=x_reset)
    )


def kstar_exact_int(L: float, eps: float) -> int:
    """k*_exact(L) = min{k in Z_{>=0}: Delta_exact(k,L) >= 0}，默认流式先验 5/L。"""
    for k in range(0, 64):
        if float(delta_exact(k, L, eps)) >= 0.0:
            return int(k)
    raise RuntimeError(f"未在 k=0..63 内找到翻转阈值: L={L}, eps={eps}")


def kstar_cont_exact_analytic(L: float, eps: float, prior_odds: float | None = None) -> float:
    """
    解析连续翻转阈值（Delta_exact(k,L)=0 的实数解）：
      k*_cont = ln((L/5) * (P_S(0)-0.5) / 0.42) / ln(0.72 / ((1-1/L) eps))   （默认流式先验 5/L）
    若自定义 prior_odds（如 X 重置为 1），则把 (L/5) 替换为 1/prior_odds。
    """
    L = float(L)
    eps = float(eps)
    p_s, p_f = source_probs(L, eps)
    if prior_odds is None:
        prior_odds = 5.0 / L
    lhs = (p_s[0] - 0.5) / (0.5 - p_f[0])  # (P_S(0)-0.5)/0.42
    if lhs <= 0.0:
        raise ValueError("P_S(0) <= 0.5，连续解析翻转阈值公式定义域不成立")
    return float(math.log(lhs / float(prior_odds)) / math.log(growth_factor_a(L, eps)))


def kstar_cont_exact_vec(L_arr: np.ndarray, eps: float) -> np.ndarray:
    L_arr = np.asarray(L_arr, dtype=np.float64)
    ps0 = (1.0 - 1.0 / L_arr) * (1.0 - float(eps))
    a = 0.72 / ((1.0 - 1.0 / L_arr) * float(eps))
    return np.log((L_arr / 5.0) * (ps0 - 0.5) / 0.42) / np.log(a)


def thresholds_from_delta(
    delta_values: Sequence[float], k_values: Sequence[int] = K_EVAL
) -> Tuple[int | None, float | None, List[int] | None]:
    """
    从 k=0..6 的 Delta 曲线计算：
      - 整数阈值：min{k: Delta(k)>=0}
      - 连续阈值：Delta 由负转正相邻整数间的线性插值零点
    返回 (kstar_int, kstar_cont, bracket)。
    """
    d = np.asarray(delta_values, dtype=np.float64)
    k_arr = np.asarray(k_values, dtype=np.int64)
    if d.shape != k_arr.shape:
        raise ValueError("delta_values 与 k_values 长度不一致")
    kstar_int: int | None = None
    for k, val in zip(k_arr, d):
        if val >= 0.0:
            kstar_int = int(k)
            break
    if d[0] >= 0.0:
        return kstar_int, 0.0, [int(k_arr[0]), int(k_arr[0])]
    for i in range(len(k_arr) - 1):
        d0, d1 = float(d[i]), float(d[i + 1])
        k0, k1 = int(k_arr[i]), int(k_arr[i + 1])
        if d0 < 0.0 <= d1:
            if d1 == 0.0:
                kc = float(k1)
            else:
                kc = float(k0) + (0.0 - d0) * (k1 - k0) / (d1 - d0)
            return kstar_int, kc, [k0, k1]
    return kstar_int, None, None


# ---------------------------------------------------------------------------
# 二、流式双几何源语料生成与经验统计
# ---------------------------------------------------------------------------
def generate_interleaved_stream(
    seed: int,
    L: float,
    eps: float,
    n_pairs: int,
    chunk_pairs: int = CHUNK_PAIRS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    向量化批量几何抽样，生成每条轨迹独立 Bernoulli(0.5) 抽源的无周期流：
      source_i ~ Bernoulli(0.5), i=1..2*n_pairs（期望出生比 S:F = 1:1）
    无固定截断上限；轨迹直接拼接，每个轨迹最后一个符号为 X（自然分隔符）。
    轨迹内部非 X 符号条件独立：
      S: 非 X 时 P(1)=eps, P(0)=1-eps；停机率 1/L；总长度（含 X）均值 L。
      F: 非 X 时 P(1)=0.90, P(0)=0.10；停机率 0.20；总长度（含 X）均值 5。
    实际生成的 S/F 轨迹条数、经验流式 token 比与各源 token 总数均写入 meta。
    """
    if not (0.0 < eps < 1.0):
        raise ValueError("eps 必须在 (0,1)")
    if L <= 1.0:
        raise ValueError("L 必须 > 1")
    rng = np.random.default_rng(int(seed))
    p_stop_s = 1.0 / float(L)
    n_cycles = 2 * int(n_pairs)
    chunk_cycles = max(1, 2 * int(chunk_pairs))
    # 总轨迹数 2*N_pairs，每条轨迹独立 50% 概率选 S、50% 概率选 F（预先一次性判定）。
    is_s_all = rng.random(n_cycles) < 0.5
    n_s_cycles = int(np.count_nonzero(is_s_all))
    n_f_cycles = int(n_cycles - n_s_cycles)
    if n_s_cycles <= 0 or n_f_cycles <= 0:
        raise RuntimeError(f"S/F 轨迹数异常: n_S={n_s_cycles}, n_F={n_f_cycles}")
    chunks: List[np.ndarray] = []
    total_s_tokens = 0
    total_f_tokens = 0
    max_len_s = 0
    max_len_f = 0
    for start in range(0, n_cycles, chunk_cycles):
        m = min(chunk_cycles, n_cycles - start)
        # 切片取本块的 50/50 抽源结果（替代 1.0 版的 S,F 交替拼接）。
        is_s = is_s_all[start : start + m]
        n_s = int(np.count_nonzero(is_s))
        n_f = int(m - n_s)
        lengths = np.empty(m, dtype=np.int64)
        if n_s > 0:
            len_s = rng.geometric(p_stop_s, size=n_s)  # 含末端 X，支撑 1..∞，无截断
            lengths[is_s] = len_s
            total_s_tokens += int(len_s.sum())
            max_len_s = max(max_len_s, int(len_s.max()))
        if n_f > 0:
            len_f = rng.geometric(H_F, size=n_f)  # 均值 5，含末端 X，支撑 1..∞
            lengths[~is_s] = len_f
            total_f_tokens += int(len_f.sum())
            max_len_f = max(max_len_f, int(len_f.max()))
        total = int(lengths.sum())
        ends = np.cumsum(lengths) - 1
        p1_per_cycle = np.where(
            is_s, np.float32(eps), np.float32(0.90)
        ).astype(np.float32)  # S 非 X 时 P(1)=eps；F 非 X 时 P(1)=0.90
        u = rng.random(total, dtype=np.float32)
        toks = (u < np.repeat(p1_per_cycle, lengths)).astype(np.int8)
        toks[ends] = np.int8(TOKEN_X)
        chunks.append(toks)
    if n_s_cycles + n_f_cycles != n_cycles:
        raise RuntimeError("轨迹总数不等于 2*N_pairs")
    stream = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    token_counts = np.bincount(stream, minlength=VOCAB_SIZE).astype(np.int64)
    if int(token_counts[TOKEN_X]) != n_cycles:
        raise RuntimeError(
            f"X 数量不等于出生轨迹总数: X={token_counts[TOKEN_X]}, 2N={n_cycles}"
        )
    if stream.size != total_s_tokens + total_f_tokens:
        raise RuntimeError("流长度与各源轨迹长度总和不一致")
    meta = {
        "seed": int(seed),
        "source_sampling": "i.i.d. Bernoulli(0.5) per trajectory via rng.random(n_cycles) < 0.5",
        "n_planned_pairs_per_source": int(n_pairs),
        "n_cycles_total": int(n_cycles),
        "n_S_cycles": int(n_s_cycles),
        "n_F_cycles": int(n_f_cycles),
        "empirical_S_cycle_fraction": float(n_s_cycles / n_cycles),
        "empirical_F_cycle_fraction": float(n_f_cycles / n_cycles),
        "empirical_birth_ratio_S_to_F": float(n_s_cycles / n_f_cycles),
        "empirical_birth_ratio_F_to_S": float(n_f_cycles / n_s_cycles),
        "total_tokens": int(stream.size),
        "total_S_tokens": int(total_s_tokens),
        "total_F_tokens": int(total_f_tokens),
        "empirical_S_token_fraction": float(total_s_tokens / stream.size),
        "empirical_F_token_fraction": float(total_f_tokens / stream.size),
        "empirical_stream_token_ratio_S_to_F": float(total_s_tokens / total_f_tokens),
        "empirical_stream_token_ratio_F_to_S": float(total_f_tokens / total_s_tokens),
        "expected_stream_token_ratio_F_to_S_infinite": float(5.0 / float(L)),
        "empirical_mean_S_cycle_length": float(total_s_tokens / n_s_cycles),
        "empirical_mean_F_cycle_length": float(total_f_tokens / n_f_cycles),
        "max_S_cycle_length_untruncated": int(max_len_s),
        "max_F_cycle_length_untruncated": int(max_len_f),
        "token_counts": {SYMBOLS[i]: int(token_counts[i]) for i in range(VOCAB_SIZE)},
        "token_fractions": {
            SYMBOLS[i]: float(token_counts[i] / stream.size) for i in range(VOCAB_SIZE)
        },
    }
    return stream, meta


def _preceding_one_run_lengths(stream: np.ndarray) -> np.ndarray:
    """pr[i] = 紧邻位置 i 之前连续符号 1 的个数（i=0 时为 0）。"""
    n = int(stream.size)
    idx = np.arange(n, dtype=np.int64)
    is_one = stream == TOKEN_ONE
    last_non_one = np.maximum.accumulate(np.where(~is_one, idx, -1))
    pr = np.zeros(n, dtype=np.int32)
    if n > 1:
        prev_is_one = stream[:-1] == TOKEN_ONE
        pr[1:] = np.where(
            prev_is_one,
            np.arange(1, n, dtype=np.int64) - 1 - last_non_one[:-1],
            0,
        ).astype(np.int32)
    return pr


def stream_conditional_stats(stream: np.ndarray, kmax: int = K_MAX) -> Dict[str, Any]:
    """整条流上的经验条件分布 p_stream(0|1^k)（用于区分有限语料统计误差与网络拟合误差）。"""
    pr = _preceding_one_run_lengths(stream)
    empirical_p0: List[float] = []
    empirical_delta: List[float] = []
    context_counts: List[int] = []
    conditional_counts: List[Dict[str, int]] = []
    for k in range(0, kmax + 1):
        mask = pr >= k
        cnt = np.bincount(stream[mask], minlength=VOCAB_SIZE).astype(np.int64)
        n_ctx = int(mask.sum())
        if n_ctx <= 0:
            raise RuntimeError(f"流中不存在上下文 1^{k}")
        p0 = float(cnt[TOKEN_ZERO] / n_ctx)
        empirical_p0.append(p0)
        empirical_delta.append(float(delta_from_p0(p0)))
        context_counts.append(n_ctx)
        conditional_counts.append({SYMBOLS[i]: int(cnt[i]) for i in range(VOCAB_SIZE)})
    return {
        "k": list(range(0, kmax + 1)),
        "context_counts_before_next_token": context_counts,
        "counts_next_symbol": conditional_counts,
        "empirical_p0_given_1k": empirical_p0,
        "empirical_delta_given_1k": empirical_delta,
    }


# ---------------------------------------------------------------------------
# 三、纯 NumPy GRU：前向、精确 BPTT、Adam、梯度检验、裸前缀推理
# ---------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    # 数值稳定写法；float32 / float64 均可用。训练中 |x| 远小于 60，clip 不改变有效梯度。
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def init_params(
    seed: int,
    hidden_dim: int = H_DIM,
    dtype: Any = np.float32,
    e_std: float = 0.1,
    h_std: float = 0.1,
    out_std: float = 0.1,
) -> Dict[str, np.ndarray]:
    """初始化 GRU 参数（键顺序固定，保证随机数消耗可复现）。"""
    rng = np.random.default_rng(int(seed))
    H = int(hidden_dim)
    V = VOCAB_SIZE
    u_std = math.sqrt(2.0 / (H + H))
    return {
        "Ez": rng.normal(0.0, e_std, size=(V, H)).astype(dtype),
        "Er": rng.normal(0.0, e_std, size=(V, H)).astype(dtype),
        "En": rng.normal(0.0, e_std, size=(V, H)).astype(dtype),
        "Uz": rng.normal(0.0, u_std, size=(H, H)).astype(dtype),
        "Ur": rng.normal(0.0, u_std, size=(H, H)).astype(dtype),
        "Un": rng.normal(0.0, u_std, size=(H, H)).astype(dtype),
        "bz": np.zeros(H, dtype=dtype),
        "br": np.zeros(H, dtype=dtype),
        "bn": np.zeros(H, dtype=dtype),
        "h0": rng.normal(0.0, h_std, size=H).astype(dtype),
        "Wout": rng.normal(0.0, out_std, size=(V, H)).astype(dtype),
        "bout": np.zeros(V, dtype=dtype),
    }


def forward_backward(
    params: Dict[str, np.ndarray],
    seq: np.ndarray,
    need_grad: bool = True,
) -> Tuple[float, Dict[str, np.ndarray] | None]:
    """
    向量化序列前向与精确 BPTT（mini-batch，batch 维在 axis=0）。
    seq: (B,T) 整数 token（0/1/2）。
    约定：
      - 位置 t=0：h_0 为可学习初始隐状态，logits_0 = Wout h0 + bout，预测 seq[:,0]；
      - 位置 t>=1：h_t = GRU(h_{t-1}, onehot(seq[:,t-1]))，logits_t = Wout h_t + bout，预测 seq[:,t]。
    GRU 方程（与常见 PyTorch 记号同构，单 bias 变体）：
      z_t = sigmoid(Ez[x_{t-1}] + Uz h_{t-1} + bz)
      r_t = sigmoid(Er[x_{t-1}] + Ur h_{t-1} + br)
      n_t = tanh(En[x_{t-1}] + Un (r_t * h_{t-1}) + bn)
      h_t = (1 - z_t) * h_{t-1} + z_t * n_t
    损失为 batch 与 T 上平均交叉熵。
    """
    seq = np.asarray(seq, dtype=np.int64)
    if seq.ndim != 2:
        raise ValueError("seq 必须为 (B,T) 二维数组")
    B, T = seq.shape
    H = int(params["h0"].shape[0])
    V = int(params["Wout"].shape[0])
    dtype = params["h0"].dtype

    states = np.empty((B, T, H), dtype=dtype)
    logits = np.empty((B, T, V), dtype=dtype)
    prev = np.broadcast_to(params["h0"], (B, H)).copy()
    Wout = params["Wout"]
    bout = params["bout"]
    zs: List[np.ndarray] = []
    rs: List[np.ndarray] = []
    ns: List[np.ndarray] = []
    prevs: List[np.ndarray] = []
    toks: List[np.ndarray] = []

    for t in range(T):
        if t == 0:
            h = prev  # 可直接使用 h0 的广播副本，无输入 token
        else:
            tok = seq[:, t - 1]
            z = sigmoid(params["Ez"][tok] + prev @ params["Uz"].T + params["bz"])
            r = sigmoid(params["Er"][tok] + prev @ params["Ur"].T + params["br"])
            rp = r * prev
            n = np.tanh(params["En"][tok] + rp @ params["Un"].T + params["bn"])
            h = (1.0 - z) * prev + z * n
            zs.append(z)
            rs.append(r)
            ns.append(n)
            prevs.append(prev)
            toks.append(tok)
            prev = h
        states[:, t, :] = h
        logits[:, t, :] = h @ Wout.T + bout

    max_logits = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - max_logits)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]
    p_true = probs[b_idx, t_idx, seq]
    tiny = 1e-30 if dtype == np.float32 else 1e-300
    loss = float(-np.mean(np.log(np.maximum(p_true, tiny))))

    if not need_grad:
        return loss, None

    dlogits = probs.copy()
    dlogits[b_idx, t_idx, seq] -= 1.0
    dlogits /= float(B * T)

    grads: Dict[str, np.ndarray] = {}
    grads["Wout"] = np.einsum("btd,bth->dh", dlogits, states)
    grads["bout"] = dlogits.sum(axis=(0, 1))
    dstates = dlogits @ Wout  # (B,T,H)
    for key in ("Ez", "Er", "En", "Uz", "Ur", "Un", "bz", "br", "bn"):
        grads[key] = np.zeros_like(params[key])
    eye = np.eye(V, dtype=dtype)
    dh = dstates[:, T - 1, :].copy()

    for t in range(T - 1, 0, -1):
        idx = t - 1
        z = zs[idx]
        r = rs[idx]
        n = ns[idx]
        prev = prevs[idx]
        tok = toks[idx]

        dpre_n = dh * z * (1.0 - n * n)
        tmp = dpre_n @ params["Un"]  # = dL/d(r * prev)
        dprev = dh * (1.0 - z) + tmp * r
        dr = tmp * prev
        dpre_r = dr * r * (1.0 - r)
        dpre_z = dh * (n - prev) * z * (1.0 - z)

        dprev += dpre_z @ params["Uz"] + dpre_r @ params["Ur"]
        grads["Uz"] += dpre_z.T @ prev
        grads["Ur"] += dpre_r.T @ prev
        grads["Un"] += dpre_n.T @ (r * prev)
        grads["bz"] += dpre_z.sum(axis=0)
        grads["br"] += dpre_r.sum(axis=0)
        grads["bn"] += dpre_n.sum(axis=0)
        onehot = eye[tok]
        grads["Ez"] += onehot.T @ dpre_z
        grads["Er"] += onehot.T @ dpre_r
        grads["En"] += onehot.T @ dpre_n
        dh = dprev + dstates[:, idx, :]

    grads["h0"] = dh.sum(axis=0)
    return loss, grads


def finite_difference_gradient_check() -> Dict[str, Any]:
    """
    启动全网格前运行 1 次快速有限差分数值梯度检验（float64，中心差分）：
      - 单步 T=1：检验输出头与 h0；
      - 多步 T=10：检验完整 GRU 多步 BPTT（含全部门控、循环权、embedding、输出头与 h0）。
    逐元素相对误差 rel = |ana-num| / max(|ana|,|num|,1e-12)。
    """
    params = init_params(
        seed=GRAD_CHECK_SEED,
        hidden_dim=H_DIM,
        dtype=np.float64,
        e_std=0.2,
        h_std=0.3,
        out_std=0.2,
    )
    # 固定测试 batch：T=1 覆盖 0/1/X 目标；T=10 含全 1 长前缀与多样混合前缀。
    seq_single = np.array([[0], [1], [2], [1]], dtype=np.int64)
    seq_multi = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0, 2, 1, 1, 1, 2],
            [0, 0, 1, 1, 2, 0, 1, 1, 1, 0],
            [2, 2, 2, 0, 0, 0, 1, 2, 1, 1],
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 2],
            [0, 1, 1, 1, 1, 1, 1, 2, 0, 0],
            [2, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 2, 1, 1, 1, 1, 1],
        ],
        dtype=np.int64,
    )
    h = float(GRAD_CHECK_STEP)
    num_scalar_params = int(sum(params[key].size for key in PARAM_KEYS))
    cases: List[Dict[str, Any]] = []
    for case_name, seq in (("single_step_T1", seq_single), ("multi_step_T10", seq_multi)):
        loss, grads = forward_backward(params, seq, need_grad=True)
        assert grads is not None
        ana_all: List[float] = []
        num_all: List[float] = []
        max_rel = 0.0
        max_abs = 0.0
        worst: Dict[str, Any] = {}
        for key in PARAM_KEYS:
            flat = params[key].ravel()
            g_ana = np.asarray(grads[key], dtype=np.float64).ravel()
            for i in range(flat.size):
                orig = flat[i]
                flat[i] = orig + h
                loss_plus, _ = forward_backward(params, seq, need_grad=False)
                flat[i] = orig - h
                loss_minus, _ = forward_backward(params, seq, need_grad=False)
                flat[i] = orig
                num = (loss_plus - loss_minus) / (2.0 * h)
                ana = float(g_ana[i])
                abs_err = abs(ana - num)
                denom = max(abs(ana), abs(num))
                rel_err = abs_err / denom if denom > 0.0 else 0.0
                ana_all.append(ana)
                num_all.append(num)
                if abs_err > max_abs:
                    max_abs = abs_err
                if rel_err > max_rel:
                    max_rel = rel_err
                    worst = {
                        "param": key,
                        "flat_index": int(i),
                        "analytic": float(ana),
                        "numeric": float(num),
                        "abs_error": float(abs_err),
                        "rel_error": float(rel_err),
                    }
        ana_vec = np.asarray(ana_all, dtype=np.float64)
        num_vec = np.asarray(num_all, dtype=np.float64)
        frob_rel = float(
            np.linalg.norm(ana_vec - num_vec)
            / max(np.linalg.norm(ana_vec), np.linalg.norm(num_vec), 1e-12)
        )
        passed = bool(max_rel < GRAD_CHECK_TOL and np.isfinite(max_rel))
        cases.append(
            {
                "case": case_name,
                "batch_size": int(seq.shape[0]),
                "seq_len": int(seq.shape[1]),
                "loss": float(loss),
                "num_scalar_params_checked": num_scalar_params,
                "num_checks": int(2 * num_scalar_params),
                "finite_diff_step": h,
                "max_rel_error": float(max_rel),
                "max_abs_error": float(max_abs),
                "frobenius_rel_error": frob_rel,
                "worst_entry": worst,
                "passed": passed,
            }
        )
    overall = max(c["max_rel_error"] for c in cases)
    return {
        "seed": int(GRAD_CHECK_SEED),
        "dtype": "float64",
        "finite_diff_scheme": "central_difference",
        "finite_diff_step": h,
        "rel_error_definition": "|analytic-numeric| / max(|analytic|,|numeric|,1e-12)",
        "tolerance": float(GRAD_CHECK_TOL),
        "num_scalar_params": num_scalar_params,
        "cases": cases,
        "max_rel_error": float(overall),
        "max_abs_error": float(max(c["max_abs_error"] for c in cases)),
        "passed": bool(all(c["passed"] for c in cases) and overall < GRAD_CHECK_TOL),
    }


def gru_step_single(params: Dict[str, np.ndarray], h: np.ndarray, token: int) -> np.ndarray:
    """单个隐状态前进一步（推理用，float64 参数）。"""
    tok = int(token)
    z = sigmoid(params["Ez"][tok] + params["Uz"] @ h + params["bz"])
    r = sigmoid(params["Er"][tok] + params["Ur"] @ h + params["br"])
    n = np.tanh(params["En"][tok] + params["Un"] @ (r * h) + params["bn"])
    return (1.0 - z) * h + z * n


def softmax_vec(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


def evaluate_prefixes(
    params: Dict[str, np.ndarray],
    kmax: int = K_MAX,
    x_control: bool = False,
) -> np.ndarray:
    """
    裸前缀推理评估（float64）：
      - 默认：k=0 直接用 h0 -> 输出头；k>=1 从 h0 依次喂入 k 个 '1'。
      - x_control=True：先从 h0 喂入一个分隔符 'X'，再喂入 k 个 '1'（k=0 表示仅 X 后）。
    返回形状 (kmax+1, 3) 的概率矩阵，行 k 对应 p(. | 1^k) 或 p(. | X,1^k)。
    """
    p64 = {key: np.asarray(val, dtype=np.float64) for key, val in params.items()}
    out = np.empty((kmax + 1, VOCAB_SIZE), dtype=np.float64)
    h = p64["h0"].copy()
    if x_control:
        h = gru_step_single(p64, h, TOKEN_X)
    out[0] = softmax_vec(p64["Wout"] @ h + p64["bout"])
    for k in range(1, kmax + 1):
        h = gru_step_single(p64, h, TOKEN_ONE)
        out[k] = softmax_vec(p64["Wout"] @ h + p64["bout"])
    # 概率归一化与有限性自检（不修改结果）
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("prefix 推理输出含 NaN/Inf")
    if np.max(np.abs(out.sum(axis=1) - 1.0)) > 1e-12:
        raise FloatingPointError("prefix 推理输出行和偏离 1")
    return out


# ---------------------------------------------------------------------------
# 三-B、纯 NumPy 1 层因果自注意力 Transformer：前向、精确反传、梯度检验、裸前缀推理
# ---------------------------------------------------------------------------
def init_params_transformer(
    seed: int,
    d_model: int = TF_D_MODEL,
    d_ff: int = TF_D_FF,
    window: int = WINDOW,
    dtype: Any = np.float32,
) -> Dict[str, np.ndarray]:
    """
    初始化 1 层因果 Transformer 参数（键顺序固定，保证随机数消耗可复现）。
      e_start: 可学习窗口起点向量（随机偏移切窗位置 0 的固定特征，不是 BOS 符号）
      E: (V,D) 词嵌入；P: (W,D) 绝对位置编码
      注意力：Pre-RMSNorm + 多头因果自注意力 + 残差
      MLP：Pre-RMSNorm + D->d_ff->D tanh + 残差
      输出头：Wout (V,D), bout (V,)；无额外特殊符号。
    """
    D = int(d_model)
    F = int(d_ff)
    if D % TF_N_HEADS != 0:
        raise ValueError("d_model 必须能被 n_heads 整除")
    rng = np.random.default_rng(int(seed))
    V = VOCAB_SIZE
    proj_std = math.sqrt(2.0 / (D + D))
    ff1_std = math.sqrt(2.0 / (D + F))
    ff2_std = math.sqrt(2.0 / (F + D))
    return {
        "e_start": rng.normal(0.0, 0.20, size=D).astype(dtype),
        "E": rng.normal(0.0, 0.20, size=(V, D)).astype(dtype),
        "P": rng.normal(0.0, 0.10, size=(int(window), D)).astype(dtype),
        "gamma1": np.ones(D, dtype=dtype),
        "gamma2": np.ones(D, dtype=dtype),
        "Wq": rng.normal(0.0, proj_std, size=(D, D)).astype(dtype),
        "Wk": rng.normal(0.0, proj_std, size=(D, D)).astype(dtype),
        "Wv": rng.normal(0.0, proj_std, size=(D, D)).astype(dtype),
        "Wo": rng.normal(0.0, proj_std, size=(D, D)).astype(dtype),
        "bq": np.zeros(D, dtype=dtype),
        "bv": np.zeros(D, dtype=dtype),
        "bo": np.zeros(D, dtype=dtype),
        "W1": rng.normal(0.0, ff1_std, size=(D, F)).astype(dtype),
        "b1": np.zeros(F, dtype=dtype),
        "W2": rng.normal(0.0, ff2_std, size=(F, D)).astype(dtype),
        "b2": np.zeros(D, dtype=dtype),
        "Wout": rng.normal(0.0, 0.10, size=(V, D)).astype(dtype),
        "bout": np.zeros(V, dtype=dtype),
    }


def _rmsnorm_forward(
    x: np.ndarray, gamma: np.ndarray, eps: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RMSNorm: y = gamma * x / sqrt(mean(x^2, axis=-1) + eps)。"""
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    u = x * inv_rms
    y = u * gamma
    return y, u, inv_rms


def _rmsnorm_backward(
    dy: np.ndarray,
    gamma: np.ndarray,
    u: np.ndarray,
    inv_rms: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    reduce_axes = tuple(range(dy.ndim - 1))
    dgamma = np.sum(dy * u, axis=reduce_axes)
    du = dy * gamma
    dx = (du - u * np.mean(du * u, axis=-1, keepdims=True)) * inv_rms
    return dx, dgamma


def _build_transformer_input_embeddings(
    params: Dict[str, np.ndarray], seq: np.ndarray
) -> np.ndarray:
    """
    训练/评估对齐的移位输入：
      pos 0:   e_start + P[0]
      pos t>=1: E[seq[t-1]] + P[t]
    输出 (B,T,D)；T 必须 <= W。
    """
    seq = np.asarray(seq, dtype=np.int64)
    if seq.ndim != 2:
        raise ValueError("seq 必须为 (B,T) 二维数组")
    B, T = seq.shape
    if T < 1:
        raise ValueError("序列长度必须 >= 1")
    W = int(params["P"].shape[0])
    if T > W:
        raise ValueError(f"序列长度 T={T} 超过位置编码长度 W={W}")
    D = int(params["e_start"].shape[0])
    dtype = params["e_start"].dtype
    x_emb = np.empty((B, T, D), dtype=dtype)
    x_emb[:, 0, :] = params["e_start"] + params["P"][0]
    if T > 1:
        x_emb[:, 1:, :] = (
            params["E"][seq[:, : T - 1]] + params["P"][None, 1:T, :]
        )
    return x_emb


def _transformer_forward(
    params: Dict[str, np.ndarray],
    x_emb: np.ndarray,
    need_cache: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any] | None]:
    """
    1 层因果自注意力 Transformer 核心前向（严格下三角掩码，无未来泄漏）。
      N1 = RMSNorm(x_emb; gamma1)
      Q,K,V = N1 Wq+bq, N1 Wk+bk, N1 Wv+bv（H 头，d_h=D/H）
      A = softmax(mask_causal(Q K^T / sqrt(d_h)))
      O = concat_heads(A V) Wo + bo
      X1 = x_emb + O
      N2 = RMSNorm(X1; gamma2)
      X2 = X1 + tanh(N2 W1 + b1) W2 + b2
      logits = X2 Wout^T + bout
    """
    B, T, D = x_emb.shape
    H = int(TF_N_HEADS)
    if D % H != 0:
        raise ValueError("D 必须能被头数整除")
    dh = D // H
    dtype = x_emb.dtype
    eps = TF_RMS_EPS
    inv_sqrt_dh = 1.0 / math.sqrt(float(dh))

    N1, u1, inv_rms1 = _rmsnorm_forward(x_emb, params["gamma1"], eps)
    Q = N1 @ params["Wq"] + params["bq"]
    # 注：softmax 对每个 query 的所有 key 加同一常数不变，故省略冗余的 key bias。
    K = N1 @ params["Wk"]
    V = N1 @ params["Wv"] + params["bv"]
    Qh = Q.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
    Kh = K.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
    Vh = V.reshape(B, T, H, dh).transpose(0, 2, 1, 3)

    scores = np.matmul(Qh, Kh.swapaxes(-1, -2)) * inv_sqrt_dh  # (B,H,T,T)
    causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(causal_mask[None, None, :, :], -1.0e30, scores)
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    ctx_heads = np.matmul(attn, Vh)  # (B,H,T,dh)
    ctx = ctx_heads.transpose(0, 2, 1, 3).reshape(B, T, D)
    attn_out = ctx @ params["Wo"] + params["bo"]
    X1 = x_emb + attn_out

    N2, u2, inv_rms2 = _rmsnorm_forward(X1, params["gamma2"], eps)
    hpre = N2 @ params["W1"] + params["b1"]
    hact = np.tanh(hpre)
    mlp_out = hact @ params["W2"] + params["b2"]
    X2 = X1 + mlp_out

    logits = X2 @ params["Wout"].T + params["bout"]
    if not need_cache:
        return logits, None
    cache = {
        "u1": u1,
        "inv_rms1": inv_rms1,
        "N1": N1,
        "Qh": Qh,
        "Kh": Kh,
        "Vh": Vh,
        "attn": attn,
        "ctx": ctx,
        "ctx_heads": ctx_heads,
        "u2": u2,
        "inv_rms2": inv_rms2,
        "N2": N2,
        "hact": hact,
        "X2": X2,
        "dtype": dtype,
    }
    return logits, cache


def forward_backward_transformer(
    params: Dict[str, np.ndarray],
    seq: np.ndarray,
    need_grad: bool = True,
) -> Tuple[float, Dict[str, np.ndarray] | None]:
    """
    Transformer 训练前向 + 精确向量化反传（mini-batch，损失为 batch 与 T 上平均交叉熵）。
    seq: (B,T) 目标 token；输入由 _build_transformer_input_embeddings 构造，
    位置 t 输出预测 seq[:,t]（位置 0 由 e_start+P[0] 预测，t>=1 由前一 token 嵌入预测）。
    """
    seq = np.asarray(seq, dtype=np.int64)
    if seq.ndim != 2:
        raise ValueError("seq 必须为 (B,T) 二维数组")
    B, T = seq.shape
    x_emb = _build_transformer_input_embeddings(params, seq)
    logits, cache = _transformer_forward(params, x_emb, need_cache=need_grad)
    dtype = x_emb.dtype
    D = int(x_emb.shape[-1])
    H = int(TF_N_HEADS)
    dh = D // H
    V = int(params["Wout"].shape[0])

    max_logits = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - max_logits)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]
    p_true = probs[b_idx, t_idx, seq]
    tiny = 1e-30 if dtype == np.float32 else 1e-300
    loss = float(-np.mean(np.log(np.maximum(p_true, tiny))))

    if not need_grad:
        return loss, None
    assert cache is not None
    N1 = cache["N1"]
    Qh = cache["Qh"]
    Kh = cache["Kh"]
    Vh = cache["Vh"]
    attn = cache["attn"]
    ctx = cache["ctx"]
    ctx_heads = cache["ctx_heads"]
    N2 = cache["N2"]
    hact = cache["hact"]
    X2 = cache["X2"]

    dlogits = probs.copy()
    dlogits[b_idx, t_idx, seq] -= 1.0
    dlogits = dlogits / dtype.type(B * T)

    grads: Dict[str, np.ndarray] = {}
    dlogits_flat = dlogits.reshape(B * T, V)
    X2_flat = X2.reshape(B * T, D)
    grads["Wout"] = dlogits_flat.T @ X2_flat
    grads["bout"] = np.sum(dlogits, axis=(0, 1))
    dX2 = dlogits @ params["Wout"]

    # MLP 分支与残差
    dX1 = dX2.copy()  # 残差 X2 = X1 + M
    dM = dX2
    hact_flat = hact.reshape(B * T, -1)
    dM_flat = dM.reshape(B * T, D)
    grads["W2"] = hact_flat.T @ dM_flat
    grads["b2"] = np.sum(dM, axis=(0, 1))
    dhact = dM @ params["W2"].T
    dhpre = dhact * (1.0 - hact * hact)
    N2_flat = N2.reshape(B * T, D)
    dhpre_flat = dhpre.reshape(B * T, -1)
    grads["W1"] = N2_flat.T @ dhpre_flat
    grads["b1"] = np.sum(dhpre, axis=(0, 1))
    dN2 = dhpre @ params["W1"].T
    dX1_norm2, grads["gamma2"] = _rmsnorm_backward(
        dN2, params["gamma2"], cache["u2"], cache["inv_rms2"]
    )
    dX1 = dX1 + dX1_norm2

    # 注意力分支与残差
    dO = dX1
    dX = dX1.copy()  # 残差 X1 = x_emb + O
    ctx_flat = ctx.reshape(B * T, D)
    dO_flat = dO.reshape(B * T, D)
    grads["Wo"] = ctx_flat.T @ dO_flat
    grads["bo"] = np.sum(dO, axis=(0, 1))
    dctx = (dO @ params["Wo"].T).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
    dattn = np.matmul(dctx, Vh.swapaxes(-1, -2))  # (B,H,T,T)
    dVh = np.matmul(attn.swapaxes(-1, -2), dctx)  # (B,H,T,dh)
    dattn_sum = np.sum(dattn * attn, axis=-1, keepdims=True)
    dscores = attn * (dattn - dattn_sum)
    dscores = dscores * dtype.type(1.0 / math.sqrt(float(dh)))
    dQh = np.matmul(dscores, Kh)
    dKh = np.matmul(dscores.swapaxes(-1, -2), Qh)
    dQ = dQh.transpose(0, 2, 1, 3).reshape(B, T, D)
    dK = dKh.transpose(0, 2, 1, 3).reshape(B, T, D)
    dV = dVh.transpose(0, 2, 1, 3).reshape(B, T, D)
    N1_flat = N1.reshape(B * T, D)
    dQ_flat = dQ.reshape(B * T, D)
    dK_flat = dK.reshape(B * T, D)
    dV_flat = dV.reshape(B * T, D)
    grads["Wq"] = N1_flat.T @ dQ_flat
    grads["Wk"] = N1_flat.T @ dK_flat
    grads["Wv"] = N1_flat.T @ dV_flat
    grads["bq"] = np.sum(dQ, axis=(0, 1))
    grads["bv"] = np.sum(dV, axis=(0, 1))
    dN1 = (
        dQ @ params["Wq"].T
        + dK @ params["Wk"].T
        + dV @ params["Wv"].T
    )
    dX_attn, grads["gamma1"] = _rmsnorm_backward(
        dN1, params["gamma1"], cache["u1"], cache["inv_rms1"]
    )
    dX = dX + dX_attn

    # 输入嵌入与位置编码梯度
    grads["e_start"] = np.sum(dX[:, 0, :], axis=0)
    grads["P"] = np.zeros_like(params["P"])
    grads["P"][:T, :] = np.sum(dX, axis=0)
    grads["E"] = np.zeros_like(params["E"])
    if T > 1:
        d_prev = dX[:, 1:, :]
        prev_tokens = seq[:, : T - 1]
        onehot = np.eye(V, dtype=dtype)[prev_tokens]
        grads["E"] = onehot.reshape(-1, V).T @ d_prev.reshape(-1, D)
    return loss, grads


def finite_difference_gradient_check_transformer() -> Dict[str, Any]:
    """
    启动全网格前对 Causal Transformer 全部标量参数做一次 float64 中心差分检验。
    使用 T=W=10 的多样 batch（覆盖全部符号 0/1/X、长 1 前缀及全部 10 个位置编码），
    逐元素相对误差 rel = |ana-num| / max(|ana|,|num|,1e-12)。
    """
    params = init_params_transformer(
        seed=GRAD_CHECK_SEED + 1000,
        d_model=TF_D_MODEL,
        d_ff=TF_D_FF,
        window=WINDOW,
        dtype=np.float64,
    )
    seq_multi = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0, 2, 1, 1, 1, 2],
            [0, 0, 1, 1, 2, 0, 1, 1, 1, 0],
            [2, 2, 2, 0, 0, 0, 1, 2, 1, 1],
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 2],
            [0, 1, 1, 1, 1, 1, 1, 2, 0, 0],
        ],
        dtype=np.int64,
    )
    h = float(GRAD_CHECK_STEP)
    num_scalar_params = int(sum(params[key].size for key in TF_PARAM_KEYS))
    loss, grads = forward_backward_transformer(params, seq_multi, need_grad=True)
    assert grads is not None
    max_rel = 0.0
    max_abs = 0.0
    worst: Dict[str, Any] = {}
    ana_all: List[float] = []
    num_all: List[float] = []
    for key in TF_PARAM_KEYS:
        flat = params[key].ravel()
        g_ana = np.asarray(grads[key], dtype=np.float64).ravel()
        for i in range(flat.size):
            orig = flat[i]
            flat[i] = orig + h
            loss_plus, _ = forward_backward_transformer(params, seq_multi, need_grad=False)
            flat[i] = orig - h
            loss_minus, _ = forward_backward_transformer(params, seq_multi, need_grad=False)
            flat[i] = orig
            num = (loss_plus - loss_minus) / (2.0 * h)
            ana = float(g_ana[i])
            abs_err = abs(ana - num)
            denom = max(abs(ana), abs(num), 1e-12)
            rel_err = abs_err / denom
            ana_all.append(ana)
            num_all.append(num)
            if abs_err > max_abs:
                max_abs = abs_err
            if rel_err > max_rel:
                max_rel = rel_err
                worst = {
                    "param": key,
                    "flat_index": int(i),
                    "analytic": float(ana),
                    "numeric": float(num),
                    "abs_error": float(abs_err),
                    "rel_error": float(rel_err),
                }
    ana_vec = np.asarray(ana_all, dtype=np.float64)
    num_vec = np.asarray(num_all, dtype=np.float64)
    frob_rel = float(
        np.linalg.norm(ana_vec - num_vec)
        / max(np.linalg.norm(ana_vec), np.linalg.norm(num_vec), 1e-12)
    )
    case_name = "multi_step_T10"
    passed = bool(max_rel < GRAD_CHECK_TOL and np.isfinite(max_rel))
    cases = [
        {
            "case": case_name,
            "batch_size": int(seq_multi.shape[0]),
            "seq_len": int(seq_multi.shape[1]),
            "loss": float(loss),
            "num_scalar_params_checked": num_scalar_params,
            "num_checks": int(2 * num_scalar_params),
            "finite_diff_step": h,
            "max_rel_error": float(max_rel),
            "max_abs_error": float(max_abs),
            "frobenius_rel_error": frob_rel,
            "worst_entry": worst,
            "passed": passed,
        }
    ]
    return {
        "architecture": "causal_transformer_1layer",
        "seed": int(GRAD_CHECK_SEED + 1000),
        "dtype": "float64",
        "finite_diff_scheme": "central_difference",
        "finite_diff_step": h,
        "rel_error_definition": "|analytic-numeric| / max(|analytic|,|numeric|,1e-12)",
        "tolerance": float(GRAD_CHECK_TOL),
        "num_scalar_params": num_scalar_params,
        "cases": cases,
        "max_rel_error": float(max_rel),
        "max_abs_error": float(max_abs),
        "passed": bool(passed),
    }


def evaluate_prefixes_transformer(
    params: Dict[str, np.ndarray],
    kmax: int = K_MAX,
    x_control: bool = False,
) -> np.ndarray:
    """
    Causal Transformer 裸前缀推理评估（float64，显式按规格构造序列）：
      - 裸前缀 k=0: [e_start+P[0]] -> 位置 0 输出 p(.|空)；
      - 裸前缀 k>=1: [e_start+P[0], E[1]+P[1], ..., E[1]+P[k]] -> 位置 k 输出 p(.|1^k)；
      - x_control=True: [e_start+P[0], E[X]+P[1], E[1]+P[2], ..., E[1]+P[k+1]]
        -> 位置 k+1 输出 p(.|X,1^k)。
    返回形状 (kmax+1,3) 的概率矩阵；绝不向裸前缀前添加 X 或 <BOS> 符号。
    """
    p64 = {key: np.asarray(val, dtype=np.float64) for key, val in params.items()}
    W = int(p64["P"].shape[0])
    D = int(p64["e_start"].shape[0])
    out = np.empty((kmax + 1, VOCAB_SIZE), dtype=np.float64)
    for k in range(kmax + 1):
        if x_control:
            T = k + 2
            pos = k + 1
            if T > W:
                raise ValueError(f"X+1^k 序列长度 {T} 超过位置编码长度 W={W}")
            x_emb = np.empty((1, T, D), dtype=np.float64)
            x_emb[0, 0, :] = p64["e_start"] + p64["P"][0]
            x_emb[0, 1, :] = p64["E"][TOKEN_X] + p64["P"][1]
            for j in range(2, T):
                x_emb[0, j, :] = p64["E"][TOKEN_ONE] + p64["P"][j]
        else:
            T = k + 1
            pos = k
            if T > W:
                raise ValueError(f"裸前缀序列长度 {T} 超过位置编码长度 W={W}")
            x_emb = np.empty((1, T, D), dtype=np.float64)
            x_emb[0, 0, :] = p64["e_start"] + p64["P"][0]
            for j in range(1, T):
                x_emb[0, j, :] = p64["E"][TOKEN_ONE] + p64["P"][j]
        logits, _ = _transformer_forward(p64, x_emb, need_cache=False)
        out[k] = softmax_vec(logits[0, pos, :])
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Transformer prefix 推理输出含 NaN/Inf")
    if np.max(np.abs(out.sum(axis=1) - 1.0)) > 1e-12:
        raise FloatingPointError("Transformer prefix 推理输出行和偏离 1")
    return out


def _cosine_lr(
    step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return float(lr_max * (step / warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress)))


def _train_sequence_model(
    params: Dict[str, np.ndarray],
    stream: np.ndarray,
    config: Dict[str, Any],
    offsets_seed: int,
    L: float,
    eps: float,
    param_keys: Sequence[str],
    forward_backward_fn: Any,
    evaluate_fn: Any,
    architecture: str,
) -> Tuple[float, Dict[str, Any]]:
    """
    严格流式均匀随机偏移切窗训练：
      i ~ Uniform{0, 1, ..., len(stream)-W}，窗口 x = stream[i:i+W]；
      一次窗口同时提供 t=0..W-1 共 W 个位置的预测监督。
      GRU：位置 0 用 h0，t>=1 用前一个 token 喂 GRU；
      Transformer：位置 0 用 e_start+P[0]，t>=1 用 E[x_{t-1}]+P[t] 因果自注意力。
    优化器：Adam + 全局 L2 梯度裁剪 + 线性 warmup + cosine 衰减。
    """
    B = int(config["batch_size"])
    W = int(config["window"])
    steps = int(config["steps"])
    lr_max = float(config["lr_max"])
    lr_min = float(config["lr_min"])
    warmup = int(config["warmup_steps"])
    clip = float(config["grad_clip"])
    beta1 = float(config["adam_beta1"])
    beta2 = float(config["adam_beta2"])
    adam_eps = float(config["adam_eps"])
    eval_every = int(config["eval_every"])
    dtype = params["Wout"].dtype

    if W != WINDOW:
        raise ValueError(f"窗口长度必须为 {WINDOW}，收到 {W}")
    n_tokens = int(stream.size)
    if n_tokens <= W:
        raise ValueError("语料过短，无法切窗")
    n_offsets = n_tokens - W + 1  # 起点 i in [0, len(stream)-W]，所有完整 W 窗口等概率
    rng = np.random.default_rng(int(offsets_seed))
    offsets_base = np.arange(W, dtype=np.int64)[None, :]

    m = {key: np.zeros_like(params[key]) for key in param_keys}
    v = {key: np.zeros_like(params[key]) for key in param_keys}

    exact_p0 = np.asarray(p0_given_1k_exact(K_EVAL, L, eps), dtype=np.float64)
    exact_delta = delta_from_p0(exact_p0)
    history: List[Dict[str, Any]] = []
    total_loss = 0.0
    interval_loss = 0.0
    interval_count = 0
    final_batch_loss = float("nan")
    last_grad_norm = 0.0
    last_lr = 0.0
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        offsets = rng.integers(0, n_offsets, size=B, dtype=np.int64)
        seq = stream[offsets[:, None] + offsets_base]
        loss, grads = forward_backward_fn(params, seq, need_grad=True)
        assert grads is not None
        if not math.isfinite(loss):
            raise FloatingPointError(f"训练在 step={step} 出现非有限 loss: {loss}")
        final_batch_loss = float(loss)
        total_loss += float(loss)
        interval_loss += float(loss)
        interval_count += 1
        for key in param_keys:
            if not np.all(np.isfinite(grads[key])):
                raise FloatingPointError(
                    f"训练在 step={step} 出现非有限梯度: param={key}"
                )

        grad_norm = math.sqrt(
            sum(
                float(np.sum(np.asarray(grads[key], dtype=np.float64) ** 2))
                for key in param_keys
            )
        )
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"训练在 step={step} 梯度范数非有限")
        last_grad_norm = float(grad_norm)
        scale = min(1.0, clip / (grad_norm + 1e-12))
        lr = _cosine_lr(step, steps, lr_max, lr_min, warmup)
        last_lr = float(lr)
        bias1 = 1.0 - beta1 ** step
        bias2 = 1.0 - beta2 ** step
        for key in param_keys:
            g = grads[key] * dtype.type(scale)
            m[key] = beta1 * m[key] + (1.0 - beta1) * g
            v[key] = beta2 * v[key] + (1.0 - beta2) * (g * g)
            m_hat = m[key] / bias1
            v_hat = v[key] / bias2
            params[key] -= dtype.type(lr) * m_hat / (np.sqrt(v_hat) + dtype.type(adam_eps))

        if step % eval_every == 0 or step == steps:
            probs_now = evaluate_fn(params, kmax=K_MAX, x_control=False)
            p0_now = probs_now[:, TOKEN_ZERO]
            delta_now = delta_from_p0(p0_now)
            abs_err_now = np.abs(delta_now - exact_delta)
            history.append(
                {
                    "step": int(step),
                    "lr": float(lr),
                    "grad_norm_before_clip": float(grad_norm),
                    "interval_mean_batch_loss": float(interval_loss / max(1, interval_count)),
                    "p0_given_11_model": float(p0_now[2]),
                    "max_abs_delta_error_vs_exact": float(np.max(abs_err_now)),
                    "abs_delta_error_k": [float(x) for x in abs_err_now],
                }
            )
            interval_loss = 0.0
            interval_count = 0

    train_seconds = float(time.perf_counter() - t0)
    info = {
        "architecture": str(architecture),
        "steps": int(steps),
        "batch_size": int(B),
        "window": int(W),
        "windows_seen_total": int(steps * B),
        "token_prediction_supervisions_total": int(steps * B * W),
        "n_valid_offsets": int(n_offsets),
        "offsets_seed": int(offsets_seed),
        "optimizer": "Adam",
        "adam_beta1": float(beta1),
        "adam_beta2": float(beta2),
        "adam_eps": float(adam_eps),
        "lr_max": float(lr_max),
        "lr_min": float(lr_min),
        "warmup_steps": int(warmup),
        "lr_schedule": "linear warmup + cosine decay to lr_min",
        "grad_clip_global_l2": float(clip),
        "dtype": str(np.dtype(dtype)),
        "evaluated_weights": "final raw weights after last Adam update",
        "final_batch_loss": float(final_batch_loss),
        "running_mean_batch_loss": float(total_loss / steps),
        "last_grad_norm_before_clip": float(last_grad_norm),
        "last_lr": float(last_lr),
        "train_seconds": float(train_seconds),
        "history": history,
    }
    return train_seconds, info


def train_model_gru(
    params: Dict[str, np.ndarray],
    stream: np.ndarray,
    config: Dict[str, Any],
    offsets_seed: int,
    L: float,
    eps: float,
) -> Tuple[float, Dict[str, Any]]:
    return _train_sequence_model(
        params,
        stream,
        config,
        offsets_seed,
        L,
        eps,
        param_keys=PARAM_KEYS,
        forward_backward_fn=forward_backward,
        evaluate_fn=evaluate_prefixes,
        architecture="gru",
    )


def train_model_transformer(
    params: Dict[str, np.ndarray],
    stream: np.ndarray,
    config: Dict[str, Any],
    offsets_seed: int,
    L: float,
    eps: float,
) -> Tuple[float, Dict[str, Any]]:
    return _train_sequence_model(
        params,
        stream,
        config,
        offsets_seed,
        L,
        eps,
        param_keys=TF_PARAM_KEYS,
        forward_backward_fn=forward_backward_transformer,
        evaluate_fn=evaluate_prefixes_transformer,
        architecture="causal_transformer_1layer",
    )


# ---------------------------------------------------------------------------
# 四、单组完整实验（在子进程中运行）
# ---------------------------------------------------------------------------
def _evaluate_architecture(
    params: Dict[str, np.ndarray],
    evaluate_fn: Any,
    exact_p0: np.ndarray,
    exact_delta: np.ndarray,
    exact_delta_stream: np.ndarray,
    train_info: Dict[str, Any],
    x_control_exact: Dict[str, Any] | None,
) -> Tuple[Dict[str, Any], Dict[str, Any] | None]:
    """对单个架构执行裸前缀与（L=1000 时的）X+1^k 推理/阈值/误差打包。"""
    probs_bare = evaluate_fn(params, kmax=K_MAX, x_control=False)
    p0_model = probs_bare[:, TOKEN_ZERO]
    delta_model = delta_from_p0(p0_model)
    kstar_int_model, kstar_cont_model, bracket_model = thresholds_from_delta(
        delta_model, K_EVAL
    )
    abs_delta_errors = np.abs(delta_model - exact_delta)
    abs_delta_errors_vs_stream = np.abs(delta_model - exact_delta_stream)
    arch_result: Dict[str, Any] = {
        "k": list(K_EVAL),
        "prefix": ["1" * k for k in K_EVAL],
        "probs": [[float(x) for x in row] for row in probs_bare],
        "p0_given_1k": [float(x) for x in p0_model],
        "delta_given_1k": [float(x) for x in delta_model],
        "kstar_int": kstar_int_model,
        "kstar_cont_linear_interp": kstar_cont_model,
        "linear_interp_bracket": bracket_model,
        "p0_given_11": float(p0_model[2]),
        "delta_given_11": float(delta_model[2]),
        "abs_delta_errors": [float(x) for x in abs_delta_errors],
        "signed_delta_errors": [float(x) for x in (delta_model - exact_delta)],
        "max_abs_delta_error": float(np.max(abs_delta_errors)),
        "mean_abs_delta_error": float(np.mean(abs_delta_errors)),
        "max_abs_delta_error_vs_stream": float(np.max(abs_delta_errors_vs_stream)),
        "mean_abs_delta_error_vs_stream": float(np.mean(abs_delta_errors_vs_stream)),
        "training": train_info,
    }
    xc_result: Dict[str, Any] | None = None
    if x_control_exact is not None:
        probs_x = evaluate_fn(params, kmax=K_MAX, x_control=True)
        p0_x = probs_x[:, TOKEN_ZERO]
        delta_x = delta_from_p0(p0_x)
        kstar_int_x, kstar_cont_x, bracket_x = thresholds_from_delta(delta_x, K_EVAL)
        abs_err_x = np.abs(delta_x - x_control_exact["delta"])
        xc_result = {
            "probs": [[float(x) for x in row] for row in probs_x],
            "p0_given_X_1k": [float(x) for x in p0_x],
            "delta_given_X_1k": [float(x) for x in delta_x],
            "kstar_int": kstar_int_x,
            "kstar_cont_linear_interp": kstar_cont_x,
            "linear_interp_bracket": bracket_x,
            "p0_given_X_11": float(p0_x[2]),
            "delta_given_X_11": float(delta_x[2]),
            "abs_delta_errors": [float(x) for x in abs_err_x],
            "signed_delta_errors": [
                float(x) for x in (delta_x - x_control_exact["delta"])
            ],
            "max_abs_delta_error": float(np.max(abs_err_x)),
            "mean_abs_delta_error": float(np.mean(abs_err_x)),
        }
    return arch_result, xc_result


def train_group(task: Tuple[int, float, float, Dict[str, Any]]) -> Dict[str, Any]:
    group_index, L, eps, config = task
    t_group0 = time.perf_counter()
    corpus_cfg = config["corpus"]
    gru_cfg = config["gru"]
    tf_cfg = config["transformer"]
    base_seed = int(corpus_cfg["base_seed"])
    stream_seed = base_seed + 100 * int(group_index) + 1
    init_gru_seed = base_seed + 100 * int(group_index) + 2
    offsets_seed = base_seed + 100 * int(group_index) + 3
    init_tf_seed = base_seed + 100 * int(group_index) + 4

    n_pairs = max(
        int(corpus_cfg["min_pairs_per_source"]),
        int(round(float(corpus_cfg["target_tokens"]) / (float(L) + 5.0))),
    )
    t_gen0 = time.perf_counter()
    stream, corpus_meta = generate_interleaved_stream(
        stream_seed, L, eps, n_pairs, int(corpus_cfg["chunk_pairs"])
    )
    gen_seconds = float(time.perf_counter() - t_gen0)
    corpus_meta["generation_seconds"] = gen_seconds
    corpus_meta["construction"] = (
        "i.i.d. Bernoulli(0.5) per trajectory (no alternating periodicity); "
        "X terminal separator; expected 1:1 births; independent geometric stops"
    )
    stream_stats = stream_conditional_stats(stream, kmax=K_MAX)

    # 精确解析值
    exact_p0 = np.asarray(p0_given_1k_exact(K_EVAL, L, eps), dtype=np.float64)
    exact_delta = delta_from_p0(exact_p0)
    exact_delta_stream = np.asarray(stream_stats["empirical_delta_given_1k"], dtype=np.float64)
    exact_p0_stream = np.asarray(stream_stats["empirical_p0_given_1k"], dtype=np.float64)
    kstar_int_exact = kstar_exact_int(L, eps)
    kstar_cont_exact = kstar_cont_exact_analytic(L, eps)

    # 校验 p_exact(k) 在 k=0..6 上严格递增（Delta 单调递增）
    if not np.all(np.diff(exact_delta) > 0.0):
        raise RuntimeError(f"解析 Delta(k) 非严格递增: L={L}, eps={eps}")

    # L=1000 三档 eps 的“错误先喂 X 再喂 1^k”精确对照
    x_control_exact: Dict[str, Any] | None = None
    if float(L) == 1000.0:
        exact_p0_x = np.asarray(
            p0_given_1k_exact(K_EVAL, L, eps, prior_odds=1.0), dtype=np.float64
        )
        exact_delta_x = delta_from_p0(exact_p0_x)
        x_control_exact = {
            "p0": exact_p0_x,
            "delta": exact_delta_x,
            "kstar_int": next(
                (k for k, d in zip(K_EVAL, exact_delta_x) if d >= 0.0), None
            ),
            "kstar_cont": float(kstar_cont_exact_analytic(L, eps, prior_odds=1.0)),
        }

    # 架构 A：纯 NumPy GRU（float32 训练；推理/评估转 float64）
    gru_params = init_params(
        init_gru_seed, hidden_dim=int(gru_cfg["hidden_dim"]), dtype=np.float32
    )
    gru_train_seconds, gru_train_info = train_model_gru(
        gru_params, stream, gru_cfg, offsets_seed, L, eps
    )
    gru_result, gru_xc = _evaluate_architecture(
        gru_params,
        evaluate_prefixes,
        exact_p0,
        exact_delta,
        exact_delta_stream,
        gru_train_info,
        x_control_exact,
    )
    del gru_params
    print(
        f"[worker gi={group_index:02d} L={L:g} eps={eps:g}] GRU done "
        f"{gru_train_seconds:.1f}s (mean|dD|={gru_result['mean_abs_delta_error']:.4f})",
        flush=True,
    )

    # 架构 B：纯 NumPy 1 层因果自注意力 Transformer（同一流、同一窗口偏移种子）
    tf_params = init_params_transformer(
        init_tf_seed,
        d_model=int(tf_cfg["d_model"]),
        d_ff=int(tf_cfg["d_ff"]),
        window=int(tf_cfg["window"]),
        dtype=np.float32,
    )
    tf_train_seconds, tf_train_info = train_model_transformer(
        tf_params, stream, tf_cfg, offsets_seed, L, eps
    )
    tf_result, tf_xc = _evaluate_architecture(
        tf_params,
        evaluate_prefixes_transformer,
        exact_p0,
        exact_delta,
        exact_delta_stream,
        tf_train_info,
        x_control_exact,
    )
    del tf_params
    print(
        f"[worker gi={group_index:02d} L={L:g} eps={eps:g}] Transformer done "
        f"{tf_train_seconds:.1f}s (mean|dD|={tf_result['mean_abs_delta_error']:.4f})",
        flush=True,
    )

    result: Dict[str, Any] = {
        "group_index": int(group_index),
        "L": float(L),
        "eps": float(eps),
        "seeds": {
            "stream": int(stream_seed),
            "init_gru": int(init_gru_seed),
            "init_transformer": int(init_tf_seed),
            "offsets_shared_gru_and_transformer": int(offsets_seed),
        },
        "corpus": {
            **corpus_meta,
            "stream_conditional": stream_stats,
            "max_abs_delta_error_model_vs_stream": {
                "gru": float(gru_result["max_abs_delta_error_vs_stream"]),
                "transformer": float(tf_result["max_abs_delta_error_vs_stream"]),
            },
            "mean_abs_delta_error_model_vs_stream": {
                "gru": float(gru_result["mean_abs_delta_error_vs_stream"]),
                "transformer": float(tf_result["mean_abs_delta_error_vs_stream"]),
            },
        },
        "exact": {
            "k": list(K_EVAL),
            "P_S": {SYMBOLS[i]: float(v) for i, v in enumerate(source_probs(L, eps)[0])},
            "P_F": {SYMBOLS[i]: float(v) for i, v in enumerate(source_probs(L, eps)[1])},
            "prior_odds_F_over_S_k0": float(5.0 / L),
            "growth_factor_a": float(growth_factor_a(L, eps)),
            "odds_R_k": [float(odds_exact(k, L, eps)) for k in K_EVAL],
            "p0_given_1k": [float(x) for x in exact_p0],
            "delta_given_1k": [float(x) for x in exact_delta],
            "kstar_int": int(kstar_int_exact),
            "kstar_cont": float(kstar_cont_exact),
            "p0_given_11": float(exact_p0[2]),
            "delta_given_11": float(exact_delta[2]),
            "delta_k0": float(exact_delta[0]),
            "delta_k6": float(exact_delta[6]),
            "p0_at_0_5_crossing_condition": float((source_probs(L, eps)[0][0] - 0.5) / 0.42),
            "stream_corpus_p0_given_1k": [float(x) for x in exact_p0_stream],
            "stream_corpus_delta_given_1k": [float(x) for x in exact_delta_stream],
        },
        "gru": gru_result,
        "transformer": tf_result,
        "group_timing": {
            "corpus_generation_seconds": gen_seconds,
            "gru_train_seconds": float(gru_train_seconds),
            "transformer_train_seconds": float(tf_train_seconds),
        },
        "group_seconds": float(time.perf_counter() - t_group0),
    }

    if x_control_exact is not None:
        assert gru_xc is not None and tf_xc is not None
        result["x_control"] = {
            "description": "错误地先喂分隔符 X 再喂 1^k；解析先验重置为出生比 F:S = 1:1",
            "prior_odds_F_over_S": 1.0,
            "k": list(K_EVAL),
            "exact_p0_given_X_1k": [float(x) for x in x_control_exact["p0"]],
            "exact_delta_given_X_1k": [float(x) for x in x_control_exact["delta"]],
            "exact_kstar_int": x_control_exact["kstar_int"],
            "exact_kstar_cont_real_root": float(x_control_exact["kstar_cont"]),
            "gru": gru_xc,
            "transformer": tf_xc,
        }
    return result


def _worker_main(argv: List[str]) -> int:
    """
    内部子进程入口：由主进程以独立 Python 子进程方式调用（避免 Windows 沙盒下
    multiprocessing 命名管道权限问题）。argv = [group_index, L, eps, result_json_path]。
    """
    if len(argv) != 4:
        print("worker 参数错误", file=sys.stderr)
        return 2
    group_index = int(argv[0])
    L = float(argv[1])
    eps = float(argv[2])
    result_path = Path(argv[3])
    res = train_group((group_index, L, eps, dict(FINAL_TRAIN_CONFIG)))
    payload = _to_builtin(res)
    bad = _find_nonfinite(payload)
    if bad:
        raise ValueError(f"worker 结果含非有限数值: {bad[:10]}")
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False)
    return 0


# ---------------------------------------------------------------------------
# 五、JSON 安全转换与校验
# ---------------------------------------------------------------------------
def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_builtin(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"JSON 中出现非有限浮点数: {obj}")
        return obj
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    raise TypeError(f"JSON 不支持的数值类型: {type(obj)}")


def _find_nonfinite(obj: Any, path: str = "root") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_find_nonfinite(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    return bad


# ---------------------------------------------------------------------------
# 六、高清绘图（2x3，300 dpi）
# ---------------------------------------------------------------------------
def make_plot(results: Dict[str, Any], png_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["legend.fontsize"] = 9.5
    plt.rcParams["xtick.labelsize"] = 10.5
    plt.rcParams["ytick.labelsize"] = 10.5

    groups = results["groups"]
    by_key = {(float(g["L"]), float(g["eps"])): g for g in groups}
    eps_colors = {0.01: "#1f77b4", 0.05: "#d62728", 0.15: "#2ca02c"}
    eps_markers_gru = {0.01: "o", 0.05: "s", 0.15: "^"}
    l_colors = {10: "#0072B2", 50: "#E69F00", 200: "#009E73", 1000: "#CC79A7"}
    l_markers_gru = {10: "o", 50: "s", 200: "^", 1000: "D"}

    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), layout="constrained")
    fig.suptitle(
        "沙盒 A 1.1：信息论前缀反转标度律 —— 精确解析 vs NumPy GRU vs 1 层因果 Transformer（同语料）",
        fontsize=16.5,
        fontweight="bold",
    )

    x_grid = np.log10(np.asarray(L_GRID, dtype=np.float64))
    L_dense = np.logspace(math.log10(10.0), math.log10(1000.0), 4000)
    x_dense = np.log10(L_dense)

    # (1,1) 整数翻转阈值标度图
    ax = axes[0, 0]
    for eps in EPS_GRID:
        kc_dense = kstar_cont_exact_vec(L_dense, eps)
        kstar_dense = np.ceil(kc_dense - 1e-12)
        ax.step(
            x_dense,
            kstar_dense,
            where="post",
            color=eps_colors[eps],
            lw=2.0,
            alpha=0.85,
            zorder=2,
        )
        y_gru = [by_key[(float(L), float(eps))]["gru"]["kstar_int"] for L in L_GRID]
        y_tf = [by_key[(float(L), float(eps))]["transformer"]["kstar_int"] for L in L_GRID]
        if any(v is None for v in y_gru):
            raise RuntimeError("(1,1) 绘图时存在 None 的 GRU 整数阈值")
        if any(v is None for v in y_tf):
            raise RuntimeError("(1,1) 绘图时存在 None 的 Transformer 整数阈值")
        ax.plot(
            x_grid,
            y_gru,
            linestyle="none",
            marker=eps_markers_gru[eps],
            markersize=8.5,
            markerfacecolor=eps_colors[eps],
            markeredgecolor="white",
            markeredgewidth=1.1,
            zorder=5,
        )
        ax.plot(
            x_grid,
            y_tf,
            linestyle="none",
            marker="D",
            markersize=11.5,
            markerfacecolor="none",
            markeredgecolor=eps_colors[eps],
            markeredgewidth=1.7,
            zorder=6,
        )
    handles_11 = [
        Line2D(
            [0],
            [0],
            color=eps_colors[eps],
            lw=2.4,
            label=f"ε={eps:g}",
        )
        for eps in EPS_GRID
    ]
    handles_11.extend(
        [
            Line2D([0], [0], color="#333333", lw=2.0, label="阶梯/实线 = 解析"),
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="o",
                markersize=8.0,
                markerfacecolor="#333333",
                markeredgecolor="white",
                markeredgewidth=1.0,
                label="实心标记 = GRU",
            ),
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="D",
                markersize=9.0,
                markerfacecolor="none",
                markeredgecolor="#333333",
                markeredgewidth=1.7,
                label="空心菱形 = Transformer",
            ),
        ]
    )
    ax.set_xticks(x_grid)
    ax.set_xticklabels([str(L) for L in L_GRID])
    ax.set_xlabel(r"$\log_{10} L$（刻度标注 $L$）")
    ax.set_ylabel(r"整数翻转阈值 $k^*(L)$")
    ax.set_title("(1) 整数翻转阈值标度图")
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.set_ylim(0.5, 6.2)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.legend(
        handles=handles_11,
        loc="upper left",
        ncol=2,
        framealpha=0.93,
        fontsize=8.4,
        columnspacing=1.0,
        handlelength=1.8,
    )

    # (1,2) 连续翻转阈值标度图
    ax = axes[0, 1]
    kc_max_plot = 0.0
    for eps in EPS_GRID:
        kc_dense = kstar_cont_exact_vec(L_dense, eps)
        kc_max_plot = max(kc_max_plot, float(np.max(kc_dense)))
        ax.plot(x_dense, kc_dense, color=eps_colors[eps], lw=2.4, zorder=2)
        y_gru = []
        y_tf = []
        for L in L_GRID:
            g = by_key[(float(L), float(eps))]
            v_gru = g["gru"]["kstar_cont_linear_interp"]
            v_tf = g["transformer"]["kstar_cont_linear_interp"]
            if v_gru is None:
                raise RuntimeError("(1,2) 绘图时存在 None 的 GRU 连续阈值")
            if v_tf is None:
                raise RuntimeError("(1,2) 绘图时存在 None 的 Transformer 连续阈值")
            y_gru.append(v_gru)
            y_tf.append(v_tf)
            kc_max_plot = max(kc_max_plot, float(v_gru), float(v_tf))
        ax.plot(
            x_grid,
            y_gru,
            linestyle="none",
            marker=eps_markers_gru[eps],
            markersize=8.5,
            markerfacecolor=eps_colors[eps],
            markeredgecolor="white",
            markeredgewidth=1.1,
            zorder=5,
        )
        ax.plot(
            x_grid,
            y_tf,
            linestyle="none",
            marker="D",
            markersize=11.5,
            markerfacecolor="none",
            markeredgecolor=eps_colors[eps],
            markeredgewidth=1.7,
            zorder=6,
        )
    handles_12 = [
        Line2D(
            [0],
            [0],
            color=eps_colors[eps],
            lw=2.4,
            label=f"ε={eps:g}",
        )
        for eps in EPS_GRID
    ]
    handles_12.extend(
        [
            Line2D([0], [0], color="#333333", lw=2.0, label="实线 = 解析连续"),
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="o",
                markersize=8.0,
                markerfacecolor="#333333",
                markeredgecolor="white",
                markeredgewidth=1.0,
                label="实心标记 = GRU 线性插值",
            ),
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="D",
                markersize=9.0,
                markerfacecolor="none",
                markeredgecolor="#333333",
                markeredgewidth=1.7,
                label="空心菱形 = Transformer 插值",
            ),
        ]
    )
    ax.set_xticks(x_grid)
    ax.set_xticklabels([str(L) for L in L_GRID])
    ax.set_xlabel(r"$\log_{10} L$（刻度标注 $L$）")
    ax.set_ylabel(r"连续翻转阈值 $k^*_{\mathrm{cont}}(L)$")
    ax.set_title(r"(2) 连续翻转阈值标度图：$\Theta(\log L)$")
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.set_ylim(0.0, max(4.8, kc_max_plot + 1.55))
    ax.legend(
        handles=handles_12,
        loc="upper left",
        ncol=2,
        framealpha=0.93,
        fontsize=8.4,
        columnspacing=1.0,
        handlelength=1.8,
    )

    # (1,3) 流式先验防坑验证图（L=1000, eps=0.05）
    ax = axes[0, 2]
    L_v, eps_v = 1000.0, 0.05
    g_x = by_key[(L_v, eps_v)]
    blue, orange = "#1f77b4", "#d95f02"
    k_dense = np.linspace(0.0, 6.0, 400)
    delta_bare_dense = np.asarray(delta_exact(k_dense, L_v, eps_v, prior_odds=5.0 / L_v))
    delta_x_dense = np.asarray(delta_exact(k_dense, L_v, eps_v, prior_odds=1.0))
    ax.plot(
        k_dense,
        delta_bare_dense,
        color=blue,
        lw=2.5,
        label=r"解析：裸前缀 $1^k$（先验 $F:S=5/L=0.005$）",
        zorder=2,
    )
    ax.plot(
        k_dense,
        delta_x_dense,
        color=orange,
        lw=2.5,
        label=r"解析：$X+1^k$（先验重置 $F:S=1:1$）",
        zorder=2,
    )
    ax.plot(
        K_EVAL,
        g_x["gru"]["delta_given_1k"],
        linestyle="none",
        marker="o",
        markersize=8.5,
        markerfacecolor=blue,
        markeredgecolor="white",
        markeredgewidth=1.1,
        label=r"GRU：裸前缀 $1^k$",
        zorder=5,
    )
    ax.plot(
        K_EVAL,
        g_x["transformer"]["delta_given_1k"],
        linestyle="none",
        marker="D",
        markersize=11.0,
        markerfacecolor="none",
        markeredgecolor=blue,
        markeredgewidth=1.7,
        label=r"Transformer：裸前缀 $1^k$",
        zorder=6,
    )
    ax.plot(
        K_EVAL,
        g_x["x_control"]["gru"]["delta_given_X_1k"],
        linestyle="none",
        marker="s",
        markersize=8.5,
        markerfacecolor=orange,
        markeredgecolor="white",
        markeredgewidth=1.1,
        label=r"GRU：$X+1^k$",
        zorder=5,
    )
    ax.plot(
        K_EVAL,
        g_x["x_control"]["transformer"]["delta_given_X_1k"],
        linestyle="none",
        marker="D",
        markersize=11.0,
        markerfacecolor="none",
        markeredgecolor=orange,
        markeredgewidth=1.7,
        label=r"Transformer：$X+1^k$",
        zorder=6,
    )
    ax.axhline(0.0, color="black", linestyle="--", lw=1.4, label=r"$\Delta=0$ 翻转线", zorder=1)
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-4.0, 3.55)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticks(K_EVAL)
    ax.set_xlabel(r"前缀长度 $k$（$1^k$ 中 1 的个数）")
    ax.set_ylabel(r"连续对数似然比 $\Delta(k)$")
    ax.set_title(r"(3) 流式先验防坑验证（$L=1000,\ \varepsilon=0.05$）")
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.legend(
        loc="lower right",
        ncol=2,
        framealpha=0.94,
        fontsize=7.6,
        columnspacing=0.9,
        handlelength=1.8,
    )
    gru_k = g_x["gru"]["kstar_int"]
    tf_k = g_x["transformer"]["kstar_int"]
    gru_kc = g_x["gru"]["kstar_cont_linear_interp"]
    tf_kc = g_x["transformer"]["kstar_cont_linear_interp"]
    gru_xc = g_x["x_control"]["gru"]
    tf_xc = g_x["x_control"]["transformer"]
    note_lines = [
        f"解析：裸前缀 $k^*={g_x['exact']['kstar_int']}$，"
        f"$k^*_{{\\mathrm{{cont}}}}={g_x['exact']['kstar_cont']:.3f}$；"
        f"$X+1^k$：$k^*={g_x['x_control']['exact_kstar_int']}$，"
        f"$k^*_{{\\mathrm{{cont}}}}={g_x['x_control']['exact_kstar_cont_real_root']:.3f}$",
        f"GRU：裸 $k^*={gru_k}$，kc={gru_kc:.3f}；$X+1^k$：$k^*={gru_xc['kstar_int']}$，kc={gru_xc['kstar_cont_linear_interp']:.3f}",
        f"Transformer：裸 $k^*={tf_k}$，kc={tf_kc:.3f}；$X+1^k$：$k^*={tf_xc['kstar_int']}$，kc={tf_xc['kstar_cont_linear_interp']:.3f}",
        f"先验因子 $5/L={5.0 / L_v:.3f}\\to 1$（喂 $X$ 后重置为出生比 $F:S=1:1$）",
    ]
    ax.text(
        0.02,
        0.98,
        "\n".join(note_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.9),
    )

    # (2,1)-(2,3) 连续对数似然比 Delta(k,L) 对照图
    k_eval_arr = np.asarray(K_EVAL, dtype=np.float64)
    for j, eps in enumerate(EPS_GRID):
        ax = axes[1, j]
        k_line = np.linspace(0.0, 6.0, 300)
        panel_deltas: List[float] = []
        for L in L_GRID:
            color = l_colors[L]
            delta_line = np.asarray(delta_exact(k_line, L, eps))
            panel_deltas.extend(delta_line.tolist())
            ax.plot(k_line, delta_line, color=color, lw=2.0, alpha=0.92, zorder=2)
            g = by_key[(float(L), float(eps))]
            panel_deltas.extend(g["gru"]["delta_given_1k"])
            panel_deltas.extend(g["transformer"]["delta_given_1k"])
            ax.plot(
                k_eval_arr,
                g["gru"]["delta_given_1k"],
                linestyle="none",
                marker=l_markers_gru[L],
                markersize=8.0,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=1.0,
                zorder=5,
            )
            ax.plot(
                k_eval_arr,
                g["transformer"]["delta_given_1k"],
                linestyle="none",
                marker="D",
                markersize=10.5,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.7,
                zorder=6,
            )
        ax.axhline(0.0, color="black", linestyle="--", lw=1.5, zorder=1, label=r"$\Delta=0$ 翻转线")
        handles = [
            Line2D(
                [0],
                [0],
                color=l_colors[L],
                lw=2.0,
                marker=l_markers_gru[L],
                markersize=7.0,
                markerfacecolor=l_colors[L],
                markeredgecolor="white",
                label=f"$L={L}$（线/实心=解析/GRU）",
            )
            for L in L_GRID
        ]
        handles.append(
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="D",
                markersize=8.0,
                markerfacecolor="none",
                markeredgecolor="#444444",
                markeredgewidth=1.7,
                label="Transformer（空心菱形，颜色同 L）",
            )
        )
        handles.append(
            Line2D([0], [0], color="black", lw=1.5, linestyle="--", label=r"$\Delta=0$ 翻转线")
        )
        dmin, dmax = min(panel_deltas), max(panel_deltas)
        ax.set_ylim(dmin - 2.05, dmax + 0.35)
        ax.set_xticks(K_EVAL)
        ax.set_xlim(-0.2, 6.2)
        ax.set_xlabel(r"裸前缀长度 $k$（前缀 $1^k$）")
        if j == 0:
            ax.set_ylabel(r"连续对数似然比 $\Delta(k,L)=\ln\frac{1-p(0\mid 1^k)}{p(0\mid 1^k)}$")
        ax.set_title(f"({4 + j}) Δ(k,L) 对照：ε={eps:g}")
        ax.grid(True, alpha=0.28, linestyle=":")
        ax.legend(
            handles=handles,
            loc="lower right",
            ncol=2,
            framealpha=0.94,
            fontsize=8.0,
            columnspacing=0.9,
            handlelength=1.8,
        )

    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 七、主流程、汇总表与输出
# ---------------------------------------------------------------------------
def print_summary(results: Dict[str, Any]) -> None:
    line = "=" * 150
    print("\n" + line)
    print("沙盒 A 1.1：信息论前缀反转标度律 —— 双架构（GRU vs Causal Transformer）汇总")
    print(line)
    gc = results["gradient_check"]
    print(
        f"[双架构梯度自检] dtype=float64, central diff h={gc['finite_diff_step']:g}, "
        f"tol={gc['tolerance']:.0e}, 双架构均通过={gc['passed']}, "
        f"max_rel_error={gc['max_rel_error']:.3e}"
    )
    for arm_name, arm_key in (("GRU", "gru"), ("Causal Transformer", "causal_transformer")):
        agc = gc[arm_key]
        print(
            f"  - {arm_name}: scalar params={agc['num_scalar_params']}, "
            f"max_rel_error={agc['max_rel_error']:.3e} (<{agc['tolerance']:.0e}: {agc['passed']}), "
            f"max_abs={agc['max_abs_error']:.3e}, 耗时 {agc['wall_seconds']:.2f}s"
        )
        for case in agc["cases"]:
            print(
                f"      {case['case']}: T={case['seq_len']}, B={case['batch_size']}, "
                f"loss={case['loss']:.6f}, max_rel={case['max_rel_error']:.3e}, "
                f"frob_rel={case['frobenius_rel_error']:.3e}"
            )

    print("\n[语料统计：每条轨迹独立 50/50 Bernoulli 抽源，无交替周期]")
    header_corpus = (
        f"{'L':>5} {'eps':>5} {'S_cycles':>9} {'F_cycles':>9} {'birth S:F':>10} "
        f"{'S_tokens':>10} {'F_tokens':>9} {'token F:S':>10} {'expected 5/L':>12} {'total_tokens':>12}"
    )
    print(header_corpus)
    print("-" * len(header_corpus))
    for g in results["groups"]:
        c = g["corpus"]
        print(
            f"{g['L']:5.0f} {g['eps']:5.2f} {c['n_S_cycles']:9d} {c['n_F_cycles']:9d} "
            f"{c['empirical_birth_ratio_S_to_F']:10.5f} {c['total_S_tokens']:10d} "
            f"{c['total_F_tokens']:9d} {c['empirical_stream_token_ratio_F_to_S']:10.6f} "
            f"{c['expected_stream_token_ratio_F_to_S_infinite']:12.6f} {c['total_tokens']:12d}"
        )

    print("\n[12 组双架构完整对比：精确解析 vs NumPy GRU vs 1 层因果 Transformer（裸前缀 1^k, k=0..6）]")
    print(
        "  说明：k* 整数翻转阈值；kc 连续翻转阈值(线性插值)；max/mean 为 |Δ_model-Δ_exact| 最大/均值；"
        "k6 为 k=6 处误差；str 为对有限语料经验条件分布的最大误差；TF=Causal Transformer。"
    )
    header = (
        f"{'L':>5} {'eps':>5} {'k*ex':>5} {'k*GRU':>5} {'k*TF':>5} "
        f"{'kc_ex':>8} {'kc_GRU':>8} {'kc_TF':>8} "
        f"{'maxG':>7} {'maxT':>7} {'meanG':>7} {'meanT':>7} "
        f"{'k6G':>7} {'k6T':>7} {'strG':>7} {'strT':>7} {'tokens':>9}"
    )
    print(header)
    print("-" * len(header))
    for g in results["groups"]:
        ex = g["exact"]
        gr = g["gru"]
        tf = g["transformer"]
        k_g = f"{gr['kstar_int']:5d}" if gr["kstar_int"] is not None else " None"
        k_t = f"{tf['kstar_int']:5d}" if tf["kstar_int"] is not None else " None"
        kc_g = gr["kstar_cont_linear_interp"]
        kc_t = tf["kstar_cont_linear_interp"]
        print(
            f"{g['L']:5.0f} {g['eps']:5.2f} {ex['kstar_int']:5d} {k_g} {k_t} "
            f"{ex['kstar_cont']:8.4f} "
            f"{(kc_g if kc_g is not None else float('nan')):8.4f} "
            f"{(kc_t if kc_t is not None else float('nan')):8.4f} "
            f"{gr['max_abs_delta_error']:7.4f} {tf['max_abs_delta_error']:7.4f} "
            f"{gr['mean_abs_delta_error']:7.4f} {tf['mean_abs_delta_error']:7.4f} "
            f"{gr['abs_delta_errors'][6]:7.4f} {tf['abs_delta_errors'][6]:7.4f} "
            f"{gr['max_abs_delta_error_vs_stream']:7.4f} "
            f"{tf['max_abs_delta_error_vs_stream']:7.4f} "
            f"{g['corpus']['total_tokens']:9d}"
        )

    print("\n[刀锋边界对照：L=1000, eps=0.05, k=2（裸前缀 '11'）]")
    g_key = next(g for g in results["groups"] if g["L"] == 1000.0 and abs(g["eps"] - 0.05) < 1e-12)
    p_exact = g_key["exact"]["p0_given_11"]
    p_corpus = g_key["corpus"]["stream_conditional"]["empirical_p0_given_1k"][2]
    print(f"  p_exact(0|11) 精确     = {p_exact:.8f}")
    print(f"  p_stream(0|11) 语料经验 = {p_corpus:.8f}")
    print(f"  p_theory 对照值 0.506  = 0.50600000")
    for arm_name, arm_key in (("GRU", "gru"), ("Causal Transformer", "transformer")):
        arm = g_key[arm_key]
        p_arm = arm["p0_given_11"]
        print(
            f"  {arm_name:<18} p(0|11)={p_arm:.8f}, 相对精确={p_arm - p_exact:+.8f}, "
            f"相对0.506={p_arm - 0.506:+.8f}, Δ(2)={arm['delta_given_11']:+.6f}, "
            f"k*={arm['kstar_int']}, kc={arm['kstar_cont_linear_interp']:.6f}, "
            f"max|Δerr|={arm['max_abs_delta_error']:.6f}, mean|Δerr|={arm['mean_abs_delta_error']:.6f}"
        )
    print(
        f"  解析精确：Δ(2)={g_key['exact']['delta_given_11']:+.6f}, "
        f"k*={g_key['exact']['kstar_int']}, "
        f"kc_exact={g_key['exact']['kstar_cont']:.6f}, "
        f"5/L={g_key['exact']['prior_odds_F_over_S_k0']:.6f}"
    )

    print("\n[L=1000 先验防坑对照：裸前缀 1^k vs 错误先喂 X+1^k（解析 / GRU / Transformer）]")
    header_x = (
        f"{'eps':>5} {'k':>2} {'Dbare_ex':>10} {'Dbare_G':>9} {'Dbare_TF':>9} "
        f"{'DX_ex':>9} {'DX_G':>9} {'DX_TF':>9} "
        f"{'p0bare_G':>10} {'p0bare_TF':>10} {'p0X_G':>9} {'p0X_TF':>9}"
    )
    print(header_x)
    print("-" * len(header_x))
    for g in results["groups"]:
        if g["L"] != 1000.0 or "x_control" not in g:
            continue
        xc = g["x_control"]
        for k in (0, 1, 2, 3):
            print(
                f"{g['eps']:5.2f} {k:2d} "
                f"{g['exact']['delta_given_1k'][k]:10.5f} "
                f"{g['gru']['delta_given_1k'][k]:9.5f} "
                f"{g['transformer']['delta_given_1k'][k]:9.5f} "
                f"{xc['exact_delta_given_X_1k'][k]:9.5f} "
                f"{xc['gru']['delta_given_X_1k'][k]:9.5f} "
                f"{xc['transformer']['delta_given_X_1k'][k]:9.5f} "
                f"{g['gru']['p0_given_1k'][k]:10.6f} "
                f"{g['transformer']['p0_given_1k'][k]:10.6f} "
                f"{xc['gru']['p0_given_X_1k'][k]:9.6f} "
                f"{xc['transformer']['p0_given_X_1k'][k]:9.6f}"
            )
    for g in results["groups"]:
        if g["L"] != 1000.0 or "x_control" not in g:
            continue
        xc = g["x_control"]
        print(
            f"  eps={g['eps']:.2f} 阈值：裸 k* 解析/GRU/TF="
            f"{g['exact']['kstar_int']}/{g['gru']['kstar_int']}/{g['transformer']['kstar_int']}，"
            f"kc={g['exact']['kstar_cont']:.4f}/{g['gru']['kstar_cont_linear_interp']:.4f}/"
            f"{g['transformer']['kstar_cont_linear_interp']:.4f}；"
            f"X+1^k k* 解析/GRU/TF={xc['exact_kstar_int']}/"
            f"{xc['gru']['kstar_int']}/{xc['transformer']['kstar_int']}，"
            f"kc={xc['exact_kstar_cont_real_root']:.4f}/"
            f"{xc['gru']['kstar_cont_linear_interp']:.4f}/"
            f"{xc['transformer']['kstar_cont_linear_interp']:.4f}"
        )

    print("\n[全局摘要]")
    hl = results["highlights"]
    for arm_name, arm_key in (("GRU", "gru"), ("Causal Transformer", "transformer")):
        ah = hl["architectures"][arm_key]
        w = ah["worst_group_and_k"]
        print(
            f"  {arm_name:<18}: 全局 max|Δerr|={ah['overall_max_abs_delta_error']:.6f}, "
            f"全局 mean|Δerr|={ah['overall_mean_abs_delta_error']:.6f}, "
            f"整数阈值一致={ah['n_groups_kstar_int_match']}/{hl['n_groups']}, "
            f"最大误差点 L={w['L']:.0f}, eps={w['eps']:.2f}, k={w['k']}, "
            f"|Δerr|={w['abs_error']:.6f} "
            f"(Δ_model={w['delta_model']:.6f}, Δ_exact={w['delta_exact']:.6f})"
        )
    print(
        f"  双架构梯度自检通过={hl['gradient_check_passed']}；"
        f"max_rel_error GRU={results['gradient_check']['gru']['max_rel_error']:.3e}, "
        f"Transformer={results['gradient_check']['causal_transformer']['max_rel_error']:.3e}"
    )
    print(f"  输出 PNG : {PNG_PATH}")
    print(f"  输出 JSON: {JSON_PATH}")
    if results.get("anomaly_notes"):
        print("\n[需要如实说明的异常/数值现象]")
        for note in results["anomaly_notes"]:
            print(f"  - {note}")
    print(line)


def _png_dimensions(path: Path) -> Tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("PNG 文件头异常")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_program = time.perf_counter()
    line = "=" * 150
    print(line)
    print("启动沙盒 A 1.1：信息论前缀反转标度律（跨架构普适性：GRU + 1 层因果 Transformer）")
    print(f"工作目录: {ROOT_DIR}")
    print(f"Python {platform.python_version()} | NumPy {np.__version__}")
    corpus_cfg = FINAL_TRAIN_CONFIG["corpus"]
    gru_cfg = FINAL_TRAIN_CONFIG["gru"]
    tf_cfg = FINAL_TRAIN_CONFIG["transformer"]
    print(
        f"语料配置: 独立 Bernoulli(0.5) 抽源；target_tokens={corpus_cfg['target_tokens']}, "
        f"min_pairs_per_source={corpus_cfg['min_pairs_per_source']}, "
        f"chunk_pairs={corpus_cfg['chunk_pairs']}, base_seed={corpus_cfg['base_seed']}"
    )
    print(
        f"GRU 配置: steps={gru_cfg['steps']}, batch={gru_cfg['batch_size']}, "
        f"W={gru_cfg['window']}, H={gru_cfg['hidden_dim']}, "
        f"lr={gru_cfg['lr_max']}->{gru_cfg['lr_min']}, "
        f"warmup={gru_cfg['warmup_steps']}, clip={gru_cfg['grad_clip']}"
    )
    print(
        f"Transformer 配置: layers={tf_cfg['n_layers']}, D={tf_cfg['d_model']}, "
        f"heads={tf_cfg['n_heads']}, d_ff={tf_cfg['d_ff']}, norm={tf_cfg['norm']}, "
        f"act={tf_cfg['activation']}, steps={tf_cfg['steps']}, batch={tf_cfg['batch_size']}, "
        f"lr={tf_cfg['lr_max']}->{tf_cfg['lr_min']}, "
        f"warmup={tf_cfg['warmup_steps']}, clip={tf_cfg['grad_clip']}"
    )
    print(line)

    # 1) 启动全网格前：有限差分梯度检验（先于任何训练）
    t0 = time.perf_counter()
    gc_gru = finite_difference_gradient_check()
    gc_gru["architecture"] = "gru"
    gc_gru["wall_seconds"] = float(time.perf_counter() - t0)
    t0 = time.perf_counter()
    gc_tf = finite_difference_gradient_check_transformer()
    gc_tf["wall_seconds"] = float(time.perf_counter() - t0)
    grad_check: Dict[str, Any] = {
        "gru": gc_gru,
        "causal_transformer": gc_tf,
        "passed": bool(gc_gru["passed"] and gc_tf["passed"]),
        "max_rel_error": float(max(gc_gru["max_rel_error"], gc_tf["max_rel_error"])),
        "tolerance": float(GRAD_CHECK_TOL),
        "finite_diff_scheme": "central_difference",
        "finite_diff_step": float(GRAD_CHECK_STEP),
        "dtype": "float64",
        "wall_seconds": float(gc_gru["wall_seconds"] + gc_tf["wall_seconds"]),
    }
    print(
        f"\n[双架构梯度检验] 全部通过={grad_check['passed']} | "
        f"GRU max_rel={gc_gru['max_rel_error']:.3e} ({gc_gru['num_scalar_params']} 参数, "
        f"{gc_gru['wall_seconds']:.2f}s) | Transformer max_rel={gc_tf['max_rel_error']:.3e} "
        f"({gc_tf['num_scalar_params']} 参数, {gc_tf['wall_seconds']:.2f}s) | "
        f"tol<{GRAD_CHECK_TOL:.0e}"
    )
    if not grad_check["passed"]:
        raise RuntimeError(
            f"有限差分梯度检验未通过: GRU={gc_gru['max_rel_error']:.3e}, "
            f"Transformer={gc_tf['max_rel_error']:.3e}, tol={GRAD_CHECK_TOL:.0e}"
        )

    # 2) 全网格训练与评估（独立子进程并行；每组种子独立确定，结果与调度无关）
    tasks: List[Tuple[int, float, float, Dict[str, Any]]] = []
    idx = 0
    for L in L_GRID:
        for eps in EPS_GRID:
            tasks.append((idx, float(L), float(eps), dict(FINAL_TRAIN_CONFIG)))
            idx += 1
    max_workers = min(len(tasks), max(1, int(os.cpu_count() or 1)))
    print(
        f"\n[全网格] 共 {len(tasks)} 组，每组子进程内依次训练 GRU 与 Transformer"
        f"（同一份流式语料、同一批窗口偏移；每组单线程 BLAS）"
        f" max_workers={max_workers} ...",
        flush=True,
    )
    t_train_all = time.perf_counter()
    group_results: List[Dict[str, Any]] = []
    # Windows 受限环境下 multiprocessing 的命名管道可能被拒绝，因此用独立 Python 子进程 +
    # 临时目录中的结果分片通信；临时目录在所有子进程结束后无条件删除，最终只留下脚本/PNG/JSON。
    temp_dir = OUTPUT_DIR / f"_sandbox_a_workers_{os.getpid()}"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=False)
    workers: List[Dict[str, Any]] = []
    script_path = str(Path(__file__).resolve())
    try:
        for gi, Lv, ev, _cfg in tasks:
            frag_path = temp_dir / f"group_{gi:02d}.json"
            log_path = temp_dir / f"group_{gi:02d}.log"
            log_handle = log_path.open("wb")
            cmd = [
                sys.executable,
                script_path,
                "--worker",
                str(gi),
                repr(float(Lv)),
                repr(float(ev)),
                str(frag_path),
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                cwd=str(ROOT_DIR),
                close_fds=True,
            )
            workers.append(
                {
                    "gi": gi,
                    "L": Lv,
                    "eps": ev,
                    "frag": frag_path,
                    "log": log_path,
                    "handle": log_handle,
                    "proc": proc,
                }
            )
        pending = list(workers)
        while pending:
            for info in list(pending):
                rc = info["proc"].poll()
                if rc is None:
                    continue
                info["handle"].close()
                if rc != 0:
                    log_text = (
                        info["log"].read_text(encoding="utf-8", errors="replace")
                        if info["log"].exists()
                        else ""
                    )
                    raise RuntimeError(
                        f"worker 失败: group={info['gi']}, L={info['L']}, eps={info['eps']}, "
                        f"exit_code={rc}\n{log_text[-4000:]}"
                    )
                with info["frag"].open("r", encoding="utf-8") as f:
                    res = json.load(f)
                group_results.append(res)
                gr = res["gru"]
                tf = res["transformer"]
                c_meta = res["corpus"]
                print(
                    f"  [完成 {len(group_results):2d}/{len(tasks)}] L={info['L']:4.0f}, eps={info['eps']:.2f} | "
                    f"k* ex/G/TF={res['exact']['kstar_int']}/{gr['kstar_int']}/{tf['kstar_int']} | "
                    f"kc ex/G/TF={res['exact']['kstar_cont']:.4f}/"
                    f"{gr['kstar_cont_linear_interp']:.4f}/{tf['kstar_cont_linear_interp']:.4f} | "
                    f"max|Δerr| G={gr['max_abs_delta_error']:.4f} TF={tf['max_abs_delta_error']:.4f} | "
                    f"训练 G={gr['training']['train_seconds']:.1f}s TF={tf['training']['train_seconds']:.1f}s | "
                    f"语料 {c_meta['total_tokens']} tokens (S/F={c_meta['n_S_cycles']}/{c_meta['n_F_cycles']}, "
                    f"F:S={c_meta['empirical_stream_token_ratio_F_to_S']:.5f})",
                    flush=True,
                )
                pending.remove(info)
            if pending:
                time.sleep(0.5)
    finally:
        for info in workers:
            try:
                if info["handle"] is not None and not info["handle"].closed:
                    info["handle"].close()
            except Exception:
                pass
            proc = info["proc"]
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        shutil.rmtree(temp_dir, ignore_errors=True)
    group_results.sort(key=lambda g: g["group_index"])
    train_wall_seconds = float(time.perf_counter() - t_train_all)
    if temp_dir.exists():
        raise RuntimeError(f"临时 worker 目录未清理: {temp_dir}")

    # 3) 全局亮点、异常与说明
    key_g = next(g for g in group_results if g["L"] == 1000.0 and abs(g["eps"] - 0.05) < 1e-12)
    x_g = key_g["x_control"]

    corpus_tokens_by_L = {
        str(L): sorted({g["corpus"]["total_tokens"] for g in group_results if g["L"] == float(L)})
        for L in L_GRID
    }
    corpus_cycles_by_L = {
        str(L): [
            {
                "eps": float(g["eps"]),
                "n_S_cycles": int(g["corpus"]["n_S_cycles"]),
                "n_F_cycles": int(g["corpus"]["n_F_cycles"]),
                "empirical_stream_token_ratio_F_to_S": float(
                    g["corpus"]["empirical_stream_token_ratio_F_to_S"]
                ),
                "actual_tokens": int(g["corpus"]["total_tokens"]),
            }
            for g in group_results
            if g["L"] == float(L)
        ]
        for L in L_GRID
    }

    arch_highlights: Dict[str, Any] = {}
    for arm_key in ("gru", "transformer"):
        abs_flat = [float(x) for g in group_results for x in g[arm_key]["abs_delta_errors"]]
        n_match = sum(
            1
            for g in group_results
            if g[arm_key]["kstar_int"] is not None
            and g[arm_key]["kstar_int"] == g["exact"]["kstar_int"]
        )
        worst_g = max(group_results, key=lambda g: g[arm_key]["max_abs_delta_error"])
        worst_k = int(np.argmax(worst_g[arm_key]["abs_delta_errors"]))
        kstar_mismatches = [
            {
                "L": float(g["L"]),
                "eps": float(g["eps"]),
                "kstar_exact": int(g["exact"]["kstar_int"]),
                "kstar_model": g[arm_key]["kstar_int"],
                "delta_exact_k0_to_k6": [float(x) for x in g["exact"]["delta_given_1k"]],
                "delta_model_k0_to_k6": [float(x) for x in g[arm_key]["delta_given_1k"]],
            }
            for g in group_results
            if g[arm_key]["kstar_int"] != g["exact"]["kstar_int"]
        ]
        arch_highlights[arm_key] = {
            "overall_max_abs_delta_error": float(max(abs_flat)),
            "overall_mean_abs_delta_error": float(np.mean(abs_flat)),
            "overall_max_abs_delta_error_vs_stream": float(
                max(g["corpus"]["max_abs_delta_error_model_vs_stream"][arm_key] for g in group_results)
            ),
            "n_groups_kstar_int_match": int(n_match),
            "kstar_int_mismatches": kstar_mismatches,
            "worst_group_and_k": {
                "L": float(worst_g["L"]),
                "eps": float(worst_g["eps"]),
                "k": worst_k,
                "delta_model": float(worst_g[arm_key]["delta_given_1k"][worst_k]),
                "delta_exact": float(worst_g["exact"]["delta_given_1k"][worst_k]),
                "abs_error": float(worst_g[arm_key]["abs_delta_errors"][worst_k]),
            },
            "L1000_eps005_k2_p0_model": float(key_g[arm_key]["p0_given_11"]),
            "L1000_eps005_k2_p0_minus_exact": float(
                key_g[arm_key]["p0_given_11"] - key_g["exact"]["p0_given_11"]
            ),
            "L1000_eps005_k2_p0_minus_reference_0.506": float(
                key_g[arm_key]["p0_given_11"] - 0.506
            ),
            "L1000_eps005_k2_delta_model": float(key_g[arm_key]["delta_given_11"]),
            "L1000_eps005_kstar_int_model": key_g[arm_key]["kstar_int"],
            "L1000_eps005_kstar_cont_model": key_g[arm_key]["kstar_cont_linear_interp"],
            "L1000_eps005_x_control_k2_delta_X_model": float(
                x_g[arm_key]["delta_given_X_1k"][2]
            ),
            "L1000_eps005_x_control_k2_delta_bare_model": float(
                key_g[arm_key]["delta_given_1k"][2]
            ),
            "L1000_eps005_x_control_k2_delta_error_vs_exact": float(
                x_g[arm_key]["delta_given_X_1k"][2] - x_g["exact_delta_given_X_1k"][2]
            ),
            "L1000_eps005_x_control_k0_separation_model": float(
                x_g[arm_key]["delta_given_X_1k"][0] - key_g[arm_key]["delta_given_1k"][0]
            ),
            "L1000_eps005_x_max_abs_delta_error": float(x_g[arm_key]["max_abs_delta_error"]),
        }

    anomaly_notes: List[str] = [
        "参数 r=0.90 与 F 源概率自洽：r = P_F(1)/(1-h_F) = 0.72/0.80 = 0.90；流式赔率公式 R(k,L)=5/L*(0.72/((1-1/L)eps))^k 中不单独出现 r。",
        "语料规模实况与 1.0 相同取舍：为满足“L=1000 时每源也有数千条以上完整轨迹”，每源期望轨迹数下限设为 12000，随机抽源后 L=1000 实际 S 轨迹约 1.2 万条、总 token 约 1.2e7；L=200 约 2.4e6；L=10/50 约 1e6。各 L 实际 token 与 S/F 条数见 corpus_tokens_by_L / corpus_cycles_by_L 及各组 corpus 字段。",
        "1.1 版将流式语料生成改为每条轨迹独立 Bernoulli(0.5) 抽源（rng.random(n_cycles) < 0.5），彻底消除 1.0 版的 S,F 交替周期；因此单个有限语料中实际 S/F 轨迹条数不必精确等于 N_pairs，经验流式 token 比 F:S 也不必精确等于 5/L，本脚本逐组如实记录，未做任何配额或后处理修正。",
        "精确解析 Delta_exact(k,L) 对应无限长流/总体分布；两种架构都在有限长流上按均匀偏移训练并在 k=0..6 评估。对极小概率前缀（如 L=1000, eps=0.01 的 1^5/1^6），有限语料经验条件分布本身会偏离解析值，JSON 同时给出 model_vs_stream 误差以区分统计波动与网络拟合误差。",
        "Delta_exact(k,L) 对 k 是非线性函数；模型连续阈值按规格在相邻整数 Delta 间线性插值，而解析 k*_cont_exact 是 Delta_exact(k,L)=0 的实数解，两者在原理上可有小幅差异（刀锋边界组 L=1000, eps=0.05 的精确 Delta(2)=-0.02496 最敏感）。",
        f"训练超参：GRU steps={gru_cfg['steps']}, batch={gru_cfg['batch_size']}, W={gru_cfg['window']}, lr={gru_cfg['lr_max']}->{gru_cfg['lr_min']}, warmup={gru_cfg['warmup_steps']}；Transformer steps={tf_cfg['steps']}, batch={tf_cfg['batch_size']}, W={tf_cfg['window']}, lr={tf_cfg['lr_max']}->{tf_cfg['lr_min']}, warmup={tf_cfg['warmup_steps']}；两架构在同组内共享同一语料与同一 offsets_seed（每步随机窗口相同）。未使用 EMA、权重平均、集成或任何后处理；评估权重为 Adam 最终权重。",
        "Transformer 结构说明：1 层严格下三角因果自注意力（D=24, 2 头 d_h=12）、Pre-RMSNorm（仅可学习 gamma，eps=1e-5）、tanh MLP（D->2D->D）、残差与线性输出头；e_start 是任意随机切窗位置 0 的固定可学习特征向量，绝非 <BOS>，词表仍仅 {0,1,X}；由 softmax 平移不变性知 key bias 数学上冗余，故架构省略 key bias，其余全部标量参数均纳入梯度检验。",
        "全部数值均由本脚本真实执行产生；训练权重为 float32，梯度检验（float64 中心差分 h=1e-4）、最终推理与阈值评估为 float64。",
    ]
    for arm_key, arm_label in (("gru", "GRU"), ("transformer", "Transformer")):
        for mm in arch_highlights[arm_key]["kstar_int_mismatches"]:
            anomaly_notes.append(
                f"整数阈值实测与解析不一致（{arm_label}）：L={mm['L']:.0f}, eps={mm['eps']:.2f}, "
                f"k*_exact={mm['kstar_exact']}, k*_{arm_label}={mm['kstar_model']}"
                f"（如实报告，未做任何人工修正）。"
            )

    try:
        import scipy as _scipy
        scipy_version = str(_scipy.__version__)
    except Exception:
        scipy_version = "unavailable"
    import matplotlib as _matplotlib
    matplotlib_version = str(_matplotlib.__version__)

    results: Dict[str, Any] = {
        "metadata": {
            "experiment": "Sandbox A 1.1: Information-theoretic Prefix Reversal Scaling (Cross-Architecture)",
            "version": "1.1",
            "script": "experiments/sandbox_a_prefix_reversal.py",
            "run_timestamp_local": datetime.now().isoformat(timespec="seconds"),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy_version,
            "matplotlib_version": matplotlib_version,
            "platform": platform.platform(),
            "cpu_count": int(os.cpu_count() or 1),
            "blas_threads_env": "1 (set before numpy import)",
            "reproduction_command": "python experiments/sandbox_a_prefix_reversal.py",
            "outputs": {
                "png": "outputs/sandbox_a_scaling_and_delta.png",
                "json": "outputs/sandbox_a_results.json",
            },
            "total_wall_seconds": None,  # 写入前更新
        },
        "mathematical_spec": {
            "symbols": list(SYMBOLS),
            "encoding": {"0": 0, "1": 1, "X": 2},
            "no_bos_or_extra_special_symbols": True,
            "source_sampling": "i.i.d. Bernoulli(0.5) per trajectory via rng.random(n_cycles) < 0.5",
            "birth_ratio_S_to_F_expected": "1:1",
            "alternating_periodicity_removed": True,
            "S_source": {
                "stop_rate_X": "1/L",
                "P_S(0)": "(1-1/L)(1-eps)",
                "P_S(1)": "(1-1/L)eps",
                "P_S(X)": "1/L",
                "mean_cycle_length_including_X": "L",
            },
            "F_source": {
                "h_F": 0.20,
                "mean_cycle_length_including_X": 5.0,
                "r_consistency": 0.90,
                "P_F(0)": 0.08,
                "P_F(1)": 0.72,
                "P_F(X)": 0.20,
            },
            "grid": {"L": L_GRID, "eps": EPS_GRID, "n_groups": len(L_GRID) * len(EPS_GRID)},
            "formulas": {
                "R(k,L)": "5/L * (0.72 / ((1 - 1/L) * eps))^k",
                "p_exact(0|1^k)": "(P_S(0) + R(k,L) * P_F(0)) / (1 + R(k,L))",
                "Delta_exact(k,L)": "ln((1 - p_exact(0|1^k)) / p_exact(0|1^k))",
                "kstar_exact(L)": "min{k in Z>=0 : Delta_exact(k,L) >= 0}",
                "kstar_cont_exact(L)": "ln((L/5) * (P_S(0)-0.5) / 0.42) / ln(0.72 / ((1-1/L)*eps))",
                "x_control_prior_odds": "1 (after X separator, reset to birth ratio 1:1)",
            },
            "evaluation_prefixes": [f"1^{k}" for k in K_EVAL],
            "evaluation_naked_prefix_no_X_or_BOS": True,
            "window": WINDOW,
            "corpus_token_target": TARGET_TOKENS,
            "corpus_min_pairs_per_source": MIN_PAIRS_PER_SOURCE,
            "corpus_actual_tokens_by_L": corpus_tokens_by_L,
            "architectures": {
                "gru": {
                    "type": "recurrent_state",
                    "hidden_dim": H_DIM,
                    "params": list(PARAM_KEYS),
                    "position_0": "logits_0 = Wout h0 + bout；h0 为可学习初始隐状态",
                    "positions_t_ge_1": "h_t = GRU(h_{t-1}, onehot(x_{t-1}))；logits_t = Wout h_t + bout",
                    "training_objective": "mean cross-entropy over B x W shifted positions",
                },
                "transformer": {
                    "type": "causal_self_attention_1layer",
                    "n_layers": TF_N_LAYERS,
                    "d_model": TF_D_MODEL,
                    "n_heads": TF_N_HEADS,
                    "d_head": TF_D_HEAD,
                    "d_ff": TF_D_FF,
                    "norm": "RMSNorm(gamma only, eps=1e-5)",
                    "activation": "tanh",
                    "key_bias_omitted": "softmax 平移不变性使 key bias 数学上冗余",
                    "params": list(TF_PARAM_KEYS),
                    "e_start_semantics": "可学习窗口起点向量，仅用于任意均匀随机流式切窗的位置 0（固定特征），绝非轨迹开头 <BOS>；其先验由流式 token 比 L:5（F:S=5/L）训练得到",
                    "causal_mask": "strict lower triangular including diagonal",
                    "input_alignment": "pos0: e_start+P[0] 预测 x0；pos t>=1: E[x_{t-1}]+P[t] 预测 x_t",
                    "output_head": "Wout @ h + bout",
                    "inference_sequences": {
                        "k=0": "[e_start+P[0]] -> position 0",
                        "k>=1": "[e_start+P[0], E[1]+P[1], ..., E[1]+P[k]] -> position k",
                        "X+1^k": "[e_start+P[0], E[X]+P[1], E[1]+P[2], ..., E[1]+P[k+1]] -> position k+1",
                    },
                },
            },
        },
        "gradient_check": grad_check,
        "training_config": FINAL_TRAIN_CONFIG,
        "groups": group_results,
        "highlights": {
            "L1000_eps005_k2_p0_exact": float(key_g["exact"]["p0_given_11"]),
            "L1000_eps005_k2_p0_stream_corpus": float(
                key_g["corpus"]["stream_conditional"]["empirical_p0_given_1k"][2]
            ),
            "L1000_eps005_k2_p0_theory_reference_0.506": 0.506,
            "L1000_eps005_k2_p0_gru": float(key_g["gru"]["p0_given_11"]),
            "L1000_eps005_k2_p0_transformer": float(key_g["transformer"]["p0_given_11"]),
            "L1000_eps005_k2_p0_gru_minus_reference": float(
                key_g["gru"]["p0_given_11"] - 0.506
            ),
            "L1000_eps005_k2_p0_transformer_minus_reference": float(
                key_g["transformer"]["p0_given_11"] - 0.506
            ),
            "L1000_eps005_k2_delta_exact": float(key_g["exact"]["delta_given_11"]),
            "L1000_eps005_k2_delta_gru": float(key_g["gru"]["delta_given_11"]),
            "L1000_eps005_k2_delta_transformer": float(
                key_g["transformer"]["delta_given_11"]
            ),
            "L1000_eps005_kstar_int_exact": int(key_g["exact"]["kstar_int"]),
            "L1000_eps005_kstar_cont_exact": float(key_g["exact"]["kstar_cont"]),
            "x_prior_factor_bare": float(5.0 / 1000.0),
            "x_prior_factor_after_X": 1.0,
            "L1000_eps005_x_control_k2_delta_bare_exact": float(
                key_g["exact"]["delta_given_11"]
            ),
            "L1000_eps005_x_control_k2_delta_X_exact": float(
                x_g["exact_delta_given_X_1k"][2]
            ),
            "n_groups": len(group_results),
            "overall_max_abs_delta_error": {
                k: arch_highlights[k]["overall_max_abs_delta_error"] for k in ("gru", "transformer")
            },
            "overall_mean_abs_delta_error": {
                k: arch_highlights[k]["overall_mean_abs_delta_error"] for k in ("gru", "transformer")
            },
            "n_groups_kstar_int_match": {
                k: arch_highlights[k]["n_groups_kstar_int_match"] for k in ("gru", "transformer")
            },
            "kstar_int_mismatches": {
                k: arch_highlights[k]["kstar_int_mismatches"] for k in ("gru", "transformer")
            },
            "worst_group_and_k": {
                k: arch_highlights[k]["worst_group_and_k"] for k in ("gru", "transformer")
            },
            "architectures": arch_highlights,
            "gradient_check_passed": bool(grad_check["passed"]),
            "gradient_check_max_rel_error": {
                "gru": float(grad_check["gru"]["max_rel_error"]),
                "causal_transformer": float(grad_check["causal_transformer"]["max_rel_error"]),
            },
        },
        "anomaly_notes": anomaly_notes,
        "timing": {
            "gradient_check_seconds": float(grad_check["wall_seconds"]),
            "gradient_check_gru_seconds": float(grad_check["gru"]["wall_seconds"]),
            "gradient_check_transformer_seconds": float(
                grad_check["causal_transformer"]["wall_seconds"]
            ),
            "grid_wall_seconds": train_wall_seconds,
            "sum_group_seconds": float(sum(g["group_seconds"] for g in group_results)),
            "sum_gru_train_seconds": float(
                sum(g["gru"]["training"]["train_seconds"] for g in group_results)
            ),
            "sum_transformer_train_seconds": float(
                sum(g["transformer"]["training"]["train_seconds"] for g in group_results)
            ),
            "total_script_seconds_before_outputs": float(time.perf_counter() - t_program),
        },
        "corpus_cycles_by_L": corpus_cycles_by_L,
    }

    # 4) 绘制 PNG（先绘图，再写 JSON 前更新总耗时）
    print("\n[绘图] 正在生成 2x3 高清图（300 dpi）...")
    t_plot = time.perf_counter()
    make_plot(results, PNG_PATH)
    plot_seconds = float(time.perf_counter() - t_plot)
    if not PNG_PATH.is_file() or PNG_PATH.stat().st_size < 10_000:
        raise RuntimeError("PNG 生成失败或文件异常")
    print(f"  PNG 已生成: {PNG_PATH} ({PNG_PATH.stat().st_size} bytes, {plot_seconds:.2f}s)")
    png_width, png_height = _png_dimensions(PNG_PATH)
    expected_pixels = [int(round(19 * 300)), int(round(10.5 * 300))]
    if [png_width, png_height] != expected_pixels:
        raise RuntimeError(
            f"PNG 像素尺寸异常: 实际=({png_width}, {png_height}), 期望={expected_pixels}"
        )

    # 5) 校验并写入 JSON（在写 JSON 前填充最终耗时）
    results["timing"]["plot_seconds"] = plot_seconds
    results["timing"]["total_script_seconds"] = float(time.perf_counter() - t_program)
    results["metadata"]["total_wall_seconds"] = float(time.perf_counter() - t_program)
    leftover_temp_dirs = sorted(
        str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        for p in OUTPUT_DIR.glob("_sandbox_a_workers_*")
    )
    if leftover_temp_dirs:
        raise RuntimeError(f"存在遗留临时目录: {leftover_temp_dirs}")
    results["outputs_verification"] = {
        "png_path": str(PNG_PATH.relative_to(ROOT_DIR)).replace("\\", "/"),
        "png_bytes": int(PNG_PATH.stat().st_size),
        "png_dpi": 300,
        "png_figsize_inches": [19, 10.5],
        "png_expected_pixels": expected_pixels,
        "png_actual_pixels": [int(png_width), int(png_height)],
        "leftover_temp_dirs": leftover_temp_dirs,
    }

    results = _to_builtin(results)
    bad = _find_nonfinite(results)
    if bad:
        raise ValueError(f"结果含非有限数值: {bad[:10]}")
    with JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, allow_nan=False)
    # 读回验证 JSON 可解析且无 NaN
    with JSON_PATH.open("r", encoding="utf-8") as f:
        reloaded = json.load(f)
    if len(reloaded["groups"]) != len(L_GRID) * len(EPS_GRID):
        raise RuntimeError("JSON 组数不完整")
    if not all(
        ("gru" in g and "transformer" in g and "x_control" in g)
        for g in reloaded["groups"]
        if g["L"] == 1000.0
    ):
        raise RuntimeError("JSON 中 L=1000 的 X+1^k 对照不完整")
    if not all(("gru" in g and "transformer" in g) for g in reloaded["groups"]):
        raise RuntimeError("JSON 中双架构结果不完整")
    print(f"  JSON 已生成: {JSON_PATH} ({JSON_PATH.stat().st_size} bytes)")

    print_summary(results)

    if not grad_check["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        sys.exit(_worker_main(sys.argv[2:]))
    sys.exit(main())
