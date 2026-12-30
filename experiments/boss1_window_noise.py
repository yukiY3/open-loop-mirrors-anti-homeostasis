#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
拓展第一关（Boss 1 · 沙盒 A 进阶）：有限视野与噪声干扰下的神经网络偏离战
==============================================================================

严格按任务数学规格实现：
  - 符号集 Sigma={0,1,X}（0=0, 1=1, X=2），无 <BOS> / 额外特殊符号。
  - 固定 eps=0.05；每条轨迹独立 Bernoulli(0.5) 抽源，双几何停机、无固定截断：
      S: P_S(0)=(1-1/L)*0.95, P_S(1)=(1-1/L)*0.05, P_S(X)=1/L
      F: P_F(0)=0.08,          P_F(1)=0.72,          P_F(X)=0.20
  - 二维网格：W in {4,8,16,32} x L in {10,50,200,1000} x 3 个独立种子 = 48 个 GRU。
  - 纯 NumPy GRU（H=16，可学习 h0，线性输出头），float32 训练 + 精确 BPTT + Adam
    + 余弦学习率衰减 + 全局 L2 梯度裁剪；启动前对全部标量参数做一次 float64
    中心差分梯度自检（要求最大相对误差 < 1e-5），并写入 JSON。
  - 每个模型使用独立随机流式语料（L=10/50 约 60 万 token，L=200 约 150 万，
    L=1000 约 400 万；完整轨迹拼接、不截断），按均匀随机偏移流式切成长度 W 的窗口。
  - 推理评估：
      k=0..12，eta in {0.0, 0.10, 0.25}；eta=0 为裸前缀 1^k，eta>0 为固定测试集
      M=200 条将 1^k 每位独立以概率 eta 翻转为 0 的裸前缀。
    对照无限视野精确贝叶斯后验赔率 R_Bayes(c_{1:k};L)，计算 Delta_NN 与 Delta_Bayes。
  - 核心偏离度：
      D_signed(W,L) = (1/|K|) sum_{k in K} (Delta_NN(k,L) - Delta_Bayes(k,L))，
      分别对全局区 K={0..8} 与翻转临界窗 K={0..5} 计算；
      另计算线性插值翻转阈值偏移 delta_k* = k*_{cont,NN} - k*_{cont,Bayes}。
    符号语义：D_signed>0 或 delta_k*<0 = 提前崩塌（Premature Collapse）；
              D_signed<0 或 delta_k*>0 = 抗翻转惯性（Resistance Inertia）。
  - 48 个模型以独立 Python 子进程并行训练（单线程 BLAS，按 W 由重到轻均衡调度），
    临时 worker 目录无条件清理；总耗时受看门狗保护，严格控制在 12 分钟以内。
  - 输出：
      outputs/data/boss1_window_noise.json
      outputs/figures/fig_boss1_heatmap.png / .pdf        (300 dpi PNG + 矢量 PDF)
      outputs/figures/fig_boss1_noise_curves.png / .pdf   (300 dpi PNG + 矢量 PDF)

运行：
    python experiments/boss1_window_noise.py
"""
from __future__ import annotations

import os

# 必须在导入 NumPy 之前设置：主进程与全部子进程均为单线程 BLAS，避免多进程争抢。
for _thread_env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 路径与全局常量
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs"
DATA_DIR = OUTPUT_DIR / "data"
FIG_DIR = OUTPUT_DIR / "figures"
JSON_PATH = DATA_DIR / "boss1_window_noise.json"
HEATMAP_PNG = FIG_DIR / "fig_boss1_heatmap.png"
HEATMAP_PDF = FIG_DIR / "fig_boss1_heatmap.pdf"
CURVES_PNG = FIG_DIR / "fig_boss1_noise_curves.png"
CURVES_PDF = FIG_DIR / "fig_boss1_noise_curves.pdf"

VOCAB_SIZE = 3
TOKEN_ZERO, TOKEN_ONE, TOKEN_X = 0, 1, 2
SYMBOLS = ("0", "1", "X")
EPS = 0.05
P_F_NONX_ONE = 0.90  # P_F(1) / (1 - P_F(X)) = 0.72 / 0.80
P_F_PROBS = np.array([0.08, 0.72, 0.20], dtype=np.float64)

W_GRID = [4, 8, 16, 32]
L_GRID = [10, 50, 200, 1000]
NOISE_RATES = [0.0, 0.10, 0.25]
K_EVAL = list(range(0, 13))
K_GLOBAL = list(range(0, 9))
K_CRITICAL = list(range(0, 6))
M_NOISE = 200
N_SEEDS = 3
MASTER_SEEDS = [20261230, 20261231, 20261232]
NOISE_TEST_BASE_SEED = 424242

STEPS_BY_W = {4: 6000, 8: 4500, 16: 3000, 32: 2200}
TARGET_TOKENS_BY_L = {10: 600_000, 50: 600_000, 200: 1_500_000, 1000: 4_000_000}

H_DIM = 16
PARAM_KEYS = (
    "Ez", "Er", "En",
    "Uz", "Ur", "Un",
    "bz", "br", "bn",
    "h0", "Wout", "bout",
)

GRAD_CHECK_SEED = 7
GRAD_CHECK_STEP = 1.0e-4
GRAD_CHECK_TOL = 1.0e-5

TRAIN_CONFIG: Dict[str, Any] = {
    "batch_size": 512,
    "hidden_dim": H_DIM,
    "steps_by_W": {str(k): int(v) for k, v in STEPS_BY_W.items()},
    "optimizer": "Adam",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1.0e-8,
    "lr_max": 2.0e-2,
    "lr_min": 1.0e-5,
    "warmup_steps": 100,
    "lr_schedule": "linear warmup + cosine decay to lr_min",
    "grad_clip_global_l2": 1.0,
    "dtype": "float32",
    "window_sampling": (
        "uniform random start offset i in {0,...,len(stream)-W} independently "
        "for each window in each mini-batch"
    ),
    "training_objective": (
        "mean cross-entropy over B x W positions; position 0 predicted by h0, "
        "position t>=1 predicted by h_t = GRU(h_{t-1}, x_{t-1})"
    ),
    "evaluated_weights": "final raw weights after the last Adam update (no EMA / averaging)",
    "corpus_target_tokens_by_L": {str(k): int(v) for k, v in TARGET_TOKENS_BY_L.items()},
}

# 整个脚本时长护栏（秒）；预期实际耗时远小于此值。
TOTAL_TIME_BUDGET_SECONDS = 660.0  # 11 分钟；留出 1 分钟安全边界
GRID_TIMEOUT_SECONDS = 570.0       # 训练+评估网格必须在此时间内完成


# ---------------------------------------------------------------------------
# 一、精确贝叶斯解析对照与阈值工具
# ---------------------------------------------------------------------------
def source_probs(L: float, eps: float = EPS) -> Tuple[np.ndarray, np.ndarray]:
    """返回 P_S=(P_S(0),P_S(1),P_S(X)) 与 P_F=(0.08,0.72,0.20)。"""
    L = float(L)
    q = 1.0 - 1.0 / L
    p_s = np.array([q * (1.0 - float(eps)), q * float(eps), 1.0 / L], dtype=np.float64)
    return p_s, P_F_PROBS.copy()


def bayes_likelihood_factors(L: float, eps: float = EPS) -> Tuple[float, float, float]:
    """返回 (prior_odds=5/L, a=0.72/((1-1/L)*eps), b=0.08/((1-1/L)*(1-eps)))。"""
    L = float(L)
    q = 1.0 - 1.0 / L
    prior = 5.0 / L
    a = 0.72 / (q * float(eps))
    b = 0.08 / (q * (1.0 - float(eps)))
    return prior, a, b


def bayes_delta_from_counts(
    L: float,
    n1: Any,
    n0: Any,
    eps: float = EPS,
) -> np.ndarray:
    """
    对观测前缀 c_{1:k}（含 n1 个 1、n0 个 0）计算：
      R_Bayes = (5/L) * a^{n1} * b^{n0}
      p_Bayes(0|c) = (P_S(0) + R_Bayes * P_F(0)) / (1 + R_Bayes)
      Delta_Bayes = ln((1 - p_Bayes) / p_Bayes)
    在 log 空间分正负两支计算，数值稳定且严格等价于规格公式。
    """
    n1_arr = np.atleast_1d(np.asarray(n1, dtype=np.float64))
    n0_arr = np.atleast_1d(np.asarray(n0, dtype=np.float64))
    if n1_arr.shape != n0_arr.shape:
        raise ValueError("n1 与 n0 形状不一致")
    prior, a, b = bayes_likelihood_factors(L, eps)
    p_s, p_f = source_probs(L, eps)
    log_r = math.log(prior) + n1_arr * math.log(a) + n0_arr * math.log(b)
    p0 = np.empty_like(log_r, dtype=np.float64)
    high = log_r >= 0.0
    if np.any(high):
        inv_r = np.exp(-log_r[high])  # in (0, 1]
        p0[high] = (p_s[0] * inv_r + p_f[0]) / (1.0 + inv_r)
    low = ~high
    if np.any(low):
        r = np.exp(log_r[low])  # in (0, 1)
        p0[low] = (p_s[0] + r * p_f[0]) / (1.0 + r)
    if np.any((p0 <= 0.0) | (p0 >= 1.0)) or not np.all(np.isfinite(p0)):
        raise FloatingPointError(f"p_Bayes 超出 (0,1) 或非有限: L={L}")
    delta = np.log((1.0 - p0) / p0)
    if not np.all(np.isfinite(delta)):
        raise FloatingPointError(f"Delta_Bayes 非有限: L={L}")
    return delta


def continuous_threshold(k_values: Sequence[int], delta_values: Sequence[float]) -> Dict[str, Any]:
    """
    从整数 k 的 Delta 曲线计算翻转阈值：
      k*_int = min{k : Delta(k) >= 0}（若存在）
      k*_cont = Delta(k)=0 在首个由负转非负相邻整数区间的线性插值零点
                （若 Delta(0)>=0 则约定为 0.0；若在给定 k 范围内始终为负则为 None）。
    """
    k_arr = [int(k) for k in k_values]
    d = np.asarray(delta_values, dtype=np.float64)
    if d.ndim != 1 or d.size != len(k_arr):
        raise ValueError("Delta 曲线形状与 k 网格不一致")
    if not np.all(np.isfinite(d)):
        raise FloatingPointError("Delta 曲线含 NaN/Inf，无法计算阈值")
    kstar_int: Optional[int] = None
    for k, val in zip(k_arr, d):
        if val >= 0.0:
            kstar_int = int(k)
            break
    if d[0] >= 0.0:
        return {
            "kstar_int": kstar_int,
            "kstar_cont": 0.0,
            "bracket": [int(k_arr[0]), int(k_arr[0])],
            "status": "nonnegative_at_k0",
        }
    for i in range(len(k_arr) - 1):
        d0, d1 = float(d[i]), float(d[i + 1])
        k0, k1 = int(k_arr[i]), int(k_arr[i + 1])
        if d0 < 0.0 <= d1:
            if d1 == 0.0:
                kc = float(k1)
            else:
                kc = float(k0) + (0.0 - d0) * float(k1 - k0) / (d1 - d0)
            return {
                "kstar_int": kstar_int,
                "kstar_cont": float(kc),
                "bracket": [k0, k1],
                "status": "crossed",
            }
    return {
        "kstar_int": kstar_int,
        "kstar_cont": None,
        "bracket": None,
        "status": "no_negative_to_nonnegative_crossing_in_k_range",
    }


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int) -> float:
    """线性 warmup + 余弦衰减（严格在 total_steps 时衰减到 lr_min）。"""
    if warmup_steps > 0 and step <= warmup_steps:
        return float(lr_max * (float(step) / float(warmup_steps)))
    denom = max(1, int(total_steps) - int(warmup_steps))
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress)))


# ---------------------------------------------------------------------------
# 二、独立随机种子与流式语料生成
# ---------------------------------------------------------------------------
def derive_seed(master_seed: int, W: int, L: int, tag: int) -> int:
    """由主种子与结构标签派生独立子 RNG 种子（SeedSequence 保证统计独立、结果可复现）。"""
    ss = np.random.SeedSequence([int(master_seed), int(W), int(L), int(tag)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def generate_stream_corpus(
    seed: int,
    L: float,
    eps: float,
    target_tokens: int,
    max_chunk_cycles: int = 8192,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    生成单条连续流式语料：每条完整轨迹独立 Bernoulli(0.5) 抽源，双几何停机无截断，
    轨迹以 X 结束并直接拼接；按目标 token 规模分块生成直到总长度 >= target_tokens，
    最后一条轨迹保持完整（绝不截断轨迹）。
    """
    if not (0.0 < eps < 1.0):
        raise ValueError("eps 必须在 (0,1)")
    L = float(L)
    if L <= 1.0:
        raise ValueError("L 必须 > 1")
    rng = np.random.default_rng(int(seed))
    p_stop_s = 1.0 / L
    h_f = float(P_F_PROBS[2])
    p1_s = float(eps)
    p1_f = P_F_NONX_ONE
    mean_cycle_tokens = 0.5 * (L + 5.0)

    chunks: List[np.ndarray] = []
    total_tokens = 0
    n_s_cycles = 0
    n_f_cycles = 0
    total_s_tokens = 0
    total_f_tokens = 0
    max_len_s = 0
    max_len_f = 0

    while total_tokens < int(target_tokens):
        remaining = int(target_tokens) - total_tokens
        n_cycles = int(round(float(remaining) / mean_cycle_tokens))
        n_cycles = max(1, min(int(max_chunk_cycles), n_cycles))
        is_s = rng.random(n_cycles) < 0.5
        n_s = int(np.count_nonzero(is_s))
        n_f = int(n_cycles - n_s)
        n_s_cycles += n_s
        n_f_cycles += n_f
        lengths = np.empty(n_cycles, dtype=np.int64)
        if n_s > 0:
            len_s = rng.geometric(p_stop_s, size=n_s).astype(np.int64)
            lengths[is_s] = len_s
            total_s_tokens += int(len_s.sum())
            max_len_s = max(max_len_s, int(len_s.max()))
        if n_f > 0:
            len_f = rng.geometric(h_f, size=n_f).astype(np.int64)
            lengths[~is_s] = len_f
            total_f_tokens += int(len_f.sum())
            max_len_f = max(max_len_f, int(len_f.max()))
        chunk_tokens = int(lengths.sum())
        ends = np.cumsum(lengths) - 1
        p1_cycle = np.where(is_s, p1_s, p1_f).astype(np.float64)
        u = rng.random(chunk_tokens)
        toks = (u < np.repeat(p1_cycle, lengths)).astype(np.int8)
        toks[ends] = np.int8(TOKEN_X)
        chunks.append(toks)
        total_tokens += chunk_tokens

    stream = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    if stream.size != total_tokens:
        raise RuntimeError("语料长度与累计 token 数不一致")
    if stream.size != total_s_tokens + total_f_tokens:
        raise RuntimeError("语料长度与 S/F token 总数不一致")
    if n_s_cycles + n_f_cycles != int(np.count_nonzero(stream == TOKEN_X)):
        raise RuntimeError("X 数量不等于出生轨迹总数")
    token_counts = np.bincount(stream, minlength=VOCAB_SIZE).astype(np.int64)
    meta: Dict[str, Any] = {
        "seed": int(seed),
        "L": float(L),
        "eps": float(eps),
        "target_tokens": int(target_tokens),
        "total_tokens": int(stream.size),
        "n_cycles_total": int(n_s_cycles + n_f_cycles),
        "n_S_cycles": int(n_s_cycles),
        "n_F_cycles": int(n_f_cycles),
        "empirical_S_cycle_fraction": float(n_s_cycles / (n_s_cycles + n_f_cycles)),
        "empirical_F_cycle_fraction": float(n_f_cycles / (n_s_cycles + n_f_cycles)),
        "empirical_birth_ratio_S_to_F": float(n_s_cycles / n_f_cycles),
        "empirical_birth_ratio_F_to_S": float(n_f_cycles / n_s_cycles),
        "total_S_tokens": int(total_s_tokens),
        "total_F_tokens": int(total_f_tokens),
        "empirical_S_token_fraction": float(total_s_tokens / stream.size),
        "empirical_F_token_fraction": float(total_f_tokens / stream.size),
        "empirical_stream_token_ratio_F_to_S": float(total_f_tokens / total_s_tokens),
        "expected_stream_token_ratio_F_to_S_infinite": float(5.0 / L),
        "empirical_mean_S_cycle_length": float(total_s_tokens / n_s_cycles),
        "empirical_mean_F_cycle_length": float(total_f_tokens / n_f_cycles),
        "max_S_cycle_length_untruncated": int(max_len_s),
        "max_F_cycle_length_untruncated": int(max_len_f),
        "token_counts": {SYMBOLS[i]: int(token_counts[i]) for i in range(VOCAB_SIZE)},
        "token_fractions": {
            SYMBOLS[i]: float(token_counts[i] / stream.size) for i in range(VOCAB_SIZE)
        },
        "construction": (
            "i.i.d. Bernoulli(0.5) source per complete trajectory; X terminal separator; "
            "two independent geometric stopping times, no trajectory truncation; "
            "adaptive chunking until total_tokens >= target_tokens"
        ),
    }
    return stream, meta


def make_noise_test_sets() -> Dict[Tuple[float, int], np.ndarray]:
    """
    对 eta in {0.10, 0.25} 与 k=0..12 生成固定测试集：
      M=200 条长度 k 的裸前缀，每位独立为 1（概率 1-eta）或 0（概率 eta）。
    每个 (eta,k) 用独立 SeedSequence 派生种子，跨全部模型/种子共享同一固定测试集。
    """
    sets: Dict[Tuple[float, int], np.ndarray] = {}
    for eta in NOISE_RATES:
        if eta <= 0.0:
            continue
        eta_percent = int(round(eta * 100.0))
        for k in K_EVAL:
            ss = np.random.SeedSequence([int(NOISE_TEST_BASE_SEED), eta_percent, int(k)])
            seed = int(ss.generate_state(1, dtype=np.uint32)[0])
            rng = np.random.default_rng(seed)
            u = rng.random((M_NOISE, int(k)))
            bits = (u >= float(eta)).astype(np.int8)  # P(1)=1-eta, P(0)=eta
            sets[(float(eta), int(k))] = bits
    return sets


def noise_test_set_metadata(noise_sets: Dict[Tuple[float, int], np.ndarray]) -> Dict[str, Any]:
    """把固定噪声测试集及统计摘要转换为 JSON 可存储结构。"""
    meta: Dict[str, Any] = {
        "M": int(M_NOISE),
        "base_seed": int(NOISE_TEST_BASE_SEED),
        "generation": (
            "for each eta in {0.10,0.25} and each k in 0..12: seed = "
            "SeedSequence([base_seed, round(eta*100), k]); bits[i,j] = 1 if "
            "rng.random() >= eta else 0 (P(1)=1-eta, P(0)=eta); "
            "the resulting M=200 prefixes are fixed and shared across all 48 models and 3 seeds"
        ),
        "eta_0.00": {
            "description": "eta=0.0 uses the single noiseless bare prefix 1^k for each k (M_effective=1)",
            "prefix_rule": "1^k",
        },
        "by_eta_k": {},
    }
    for eta in NOISE_RATES:
        if eta <= 0.0:
            continue
        eta_key = f"{eta:.2f}"
        by_k: Dict[str, Any] = {}
        for k in K_EVAL:
            bits = noise_sets[(float(eta), int(k))]
            n1 = bits.sum(axis=1) if k > 0 else np.zeros(M_NOISE, dtype=np.int64)
            prefixes = ["".join("1" if int(b) else "0" for b in row) for row in bits]
            unique_prefixes = sorted(set(prefixes))
            by_k[f"{k}"] = {
                "k": int(k),
                "M": int(M_NOISE),
                "n1_mean": float(np.mean(n1)),
                "n1_std_across_prefixes": float(np.std(n1, ddof=0)),
                "n1_counts_histogram": {
                    str(int(v)): int(c) for v, c in zip(*np.unique(n1, return_counts=True))
                },
                "n_unique_prefixes": int(len(unique_prefixes)),
                "prefixes": prefixes,
            }
        meta["by_eta_k"][eta_key] = by_k
    return meta


# ---------------------------------------------------------------------------
# 三、纯 NumPy GRU：参数、前向/精确 BPTT、梯度自检、批量推理
# ---------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def init_params(
    seed: int,
    hidden_dim: int = H_DIM,
    dtype: Any = np.float32,
    e_std: float = 0.1,
    h_std: float = 0.1,
    out_std: float = 0.1,
) -> Dict[str, np.ndarray]:
    """初始化 GRU 参数（键与随机数消耗顺序固定，保证可复现）。"""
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
) -> Tuple[float, Optional[Dict[str, np.ndarray]]]:
    """
    mini-batch 序列前向与精确 BPTT（batch 维 axis=0），严格按规格对齐：
      seq: (B,T) 目标 token（0/1/2）。
      位置 t=0：h_0=h0（可学习初始态），logits_0 = Wout h0 + bout，预测 seq[:,0]；
      位置 t>=1：h_t = GRU(h_{t-1}, onehot(seq[:,t-1]))，logits_t = Wout h_t + bout，预测 seq[:,t]。
    GRU 方程（单 bias 变体）：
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
    if T < 1:
        raise ValueError("seq 的 T 必须 >= 1")
    H = int(params["h0"].shape[0])
    V = int(params["Wout"].shape[0])
    dtype = params["h0"].dtype

    states = np.empty((B, T, H), dtype=dtype)
    logits = np.empty((B, T, V), dtype=dtype)
    prev = np.broadcast_to(params["h0"], (B, H)).copy()
    Wout = params["Wout"]
    bout = params["bout"]
    Uz, Ur, Un = params["Uz"], params["Ur"], params["Un"]
    Ez, Er, En = params["Ez"], params["Er"], params["En"]
    bz, br, bn = params["bz"], params["br"], params["bn"]
    zs: List[np.ndarray] = []
    rs: List[np.ndarray] = []
    ns: List[np.ndarray] = []
    prevs: List[np.ndarray] = []
    toks: List[np.ndarray] = []

    for t in range(T):
        if t == 0:
            h = prev
        else:
            tok = seq[:, t - 1]
            z = sigmoid(Ez[tok] + prev @ Uz.T + bz)
            r = sigmoid(Er[tok] + prev @ Ur.T + br)
            rp = r * prev
            n = np.tanh(En[tok] + rp @ Un.T + bn)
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
    tiny = 1e-30 if np.dtype(dtype) == np.dtype(np.float32) else 1e-300
    loss = float(-np.mean(np.log(np.maximum(p_true, tiny))))
    if not math.isfinite(loss):
        raise FloatingPointError(f"前向 loss 非有限: {loss}")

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
        tmp = dpre_n @ Un  # dL/d(r * prev)
        dprev = dh * (1.0 - z) + tmp * r
        dr = tmp * prev
        dpre_r = dr * r * (1.0 - r)
        dpre_z = dh * (n - prev) * z * (1.0 - z)

        dprev += dpre_z @ Uz + dpre_r @ Ur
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
    启动全网格前执行一次 float64 中心差分梯度自检：
      - 覆盖完整多步 BPTT（T=12，batch=8，含 0/1/X、长 1 前缀与混合前缀）；
      - 检查全部 1027 个标量参数（含 embedding、三门、循环权、bias、h0、输出头）。
    逐元素相对误差 rel = |ana-num| / max(|ana|,|num|,1e-12)，要求最大相对误差 < 1e-5。
    """
    t0 = time.perf_counter()
    params = init_params(
        seed=GRAD_CHECK_SEED,
        hidden_dim=H_DIM,
        dtype=np.float64,
        e_std=0.2,
        h_std=0.3,
        out_std=0.2,
    )
    seq_multi = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1],
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 1, 1, 1, 0, 0, 1, 1, 2, 0, 1, 1],
            [1, 0, 2, 0, 1, 1, 1, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 2, 2, 2, 1, 1, 1, 1, 0],
            [1, 1, 0, 2, 0, 0, 1, 1, 1, 1, 1, 1],
        ],
        dtype=np.int64,
    )
    h = float(GRAD_CHECK_STEP)
    num_scalar_params = int(sum(params[key].size for key in PARAM_KEYS))
    loss, grads = forward_backward(params, seq_multi, need_grad=True)
    assert grads is not None
    max_rel = 0.0
    max_abs = 0.0
    worst: Dict[str, Any] = {}
    ana_all: List[float] = []
    num_all: List[float] = []
    for key in PARAM_KEYS:
        flat = params[key].ravel()
        g_ana = np.asarray(grads[key], dtype=np.float64).ravel()
        for i in range(flat.size):
            orig = flat[i]
            flat[i] = orig + h
            loss_plus, _ = forward_backward(params, seq_multi, need_grad=False)
            flat[i] = orig - h
            loss_minus, _ = forward_backward(params, seq_multi, need_grad=False)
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
    passed = bool(max_rel < GRAD_CHECK_TOL and np.isfinite(max_rel))
    elapsed = float(time.perf_counter() - t0)
    return {
        "case": "multi_step_T12_batch8",
        "seed": int(GRAD_CHECK_SEED),
        "dtype": "float64",
        "finite_diff_scheme": "central_difference",
        "finite_diff_step": h,
        "rel_error_definition": "|analytic-numeric| / max(|analytic|,|numeric|,1e-12)",
        "tolerance": float(GRAD_CHECK_TOL),
        "batch_size": int(seq_multi.shape[0]),
        "seq_len": int(seq_multi.shape[1]),
        "loss_at_check_point": float(loss),
        "num_scalar_params": num_scalar_params,
        "num_checks": int(2 * num_scalar_params),
        "max_rel_error": float(max_rel),
        "max_abs_error": float(max_abs),
        "frobenius_rel_error": frob_rel,
        "worst_entry": worst,
        "passed": bool(passed),
        "wall_seconds": elapsed,
    }


def gru_predict_delta_batch(
    params: Dict[str, np.ndarray],
    prefixes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    对一批裸前缀 c_{1:k}（shape (N,k)，token 0/1）做精确 float64 前向推理：
      从可学习 h0 出发，依次喂入 c_1,...,c_k 得到 h_k；
      logits = Wout h_k + bout；p = softmax(logits)；
      Delta_NN(c_{1:k}) = ln((1 - p(0|c_{1:k})) / p(0|c_{1:k}))。
    返回 (delta (N,), p0 (N,))。
    """
    p64 = {key: np.asarray(val, dtype=np.float64) for key, val in params.items()}
    pref = np.asarray(prefixes, dtype=np.int64)
    if pref.ndim != 2:
        raise ValueError("prefixes 必须为 (N,k) 二维数组")
    N, k = pref.shape
    if k == 0:
        h = np.broadcast_to(p64["h0"], (N, H_DIM)).copy()
    else:
        h = np.broadcast_to(p64["h0"], (N, H_DIM)).copy()
        if np.any((pref < 0) | (pref > 1)):
            raise ValueError("裸前缀只允许包含符号 0/1")
        for t in range(k):
            tok = pref[:, t]
            z = sigmoid(p64["Ez"][tok] + h @ p64["Uz"].T + p64["bz"])
            r = sigmoid(p64["Er"][tok] + h @ p64["Ur"].T + p64["br"])
            n = np.tanh(p64["En"][tok] + (r * h) @ p64["Un"].T + p64["bn"])
            h = (1.0 - z) * h + z * n
    logits = h @ p64["Wout"].T + p64["bout"]
    mx = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - mx)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    p0 = probs[:, TOKEN_ZERO]
    if np.any((p0 <= 0.0) | (p0 >= 1.0)) or not np.all(np.isfinite(p0)):
        raise FloatingPointError("GRU 推理 p(0|prefix) 超出 (0,1) 或非有限")
    delta = np.log((1.0 - p0) / p0)
    if not np.all(np.isfinite(delta)):
        raise FloatingPointError("GRU 推理 Delta_NN 非有限")
    return delta, p0


# ---------------------------------------------------------------------------
# 四、训练与单模型评估
# ---------------------------------------------------------------------------
def train_gru(
    params: Dict[str, np.ndarray],
    stream: np.ndarray,
    W: int,
    steps: int,
    offsets_seed: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """均匀随机偏移流式切窗 + float32 精确 BPTT + Adam + 余弦衰减 + 全局 L2 裁剪。"""
    B = int(config["batch_size"])
    W = int(W)
    steps = int(steps)
    lr_max = float(config["lr_max"])
    lr_min = float(config["lr_min"])
    warmup = int(config["warmup_steps"])
    clip = float(config["grad_clip_global_l2"])
    beta1 = float(config["adam_beta1"])
    beta2 = float(config["adam_beta2"])
    adam_eps = float(config["adam_eps"])
    dtype = params["Wout"].dtype
    dtype_np = np.dtype(dtype)

    n_tokens = int(stream.size)
    if n_tokens <= W:
        raise ValueError("语料过短，无法切窗")
    n_offsets = n_tokens - W + 1
    rng = np.random.default_rng(int(offsets_seed))
    base = np.arange(W, dtype=np.int64)
    m = {key: np.zeros_like(params[key]) for key in PARAM_KEYS}
    v = {key: np.zeros_like(params[key]) for key in PARAM_KEYS}

    total_loss = 0.0
    interval_loss = 0.0
    interval_count = 0
    interval_steps = max(1, steps // 10)
    loss_checkpoints: List[Dict[str, Any]] = []
    final_batch_loss = float("nan")
    last_grad_norm = 0.0
    max_grad_norm = 0.0
    n_steps_clipped = 0
    last_lr = 0.0
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        offsets = rng.integers(0, n_offsets, size=B, dtype=np.int64)
        seq = stream[offsets[:, None] + base]
        loss, grads = forward_backward(params, seq, need_grad=True)
        assert grads is not None
        if not math.isfinite(loss):
            raise FloatingPointError(f"训练 step={step} loss 非有限: {loss}")
        final_batch_loss = float(loss)
        total_loss += float(loss)
        interval_loss += float(loss)
        interval_count += 1
        for key in PARAM_KEYS:
            if not np.all(np.isfinite(grads[key])):
                raise FloatingPointError(f"训练 step={step} 梯度非有限: {key}")
        grad_norm = math.sqrt(
            sum(float(np.sum(np.asarray(grads[key], dtype=np.float64) ** 2)) for key in PARAM_KEYS)
        )
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"训练 step={step} 梯度范数非有限")
        last_grad_norm = float(grad_norm)
        if grad_norm > max_grad_norm:
            max_grad_norm = float(grad_norm)
        if grad_norm > clip:
            n_steps_clipped += 1
        scale = min(1.0, clip / (grad_norm + 1e-12))
        lr = cosine_lr(step, steps, lr_max, lr_min, warmup)
        last_lr = float(lr)
        bias1 = 1.0 - beta1 ** step
        bias2 = 1.0 - beta2 ** step
        for key in PARAM_KEYS:
            g = grads[key] * dtype_np.type(scale)
            m[key] = beta1 * m[key] + (1.0 - beta1) * g
            v[key] = beta2 * v[key] + (1.0 - beta2) * (g * g)
            m_hat = m[key] / bias1
            v_hat = v[key] / bias2
            params[key] -= dtype_np.type(lr) * m_hat / (np.sqrt(v_hat) + dtype_np.type(adam_eps))
        if step % interval_steps == 0 or step == steps:
            loss_checkpoints.append(
                {
                    "step": int(step),
                    "lr": float(lr),
                    "interval_mean_batch_loss": float(interval_loss / max(1, interval_count)),
                    "grad_norm_before_clip": float(grad_norm),
                }
            )
            interval_loss = 0.0
            interval_count = 0

    train_seconds = float(time.perf_counter() - t0)
    return {
        "architecture": "gru",
        "hidden_dim": int(params["h0"].shape[0]),
        "window": int(W),
        "steps": int(steps),
        "batch_size": int(B),
        "steps_by_W_rule": {str(k): int(v) for k, v in STEPS_BY_W.items()},
        "windows_seen_total": int(steps * B),
        "token_prediction_supervisions_total": int(steps * B * W),
        "n_valid_offsets": int(n_offsets),
        "offsets_seed": int(offsets_seed),
        "optimizer": str(config["optimizer"]),
        "adam_beta1": beta1,
        "adam_beta2": beta2,
        "adam_eps": adam_eps,
        "lr_max": lr_max,
        "lr_min": lr_min,
        "warmup_steps": warmup,
        "lr_schedule": str(config["lr_schedule"]),
        "grad_clip_global_l2": clip,
        "n_steps_gradient_clipped": int(n_steps_clipped),
        "dtype": str(dtype_np),
        "evaluated_weights": str(config["evaluated_weights"]),
        "final_batch_loss": float(final_batch_loss),
        "running_mean_batch_loss": float(total_loss / steps),
        "last_grad_norm_before_clip": float(last_grad_norm),
        "max_grad_norm_before_clip": float(max_grad_norm),
        "last_lr": float(last_lr),
        "loss_checkpoints": loss_checkpoints,
        "train_seconds": train_seconds,
    }


def evaluate_model(
    params: Dict[str, np.ndarray],
    L: float,
    noise_sets: Dict[Tuple[float, int], np.ndarray],
    W: int,
) -> Dict[str, Any]:
    """
    对单个已训练模型，在 eta in {0.0,0.10,0.25}、k=0..12 上计算：
      - E[Delta_NN]、E[Delta_Bayes,inf]（无限视野）与 E[Delta_Bayes,W]（有限记忆：最近 min(k, W) 符号）
        及附记 E[Delta_Bayes,W-1]（训练最大上下文 min(k, W-1) 符号）；
      - 严格两项分解：
          总偏离 (Delta_NN - Delta_Bayes,inf)
          = 信息论截断误差 (Delta_Bayes,W - Delta_Bayes,inf)
          + 神经网络真实归纳偏置/超窗外推漂移 (Delta_NN - Delta_Bayes,W)；
      - 连续翻转阈值 k*_cont 及 delta_k*。
    """
    t0 = time.perf_counter()
    W = int(W)
    by_noise: Dict[str, Any] = {}
    for eta in NOISE_RATES:
        eta_key = f"{eta:.2f}"
        nn_curve: List[float] = []
        bayes_curve: List[float] = []
        bayes_w_curve: List[float] = []
        bayes_wm1_curve: List[float] = []
        nn_within_noise_std: List[float] = []
        for k in K_EVAL:
            if eta <= 0.0:
                prefixes = np.ones((1, int(k)), dtype=np.int64)
            else:
                prefixes = noise_sets[(float(eta), int(k))]
            delta_nn_vec, _ = gru_predict_delta_batch(params, prefixes)
            n1 = prefixes.sum(axis=1).astype(np.float64)
            n0 = float(k) - n1
            delta_bayes_vec = bayes_delta_from_counts(L, n1, n0)

            # 有限记忆贝叶斯：最近 min(k, W) 符号
            eff_w = min(int(k), W)
            pref_w = prefixes[:, -eff_w:] if eff_w > 0 else prefixes[:, :0]
            n1_w = pref_w.sum(axis=1).astype(np.float64)
            n0_w = float(eff_w) - n1_w
            delta_bayes_w_vec = bayes_delta_from_counts(L, n1_w, n0_w)

            # 附记：训练最大有效历史长度 min(k, W-1) 符号
            eff_wm1 = min(int(k), max(0, W - 1))
            pref_wm1 = prefixes[:, -eff_wm1:] if eff_wm1 > 0 else prefixes[:, :0]
            n1_wm1 = pref_wm1.sum(axis=1).astype(np.float64)
            n0_wm1 = float(eff_wm1) - n1_wm1
            delta_bayes_wm1_vec = bayes_delta_from_counts(L, n1_wm1, n0_wm1)

            nn_curve.append(float(np.mean(delta_nn_vec)))
            bayes_curve.append(float(np.mean(delta_bayes_vec)))
            bayes_w_curve.append(float(np.mean(delta_bayes_w_vec)))
            bayes_wm1_curve.append(float(np.mean(delta_bayes_wm1_vec)))
            nn_within_noise_std.append(float(np.std(delta_nn_vec, ddof=0)))
        nn_arr = np.asarray(nn_curve, dtype=np.float64)
        bayes_arr = np.asarray(bayes_curve, dtype=np.float64)
        bayes_w_arr = np.asarray(bayes_w_curve, dtype=np.float64)
        bayes_wm1_arr = np.asarray(bayes_wm1_curve, dtype=np.float64)
        diff_arr = nn_arr - bayes_arr
        trunc_err_w = bayes_w_arr - bayes_arr
        model_bias_w = nn_arr - bayes_w_arr
        trunc_err_wm1 = bayes_wm1_arr - bayes_arr
        model_bias_wm1 = nn_arr - bayes_wm1_arr
        if float(np.max(np.abs((trunc_err_w + model_bias_w) - diff_arr))) > 1e-12:
            raise RuntimeError("有限记忆贝叶斯两项分解恒等式校验失败")
        thr_nn = continuous_threshold(K_EVAL, nn_arr)
        thr_bayes = continuous_threshold(K_EVAL, bayes_arr)
        thr_bayes_w = continuous_threshold(K_EVAL, bayes_w_arr)
        kc_nn = thr_nn["kstar_cont"]
        kc_bayes = thr_bayes["kstar_cont"]
        kc_bayes_w = thr_bayes_w["kstar_cont"]
        delta_kstar = (
            float(kc_nn - kc_bayes) if (kc_nn is not None and kc_bayes is not None) else None
        )
        delta_kstar_vs_w = (
            float(kc_nn - kc_bayes_w) if (kc_nn is not None and kc_bayes_w is not None) else None
        )
        by_noise[eta_key] = {
            "eta": float(eta),
            "k": list(K_EVAL),
            "prefix_count_per_model": 1 if eta <= 0.0 else int(M_NOISE),
            "delta_nn": [float(x) for x in nn_arr],
            "delta_bayes": [float(x) for x in bayes_arr],
            "delta_bayes_W": [float(x) for x in bayes_w_arr],
            "delta_bayes_W_minus_1": [float(x) for x in bayes_wm1_arr],
            "signed_difference_curve": [float(x) for x in diff_arr],
            "info_truncation_error_W_curve": [float(x) for x in trunc_err_w],
            "model_inductive_bias_W_curve": [float(x) for x in model_bias_w],
            "info_truncation_error_Wm1_curve": [float(x) for x in trunc_err_wm1],
            "model_inductive_bias_Wm1_curve": [float(x) for x in model_bias_wm1],
            "within_noise_std_delta_nn": [float(x) for x in nn_within_noise_std],
            "D_signed_global_k0_8": float(np.mean(diff_arr[K_GLOBAL])),
            "D_signed_critical_k0_5": float(np.mean(diff_arr[K_CRITICAL])),
            "D_signed_all_k0_12": float(np.mean(diff_arr)),
            "D_trunc_W_global_k0_8": float(np.mean(trunc_err_w[K_GLOBAL])),
            "D_bias_W_global_k0_8": float(np.mean(model_bias_w[K_GLOBAL])),
            "D_trunc_W_all_k0_12": float(np.mean(trunc_err_w)),
            "D_bias_W_all_k0_12": float(np.mean(model_bias_w)),
            "D_trunc_Wm1_global_k0_8": float(np.mean(trunc_err_wm1[K_GLOBAL])),
            "D_bias_Wm1_global_k0_8": float(np.mean(model_bias_wm1[K_GLOBAL])),
            "D_bias_W_out_of_window_k_gt_W": (
                float(np.mean(model_bias_w[[k for k in K_EVAL if k > W]]))
                if any(k > W for k in K_EVAL) else 0.0
            ),
            "D_trunc_W_out_of_window_k_gt_W": (
                float(np.mean(trunc_err_w[[k for k in K_EVAL if k > W]]))
                if any(k > W for k in K_EVAL) else 0.0
            ),
            "threshold_nn": thr_nn,
            "threshold_bayes": thr_bayes,
            "threshold_bayes_W": thr_bayes_w,
            "kstar_cont_nn": kc_nn,
            "kstar_cont_bayes": kc_bayes,
            "kstar_cont_bayes_W": kc_bayes_w,
            "kstar_int_nn": thr_nn["kstar_int"],
            "kstar_int_bayes": thr_bayes["kstar_int"],
            "kstar_int_bayes_W": thr_bayes_w["kstar_int"],
            "delta_kstar": delta_kstar,
            "delta_kstar_vs_W": delta_kstar_vs_w,
        }
    eval_seconds = float(time.perf_counter() - t0)
    return {"by_noise": by_noise, "evaluation_seconds": eval_seconds}


# ---------------------------------------------------------------------------
# 五、单模型 worker（由主进程以独立 Python 子进程调用）
# ---------------------------------------------------------------------------
def run_single_model(W: int, L: int, seed_index: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    W = int(W)
    L = int(L)
    seed_index = int(seed_index)
    if seed_index < 0 or seed_index >= N_SEEDS:
        raise ValueError(f"seed_index 越界: {seed_index}")
    master_seed = int(MASTER_SEEDS[seed_index])
    corpus_seed = derive_seed(master_seed, W, L, 1)
    init_seed = derive_seed(master_seed, W, L, 2)
    offsets_seed = derive_seed(master_seed, W, L, 3)
    target_tokens = int(TARGET_TOKENS_BY_L[L])
    steps = int(STEPS_BY_W[W])

    t_gen = time.perf_counter()
    stream, corpus_meta = generate_stream_corpus(corpus_seed, float(L), EPS, target_tokens)
    gen_seconds = float(time.perf_counter() - t_gen)
    corpus_meta["generation_seconds"] = gen_seconds

    params = init_params(init_seed, hidden_dim=H_DIM, dtype=np.float32)
    train_info = train_gru(params, stream, W, steps, offsets_seed, TRAIN_CONFIG)
    # 训练结束立即释放语料内存，再做推理评估
    del stream
    noise_sets = make_noise_test_sets()
    eval_info = evaluate_model(params, float(L), noise_sets, W=W)
    worker_total = float(time.perf_counter() - t0)
    return {
        "W": int(W),
        "L": int(L),
        "seed_index": int(seed_index),
        "master_seed": master_seed,
        "seeds": {
            "master": master_seed,
            "corpus": int(corpus_seed),
            "init": int(init_seed),
            "offsets": int(offsets_seed),
        },
        "corpus": corpus_meta,
        "training": train_info,
        "evaluation": eval_info,
        "timings": {
            "corpus_generation_seconds": gen_seconds,
            "train_seconds": float(train_info["train_seconds"]),
            "evaluation_seconds": float(eval_info["evaluation_seconds"]),
            "worker_total_seconds": worker_total,
        },
    }


def worker_main(argv: Sequence[str]) -> int:
    """
    内部 worker 入口：argv = [W, L, seed_index, frag_json_path]。
    用独立文件分片回传结果，避免 Windows 受限环境下 multiprocessing 命名管道问题。
    """
    if len(argv) != 4:
        print("worker 参数错误: 需要 W L seed_index frag_path", file=sys.stderr)
        return 2
    W = int(argv[0])
    L = int(argv[1])
    seed_index = int(argv[2])
    frag_path = Path(argv[3])
    res = run_single_model(W, L, seed_index)
    payload = _to_builtin(res)
    bad = _find_nonfinite(payload)
    if bad:
        raise ValueError(f"worker 结果含非有限数值: {bad[:10]}")
    with frag_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False)
    return 0


# ---------------------------------------------------------------------------
# 六、JSON 安全转换、非有限检查与统计聚合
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


def agg_mean_std(values: Sequence[float]) -> Dict[str, Any]:
    """3 个独立种子间的均值与样本标准差（ddof=1），保留逐种子原始值。"""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size < 2:
        raise ValueError("聚合至少需要 2 个种子")
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "per_seed": [float(v) for v in arr],
        "n_seeds": int(arr.size),
        "std_ddof": 1,
    }


def agg_mean_std_maybe(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """允许 None 的阈值偏移聚合；若有缺失种子如实保留 null 与 n_valid。"""
    raw = [None if v is None else float(v) for v in values]
    valid = [v for v in raw if v is not None]
    if len(valid) != len(raw):
        return {
            "mean": None if not valid else float(np.mean(valid)),
            "std": None if len(valid) < 2 else float(np.std(valid, ddof=1)),
            "per_seed": raw,
            "n_seeds": int(len(raw)),
            "n_valid": int(len(valid)),
            "std_ddof": 1,
        }
    return agg_mean_std(valid)


def aggregate_results(raw_results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 (W,L) 聚合 3 个独立种子，生成 16 组完整网络与统计结果。"""
    by_key: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for res in raw_results:
        key = (int(res["W"]), int(res["L"]))
        by_key.setdefault(key, []).append(res)
    groups: List[Dict[str, Any]] = []
    for W in W_GRID:
        for L in L_GRID:
            seeds_res = sorted(by_key.get((int(W), int(L)), []), key=lambda r: int(r["seed_index"]))
            if len(seeds_res) != N_SEEDS:
                raise RuntimeError(f"(W={W}, L={L}) 模型数不等于 {N_SEEDS}: {len(seeds_res)}")
            by_noise: Dict[str, Any] = {}
            for eta in NOISE_RATES:
                eta_key = f"{eta:.2f}"
                nn_seed_curves = [
                    [float(x) for x in sr["evaluation"]["by_noise"][eta_key]["delta_nn"]]
                    for sr in seeds_res
                ]
                bayes_seed_curves = [
                    [float(x) for x in sr["evaluation"]["by_noise"][eta_key]["delta_bayes"]]
                    for sr in seeds_res
                ]
                bayes_w_seed_curves = [
                    [float(x) for x in sr["evaluation"]["by_noise"][eta_key]["delta_bayes_W"]]
                    for sr in seeds_res
                ]
                bayes_wm1_seed_curves = [
                    [float(x) for x in sr["evaluation"]["by_noise"][eta_key]["delta_bayes_W_minus_1"]]
                    for sr in seeds_res
                ]
                nn_mat = np.asarray(nn_seed_curves, dtype=np.float64)
                bayes_mat = np.asarray(bayes_seed_curves, dtype=np.float64)
                bayes_w_mat = np.asarray(bayes_w_seed_curves, dtype=np.float64)
                bayes_wm1_mat = np.asarray(bayes_wm1_seed_curves, dtype=np.float64)
                diff_mat = nn_mat - bayes_mat
                trunc_w_mat = bayes_w_mat - bayes_mat
                bias_w_mat = nn_mat - bayes_w_mat
                if nn_mat.shape != (N_SEEDS, len(K_EVAL)):
                    raise RuntimeError(f"曲线形状异常: W={W}, L={L}, eta={eta}")
                nn_mean = nn_mat.mean(axis=0)
                nn_std = nn_mat.std(axis=0, ddof=1)
                bayes_mean = bayes_mat.mean(axis=0)
                bayes_std = bayes_mat.std(axis=0, ddof=1)
                bayes_w_mean = bayes_w_mat.mean(axis=0)
                bayes_wm1_mean = bayes_wm1_mat.mean(axis=0)
                diff_mean = diff_mat.mean(axis=0)
                diff_std = diff_mat.std(axis=0, ddof=1)
                trunc_w_mean = trunc_w_mat.mean(axis=0)
                bias_w_mean = bias_w_mat.mean(axis=0)
                bias_w_std = bias_w_mat.std(axis=0, ddof=1)
                by_noise[eta_key] = {
                    "eta": float(eta),
                    "k": list(K_EVAL),
                    "prefix_count_per_model": 1 if eta <= 0.0 else int(M_NOISE),
                    "curve_nn": {
                        "mean": [float(x) for x in nn_mean],
                        "std": [float(x) for x in nn_std],
                        "per_seed": nn_seed_curves,
                        "std_ddof": 1,
                    },
                    "curve_bayes": {
                        "mean": [float(x) for x in bayes_mean],
                        "std": [float(x) for x in bayes_std],
                        "per_seed": bayes_seed_curves,
                        "std_ddof": 1,
                    },
                    "curve_bayes_W": {
                        "mean": [float(x) for x in bayes_w_mean],
                        "std": [0.0] * len(K_EVAL),
                        "note": "有限记忆精确贝叶斯：仅基于最近 min(k, W) 个符号计算后验",
                    },
                    "curve_bayes_W_minus_1": {
                        "mean": [float(x) for x in bayes_wm1_mean],
                        "std": [0.0] * len(K_EVAL),
                        "note": "训练最大有效历史长度贝叶斯：仅基于最近 min(k, W-1) 个符号计算后验",
                    },
                    "curve_info_truncation_W": {
                        "mean": [float(x) for x in trunc_w_mean],
                        "std": [0.0] * len(K_EVAL),
                    },
                    "curve_model_bias_W": {
                        "mean": [float(x) for x in bias_w_mean],
                        "std": [float(x) for x in bias_w_std],
                        "per_seed": [[float(x) for x in row] for row in bias_w_mat],
                        "std_ddof": 1,
                    },
                    "curve_signed_difference": {
                        "mean": [float(x) for x in diff_mean],
                        "std": [float(x) for x in diff_std],
                        "per_seed": [
                            [float(x) for x in row] for row in diff_mat
                        ],
                        "std_ddof": 1,
                    },
                    "D_signed_global_k0_8": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_signed_global_k0_8"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_trunc_W_global_k0_8": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_trunc_W_global_k0_8"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_bias_W_global_k0_8": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_bias_W_global_k0_8"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_trunc_W_all_k0_12": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_trunc_W_all_k0_12"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_bias_W_all_k0_12": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_bias_W_all_k0_12"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_trunc_Wm1_global_k0_8": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_trunc_Wm1_global_k0_8"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_bias_Wm1_global_k0_8": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_bias_Wm1_global_k0_8"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_bias_W_out_of_window_k_gt_W": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_bias_W_out_of_window_k_gt_W"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_trunc_W_out_of_window_k_gt_W": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_trunc_W_out_of_window_k_gt_W"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_signed_critical_k0_5": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_signed_critical_k0_5"]
                            for sr in seeds_res
                        ]
                    ),
                    "D_signed_all_k0_12": agg_mean_std(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["D_signed_all_k0_12"]
                            for sr in seeds_res
                        ]
                    ),
                    "kstar_cont_nn": agg_mean_std_maybe(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["kstar_cont_nn"]
                            for sr in seeds_res
                        ]
                    ),
                    "kstar_cont_bayes": agg_mean_std_maybe(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["kstar_cont_bayes"]
                            for sr in seeds_res
                        ]
                    ),
                    "kstar_int_nn": {
                        "per_seed": [
                            sr["evaluation"]["by_noise"][eta_key]["kstar_int_nn"]
                            for sr in seeds_res
                        ]
                    },
                    "kstar_int_bayes": {
                        "per_seed": [
                            sr["evaluation"]["by_noise"][eta_key]["kstar_int_bayes"]
                            for sr in seeds_res
                        ]
                    },
                    "delta_kstar": agg_mean_std_maybe(
                        [
                            sr["evaluation"]["by_noise"][eta_key]["delta_kstar"]
                            for sr in seeds_res
                        ]
                    ),
                    "threshold_nn_per_seed": [
                        sr["evaluation"]["by_noise"][eta_key]["threshold_nn"]
                        for sr in seeds_res
                    ],
                    "threshold_bayes_per_seed": [
                        sr["evaluation"]["by_noise"][eta_key]["threshold_bayes"]
                        for sr in seeds_res
                    ],
                }
            groups.append(
                {
                    "W": int(W),
                    "L": int(L),
                    "n_seeds": int(N_SEEDS),
                    "seeds": [
                        {
                            "seed_index": int(sr["seed_index"]),
                            "master_seed": int(sr["master_seed"]),
                            "corpus_seed": int(sr["seeds"]["corpus"]),
                            "init_seed": int(sr["seeds"]["init"]),
                            "offsets_seed": int(sr["seeds"]["offsets"]),
                        }
                        for sr in seeds_res
                    ],
                    "by_noise": by_noise,
                    "raw_seeds": seeds_res,
                    "training_summary": {
                        "steps_per_seed": [int(sr["training"]["steps"]) for sr in seeds_res],
                        "corpus_tokens_per_seed": [int(sr["corpus"]["total_tokens"]) for sr in seeds_res],
                        "F_cycles_per_seed": [int(sr["corpus"]["n_F_cycles"]) for sr in seeds_res],
                        "train_seconds_per_seed": [
                            float(sr["training"]["train_seconds"]) for sr in seeds_res
                        ],
                        "mean_train_seconds": float(
                            np.mean([float(sr["training"]["train_seconds"]) for sr in seeds_res])
                        ),
                        "running_mean_batch_loss_per_seed": [
                            float(sr["training"]["running_mean_batch_loss"]) for sr in seeds_res
                        ],
                    },
                }
            )
    return groups


# ---------------------------------------------------------------------------
# 七、终端汇总与核心发现计算
# ---------------------------------------------------------------------------
def _find_group(groups: Sequence[Dict[str, Any]], W: int, L: int) -> Dict[str, Any]:
    for g in groups:
        if int(g["W"]) == int(W) and int(g["L"]) == int(L):
            return g
    raise KeyError((W, L))


def _fmt_ms(entry: Dict[str, Any], digits: int = 3) -> str:
    if entry.get("mean") is None:
        return "N/A"
    return f"{entry['mean']:+.{digits}f}±{entry['std']:.{digits}f}"


def compute_highlights(groups: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """从 16 组聚合结果自动计算符号统计、极值、噪声效应与紧贴贝叶斯程度。"""
    eta_keys = [f"{e:.2f}" for e in NOISE_RATES]
    highlights: Dict[str, Any] = {"by_noise": {}, "noise_effect_eta0p25_minus_eta0p00": {}}
    for eta_key in eta_keys:
        entry: Dict[str, Any] = {}
        for region_key, region_label in (
            ("D_signed_global_k0_8", "global_k0_8"),
            ("D_signed_critical_k0_5", "critical_k0_5"),
            ("D_signed_all_k0_12", "all_k0_12"),
        ):
            vals = [
                (int(g["W"]), int(g["L"]), float(g["by_noise"][eta_key][region_key]["mean"]))
                for g in groups
            ]
            pos = [v for v in vals if v[2] > 0.0]
            neg = [v for v in vals if v[2] < 0.0]
            zero = [v for v in vals if v[2] == 0.0]
            most_pos = max(vals, key=lambda t: t[2])
            most_neg = min(vals, key=lambda t: t[2])
            max_abs = max(vals, key=lambda t: abs(t[2]))
            entry[region_label] = {
                "n_groups": len(vals),
                "n_positive": len(pos),
                "n_negative": len(neg),
                "n_exact_zero": len(zero),
                "n_abs_lt_0.05": int(sum(1 for v in vals if abs(v[2]) < 0.05)),
                "n_abs_lt_0.10": int(sum(1 for v in vals if abs(v[2]) < 0.10)),
                "mean_across_groups": float(np.mean([v[2] for v in vals])),
                "min_across_groups": float(most_neg[2]),
                "max_across_groups": float(most_pos[2]),
                "most_negative_resistance_inertia": {
                    "W": most_neg[0], "L": most_neg[1], "D_signed_mean": most_neg[2]
                },
                "most_positive_premature_collapse": {
                    "W": most_pos[0], "L": most_pos[1], "D_signed_mean": most_pos[2]
                },
                "max_abs_deviation": {
                    "W": max_abs[0], "L": max_abs[1], "D_signed_mean": max_abs[2]
                },
                "groups": [
                    {"W": w, "L": l, "D_signed_mean": val} for w, l, val in vals
                ],
            }
        dk_vals = []
        for g in groups:
            m = g["by_noise"][eta_key]["delta_kstar"]
            if m.get("mean") is not None:
                dk_vals.append((int(g["W"]), int(g["L"]), float(m["mean"])))
        if dk_vals:
            most_neg = min(dk_vals, key=lambda t: t[2])
            most_pos = max(dk_vals, key=lambda t: t[2])
            max_abs = max(dk_vals, key=lambda t: abs(t[2]))
            entry["delta_kstar"] = {
                "n_groups_with_value": len(dk_vals),
                "n_negative_premature_collapse": int(sum(1 for v in dk_vals if v[2] < 0.0)),
                "n_positive_resistance_inertia": int(sum(1 for v in dk_vals if v[2] > 0.0)),
                "n_exact_zero": int(sum(1 for v in dk_vals if v[2] == 0.0)),
                "most_negative_premature_collapse": {
                    "W": most_neg[0], "L": most_neg[1], "delta_kstar_mean": most_neg[2]
                },
                "most_positive_resistance_inertia": {
                    "W": most_pos[0], "L": most_pos[1], "delta_kstar_mean": most_pos[2]
                },
                "max_abs_deviation": {
                    "W": max_abs[0], "L": max_abs[1], "delta_kstar_mean": max_abs[2]
                },
                "groups": [
                    {"W": w, "L": l, "delta_kstar_mean": val} for w, l, val in dk_vals
                ],
            }
        # 符号一致性：D_global>0 ⇔ 提前崩塌；delta_k*<0 ⇔ 提前崩塌
        consistent = 0
        inconsistent_groups: List[Dict[str, Any]] = []
        for g in groups:
            dg = float(g["by_noise"][eta_key]["D_signed_global_k0_8"]["mean"])
            dk = g["by_noise"][eta_key]["delta_kstar"].get("mean")
            if dk is None:
                continue
            dk_f = float(dk)
            same_direction = (dg > 0.0 and dk_f < 0.0) or (dg < 0.0 and dk_f > 0.0)
            if same_direction:
                consistent += 1
            elif dg != 0.0 and dk_f != 0.0:
                inconsistent_groups.append(
                    {"W": int(g["W"]), "L": int(g["L"]), "D_global": dg, "delta_kstar": dk_f}
                )
        entry["sign_consistency_D_global_vs_delta_kstar"] = {
            "same_early_collapse_or_inertia_direction": int(consistent),
            "opposite_direction_nonzero": len(inconsistent_groups),
            "opposite_groups": inconsistent_groups,
        }
        highlights["by_noise"][eta_key] = entry

    for region_key in ("D_signed_global_k0_8", "D_signed_critical_k0_5"):
        diffs = []
        for g in groups:
            d0 = float(g["by_noise"]["0.00"][region_key]["mean"])
            d25 = float(g["by_noise"]["0.25"][region_key]["mean"])
            diffs.append((int(g["W"]), int(g["L"]), d0, d25, d25 - d0))
        highlights["noise_effect_eta0p25_minus_eta0p00"][region_key] = {
            "description": "D_signed(eta=0.25) - D_signed(eta=0.0); >0 means strong noise shifts toward premature collapse, <0 shifts toward resistance inertia",
            "n_positive": int(sum(1 for v in diffs if v[4] > 0.0)),
            "n_negative": int(sum(1 for v in diffs if v[4] < 0.0)),
            "n_exact_zero": int(sum(1 for v in diffs if v[4] == 0.0)),
            "mean_difference": float(np.mean([v[4] for v in diffs])),
            "groups": [
                {"W": w, "L": l, "D_eta0": d0, "D_eta025": d25, "difference": diff}
                for w, l, d0, d25, diff in diffs
            ],
        }
    return highlights


def build_anomaly_notes(
    grad_check: Dict[str, Any],
    groups: Sequence[Dict[str, Any]],
    highlights: Dict[str, Any],
    noise_meta: Dict[str, Any],
) -> List[str]:
    """生成如实说明方法边界、数据实况与任何异常/阴性的备注（不修饰任何数值）。"""
    actual_tokens_flat = [
        int(sr["corpus"]["total_tokens"]) for g in groups for sr in g["raw_seeds"]
    ]
    fcycles_flat = [int(sr["corpus"]["n_F_cycles"]) for g in groups for sr in g["raw_seeds"]]
    notes: List[str] = [
        (
            "全部数值均由 experiments/boss1_window_noise.py 真实执行生成；训练权重为 float32，"
            f"float64 中心差分梯度自检最大相对误差={grad_check['max_rel_error']:.6e}"
            f"（tolerance={GRAD_CHECK_TOL:.1e}, passed={grad_check['passed']}）；最终推理为 float64。"
        ),
        (
            "流式语料每个模型独立生成（corpus_seed 由 SeedSequence 从 master_seed、W、L 派生），"
            f"48 个模型实际 token 数范围 [{min(actual_tokens_flat)}, {max(actual_tokens_flat)}]，"
            f"F 轨迹数范围 [{min(fcycles_flat)}, {max(fcycles_flat)}]；"
            "各 L 的目标 token 数为 L=10:600000, L=50:600000, L=200:1500000, L=1000:4000000。"
            "轨迹保持完整（末端 X），未做截断，故实际 token 数可略高于目标。"
        ),
        (
            f"含噪测试集固定且跨全部 48 个模型与 3 个种子共享：eta in {{0.10,0.25}}、"
            f"每个 k=0..12 使用 SeedSequence([{NOISE_TEST_BASE_SEED}, round(100*eta), k]) 生成 "
            f"M={M_NOISE} 条独立翻转前缀（P(1)=1-eta, P(0)=eta）；k=0 时 200 条均为空前缀；"
            "eta=0.0 使用单条无噪裸前缀 1^k。"
        ),
        (
            "D_signed 为 Δ_NN - Δ_Bayes：正值=提前崩塌（比贝叶斯更早倒向失败），"
            "负值=抗翻转惯性（比贝叶斯更顽固地留在存续侧）；δk* = k*_{cont,NN} - k*_{cont,Bayes} "
            "符号相反（δk*<0 为提前崩塌，δk*>0 为抗翻转惯性）。"
            "k*_cont 定义为整数 k=0..12 上平均 Δ 曲线首个由负转非负区间的线性插值零点；"
            "若 Δ(0)>=0 约定 k*_cont=0；若全区间未穿越则记为 null。"
        ),
        (
            "Δ(0)=Δ(k=0) 对所有模型均由 h0 直接输出；插值阈值使用模型/贝叶斯在 k=0..12 的平均曲线，"
            "含噪均值先在每条模型的 M=200 条前缀上对 Δ 求平均，再在 3 个种子间求均值与样本标准差（ddof=1）。"
        ),
        (
            "窗口与评估范围关系：训练窗口长度 W 的最远监督位置为 k=W-1（即训练时最多使用 W-1 个前缀 token），"
            "因此 k>=W 属于超窗外推。评估 k=0..12 时：W=4 在 k>=4 外推，W=8 在 k>=8 外推；"
            "W=16（窗口上限 k=15）与 W=32（k=31）的 k=0..12 全部位于训练窗口内。"
            "图 2 中 W=16 子图的 k=W-1=15 超出评估范围 0..12，为满足“标出训练窗口上限垂线”的要求，"
            "该子图横轴在 0..12 数据区外向右延伸并在 k=15 处绘制垂线（数据曲线仍只到 k=12）。"
        ),
        (
            "训练配置：batch_size=512，steps_by_W={4:6000, 8:4500, 16:3000, 32:2200}，"
            f"lr_max={TRAIN_CONFIG['lr_max']}, lr_min={TRAIN_CONFIG['lr_min']}, "
            f"warmup={TRAIN_CONFIG['warmup_steps']}, grad_clip_global_l2={TRAIN_CONFIG['grad_clip_global_l2']}, "
            "Adam(beta1=0.9,beta2=0.999,eps=1e-8)；每步独立均匀抽取 B 个窗口起点；"
            "评估权重为最后一次 Adam 更新后的原始权重，未使用 EMA、权重平均、集成或后处理。"
        ),
        (
            "训练损失为 B×W 个位置的交叉熵均值；梯度裁剪按全局 L2 范数执行。"
            "所有 48 个模型均无 NaN/Inf；JSON 已递归检查有限性。"
        ),
    ]
    for eta_key in ("0.00", "0.10", "0.25"):
        gstat = highlights["by_noise"][eta_key]["global_k0_8"]
        cstat = highlights["by_noise"][eta_key]["critical_k0_5"]
        dstat = highlights["by_noise"][eta_key].get("delta_kstar", {})
        notes.append(
            f"实测符号统计（eta={eta_key}，16 组均值）：全局区 D_signed 正/负/零 = "
            f"{gstat['n_positive']}/{gstat['n_negative']}/{gstat['n_exact_zero']}，"
            f"极值 [{gstat['min_across_groups']:+.4f}, {gstat['max_across_groups']:+.4f}]；"
            f"临界窗正/负/零 = {cstat['n_positive']}/{cstat['n_negative']}/{cstat['n_exact_zero']}；"
            f"δk* 负(提前崩塌)/正(惯性)/零 = "
            f"{dstat.get('n_negative_premature_collapse', 'N/A')}/"
            f"{dstat.get('n_positive_resistance_inertia', 'N/A')}/"
            f"{dstat.get('n_exact_zero', 'N/A')}。"
        )
    # 曲线单调性与穿越诊断
    nonmono_cases: List[str] = []
    nonmono_bayes_cases: List[str] = []
    max_dip_nn = 0.0
    max_dip_bayes = 0.0
    for g in groups:
        for eta_key, ed in g["by_noise"].items():
            curve = np.asarray(ed["curve_nn"]["mean"], dtype=np.float64)
            curve_b = np.asarray(ed["curve_bayes"]["mean"], dtype=np.float64)
            diff_nn = np.diff(curve)
            diff_b = np.diff(curve_b)
            if np.any(diff_nn < -1e-9):
                nonmono_cases.append(f"(W={g['W']},L={g['L']},eta={eta_key})")
                max_dip_nn = min(max_dip_nn, float(np.min(diff_nn)))
            if np.any(diff_b < -1e-9):
                nonmono_bayes_cases.append(f"(W={g['W']},L={g['L']},eta={eta_key})")
                max_dip_bayes = min(max_dip_bayes, float(np.min(diff_b)))
    if nonmono_cases:
        notes.append(
            f"非单调性如实记录（未做任何平滑）：16 组×3 噪声档的 3 种子平均 Delta_NN(k) 曲线中，"
            f"有 {len(nonmono_cases)}/48 条存在至少一处下降段（单步最大降幅 {max_dip_nn:+.4f}）；"
            f"同一固定测试集下精确贝叶斯平均曲线亦有 {len(nonmono_bayes_cases)}/48 条存在小幅下降"
            f"（单步最大降幅 {max_dip_bayes:+.4f}），这是因为每个 (eta,k) 独立抽取 M=200 条前缀，"
            "有限测试集期望本身随 k 有抽样波动；NN 的非单调段同时可能包含模型自身动力学因素。"
            "涉及组别（前 20 个）："
            + "、".join(nonmono_cases[:20])
            + (" 等" if len(nonmono_cases) > 20 else "")
        )
    else:
        notes.append("全部 48 条 3 种子平均 Delta_NN(k) 曲线在 k=0..12 上逐点非递减（无下降段）。")
    n_missing_cross = 0
    for g in groups:
        for eta_key, ed in g["by_noise"].items():
            if ed["kstar_cont_nn"]["mean"] is None or ed["delta_kstar"]["mean"] is None:
                n_missing_cross += 1
    notes.append(
        f"阈值缺失情况：16 组 × 3 噪声档中，k*_cont_NN 或 δk* 无法在 k=0..12 定义（null）的组数为 {n_missing_cross}。"
    )
    # 噪声放大/缩小效应补充
    for region_key in ("D_signed_global_k0_8", "D_signed_critical_k0_5"):
        eff = highlights["noise_effect_eta0p25_minus_eta0p00"][region_key]
        notes.append(
            f"强噪相对无噪变化（{region_key}, eta=0.25 减 eta=0.0）：正变化 {eff['n_positive']} 组，"
            f"负变化 {eff['n_negative']} 组，0 变化 {eff['n_exact_zero']} 组，平均差 {eff['mean_difference']:+.4f}；"
            "如实保留正负号，不将其强制解释为单向放大。"
        )
    return notes


def print_summary(groups: Sequence[Dict[str, Any]], highlights: Dict[str, Any]) -> None:
    print("\n" + "=" * 138)
    print("16 组偏离汇总表（mean±std，3 个独立种子，ddof=1；D_signed=平均(Δ_NN-Δ_Bayes)；负=抗翻转惯性，正=提前崩塌；δk*=k*_cont_NN-k*_cont_Bayes，负=提前崩塌）")
    print("=" * 138)
    header = (
        f"{'W':>3} {'L':>4} | "
        f"{'D_glob η=0':>15} {'D_crit η=0':>15} {'δk* η=0':>14} | "
        f"{'D_glob η=.10':>15} | "
        f"{'D_glob η=.25':>15} {'D_crit η=.25':>15} {'δk* η=.25':>14}"
    )
    print(header)
    print("-" * 138)
    for W in W_GRID:
        for L in L_GRID:
            g = _find_group(groups, W, L)
            dg0 = g["by_noise"]["0.00"]["D_signed_global_k0_8"]
            dc0 = g["by_noise"]["0.00"]["D_signed_critical_k0_5"]
            dk0 = g["by_noise"]["0.00"]["delta_kstar"]
            dg10 = g["by_noise"]["0.10"]["D_signed_global_k0_8"]
            dg25 = g["by_noise"]["0.25"]["D_signed_global_k0_8"]
            dc25 = g["by_noise"]["0.25"]["D_signed_critical_k0_5"]
            dk25 = g["by_noise"]["0.25"]["delta_kstar"]
            print(
                f"{W:3d} {L:4d} | "
                f"{_fmt_ms(dg0, 3):>15} {_fmt_ms(dc0, 3):>15} {_fmt_ms(dk0, 3):>14} | "
                f"{_fmt_ms(dg10, 3):>15} | "
                f"{_fmt_ms(dg25, 3):>15} {_fmt_ms(dc25, 3):>15} {_fmt_ms(dk25, 3):>14}"
            )
    print("-" * 138)
    print("核心发现（严格由实测数据自动统计，不预设阳性/阴性结论）：")
    for eta_key in ("0.00", "0.10", "0.25"):
        h = highlights["by_noise"][eta_key]
        gstat = h["global_k0_8"]
        cstat = h["critical_k0_5"]
        dstat = h.get("delta_kstar", {})
        neg_ext = gstat["most_negative_resistance_inertia"]
        pos_ext = gstat["most_positive_premature_collapse"]
        if gstat["n_negative"] > 0:
            neg_phrase = (
                f"最小D/最强惯性=W{neg_ext['W']},L{neg_ext['L']}({neg_ext['D_signed_mean']:+.4f})"
            )
        else:
            neg_phrase = f"无负值（最小D=W{neg_ext['W']},L{neg_ext['L']}({neg_ext['D_signed_mean']:+.4f})）"
        if gstat["n_positive"] > 0:
            pos_phrase = (
                f"最大D/最强崩塌=W{pos_ext['W']},L{pos_ext['L']}({pos_ext['D_signed_mean']:+.4f})"
            )
        else:
            pos_phrase = f"无正值（最大D=W{pos_ext['W']},L{pos_ext['L']}({pos_ext['D_signed_mean']:+.4f})）"
        print(
            f"  η={eta_key}: 全局区 D 正/负/零={gstat['n_positive']}/{gstat['n_negative']}/{gstat['n_exact_zero']}，"
            f"范围[{gstat['min_across_groups']:+.4f},{gstat['max_across_groups']:+.4f}]，"
            f"|D|<0.05 组数={gstat['n_abs_lt_0.05']}；"
            f"{neg_phrase}；{pos_phrase}；"
            f"临界窗 D 正/负/零={cstat['n_positive']}/{cstat['n_negative']}/{cstat['n_exact_zero']}"
        )
        if dstat:
            dn = dstat["most_negative_premature_collapse"]
            dp = dstat["most_positive_resistance_inertia"]
            if dstat["n_negative_premature_collapse"] > 0:
                dn_phrase = f"最小δk*/最强提前=W{dn['W']},L{dn['L']}({dn['delta_kstar_mean']:+.4f})"
            else:
                dn_phrase = f"无负值（最小δk*=W{dn['W']},L{dn['L']}({dn['delta_kstar_mean']:+.4f})）"
            if dstat["n_positive_resistance_inertia"] > 0:
                dp_phrase = f"最大δk*/最强惯性=W{dp['W']},L{dp['L']}({dp['delta_kstar_mean']:+.4f})"
            else:
                dp_phrase = f"无正值（最大δk*=W{dp['W']},L{dp['L']}({dp['delta_kstar_mean']:+.4f})）"
            print(
                f"          δk* 负/正/零={dstat['n_negative_premature_collapse']}/"
                f"{dstat['n_positive_resistance_inertia']}/{dstat['n_exact_zero']}，"
                f"{dn_phrase}；{dp_phrase}"
            )
    for region_key in ("D_signed_global_k0_8", "D_signed_critical_k0_5"):
        eff = highlights["noise_effect_eta0p25_minus_eta0p00"][region_key]
        print(
            f"  强噪-无噪变化（{region_key}）: 正/负/零={eff['n_positive']}/{eff['n_negative']}/{eff['n_exact_zero']}，"
            f"平均差={eff['mean_difference']:+.4f}"
        )
    print("=" * 138)


# ---------------------------------------------------------------------------
# 八、学术级绘图（300 dpi PNG + 矢量 PDF，双语标注）
# ---------------------------------------------------------------------------
def _setup_matplotlib() -> Tuple[Any, Any, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 11,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 9.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    return plt, TwoSlopeNorm, Line2D


def png_dimensions(path: Path) -> Tuple[int, int]:
    with path.open("rb") as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"PNG 文件头异常: {path}")
    width, height = struct.unpack(">II", head[16:24])
    return int(width), int(height)


def _load_group_matrices(
    groups: Sequence[Dict[str, Any]],
    eta_key: str,
    metric_key: str = "D_signed_global_k0_8",
) -> Tuple[np.ndarray, np.ndarray]:
    mean_mat = np.empty((len(W_GRID), len(L_GRID)), dtype=np.float64)
    std_mat = np.empty((len(W_GRID), len(L_GRID)), dtype=np.float64)
    for i, W in enumerate(W_GRID):
        for j, L in enumerate(L_GRID):
            g = _find_group(groups, W, L)
            entry = g["by_noise"][eta_key][metric_key]
            mean_mat[i, j] = float(entry["mean"])
            std_mat[i, j] = float(entry["std"])
    return mean_mat, std_mat


def make_heatmap_figure(groups: Sequence[Dict[str, Any]], png_path: Path, pdf_path: Path) -> Dict[str, Any]:
    plt, TwoSlopeNorm, _Line2D = _setup_matplotlib()
    mean0_tot, std0_tot = _load_group_matrices(groups, "0.00", "D_signed_global_k0_8")
    mean0_tr, std0_tr = _load_group_matrices(groups, "0.00", "D_trunc_W_global_k0_8")
    mean0_bi, std0_bi = _load_group_matrices(groups, "0.00", "D_bias_W_global_k0_8")
    mean25_tot, std25_tot = _load_group_matrices(groups, "0.25", "D_signed_global_k0_8")
    mean25_tr, std25_tr = _load_group_matrices(groups, "0.25", "D_trunc_W_global_k0_8")
    mean25_bi, std25_bi = _load_group_matrices(groups, "0.25", "D_bias_W_global_k0_8")

    vmax = float(
        max(
            np.max(np.abs(mean0_tot)), np.max(np.abs(mean0_tr)), np.max(np.abs(mean0_bi)),
            np.max(np.abs(mean25_tot)), np.max(np.abs(mean25_tr)), np.max(np.abs(mean25_bi)),
        )
    )
    if not math.isfinite(vmax) or vmax <= 0.0:
        vmax = 1.0
    vmax_plot = vmax * 1.04
    norm = TwoSlopeNorm(vmin=-vmax_plot, vcenter=0.0, vmax=vmax_plot)
    cmap = plt.get_cmap("RdBu_r")

    fig, axes = plt.subplots(2, 3, figsize=(18.6, 10.0), layout="constrained")
    fig.suptitle(
        "Boss 1 偏离度严格分解：总偏离 = 信息论截断误差（有限记忆 Bayes）+ 神经网络真实归纳偏置/超窗漂移\n"
        "Exact Decomposition ($k=0\\ldots8$): $(\\Delta_{\\mathrm{NN}}-\\Delta_{\\mathrm{Bayes},\\infty}) = "
        "(\\Delta_{\\mathrm{Bayes},W}-\\Delta_{\\mathrm{Bayes},\\infty}) + (\\Delta_{\\mathrm{NN}}-\\Delta_{\\mathrm{Bayes},W})$",
        fontsize=14.0,
        fontweight="bold",
    )
    panel_specs = [
        (axes[0, 0], mean0_tot, std0_tot, False, "(a) η=0.0 总偏离 $\\Delta_{\\mathrm{NN}}-\\Delta_{\\mathrm{Bayes},\\infty}$"),
        (axes[0, 1], mean0_tr, std0_tr, True, "(b) η=0.0 信息截断 $\\Delta_{\\mathrm{Bayes},W}-\\Delta_{\\mathrm{Bayes},\\infty}$"),
        (axes[0, 2], mean0_bi, std0_bi, False, "(c) η=0.0 模型归纳偏置 $\\Delta_{\\mathrm{NN}}-\\Delta_{\\mathrm{Bayes},W}$"),
        (axes[1, 0], mean25_tot, std25_tot, False, "(d) η=0.25 总偏离 $\\Delta_{\\mathrm{NN}}-\\Delta_{\\mathrm{Bayes},\\infty}$"),
        (axes[1, 1], mean25_tr, std25_tr, True, "(e) η=0.25 信息截断 $\\Delta_{\\mathrm{Bayes},W}-\\Delta_{\\mathrm{Bayes},\\infty}$"),
        (axes[1, 2], mean25_bi, std25_bi, False, "(f) η=0.25 模型归纳偏置 $\\Delta_{\\mathrm{NN}}-\\Delta_{\\mathrm{Bayes},W}$"),
    ]
    im = None
    x_edges = np.arange(len(L_GRID) + 1, dtype=np.float64) - 0.5
    y_edges = np.arange(len(W_GRID) + 1, dtype=np.float64) - 0.5
    for ax, mat, std_mat, is_exact, title in panel_specs:
        im = ax.pcolormesh(
            x_edges, y_edges, mat, cmap=cmap, norm=norm,
            shading="flat", edgecolors="white", linewidth=1.6,
        )
        ax.set_xticks(np.arange(len(L_GRID)))
        ax.set_xticklabels([f"L={L}" for L in L_GRID])
        ax.set_yticks(np.arange(len(W_GRID)))
        ax.set_yticklabels([f"W={W}" for W in W_GRID])
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[0], y_edges[-1])
        ax.set_xlabel("存续均值 L")
        ax.set_ylabel("训练窗口 W")
        ax.set_title(title, pad=8, fontsize=11.2, fontweight="bold")
        for i in range(len(W_GRID)):
            for j in range(len(L_GRID)):
                val = float(mat[i, j])
                sd = float(std_mat[i, j])
                txt = f"{val:+.3f}" if is_exact else f"{val:+.3f}\n±{sd:.3f}"
                tc = "white" if abs(val) > 0.55 * vmax_plot else "#111827"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.8, color=tc, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.015, shrink=0.92)
    cbar.solids.set_rasterized(False)
    cbar.set_label("带符号差值（蓝 < 0 偏保守 / 红 > 0 偏提前翻转）", fontsize=10.8)
    fig.supxlabel(
        f"共用对称色阶 vmax = ±{vmax_plot:.4f}；中列为解析有限记忆截断误差（仅 W < max(K)=8 处非零），右列为剥离信息截断后的神经网络真实归纳偏置/超窗漂移。",
        fontsize=10.0,
    )
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    return {
        "png_path": str(png_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "pdf_path": str(pdf_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "figsize_inches": [18.6, 10.0],
        "dpi": 300,
        "mean_matrices": {
            "eta_0.00_total": mean0_tot.tolist(),
            "eta_0.00_trunc_W": mean0_tr.tolist(),
            "eta_0.00_bias_W": mean0_bi.tolist(),
            "eta_0.25_total": mean25_tot.tolist(),
            "eta_0.25_trunc_W": mean25_tr.tolist(),
            "eta_0.25_bias_W": mean25_bi.tolist(),
        },
        "std_matrices": {
            "eta_0.00_total": std0_tot.tolist(),
            "eta_0.00_bias_W": std0_bi.tolist(),
            "eta_0.25_total": std25_tot.tolist(),
            "eta_0.25_bias_W": std25_bi.tolist(),
        },
        "shared_symmetric_vmax": float(vmax_plot),
        "metric_key": "D_signed_global_k0_8_decomposed",
        "cmap": "RdBu_r",
    }


def make_noise_curves_figure(
    groups: Sequence[Dict[str, Any]],
    png_path: Path,
    pdf_path: Path,
) -> Dict[str, Any]:
    plt, _TwoSlopeNorm, Line2D = _setup_matplotlib()
    panels = [(4, 200), (4, 1000), (16, 200), (16, 1000)]
    colors = {0.0: "#3E6C8E", 0.10: "#4F9A8A", 0.25: "#C07A66"}
    noise_styles = {
        0.0: {"marker": "o", "label": "η=0.0"},
        0.10: {"marker": "s", "label": "η=0.10"},
        0.25: {"marker": "^", "label": "η=0.25"},
    }
    k_arr = np.asarray(K_EVAL, dtype=np.int64)

    # 先计算统一 y 轴范围（包含所有均值与 ±1σ 带），便于跨子图比较且不裁切任何曲线
    all_y: List[float] = [0.0]
    for W, L in panels:
        g = _find_group(groups, W, L)
        for eta in NOISE_RATES:
            ek = f"{eta:.2f}"
            nn_mean = np.asarray(g["by_noise"][ek]["curve_nn"]["mean"], dtype=np.float64)
            nn_std = np.asarray(g["by_noise"][ek]["curve_nn"]["std"], dtype=np.float64)
            b_mean = np.asarray(g["by_noise"][ek]["curve_bayes"]["mean"], dtype=np.float64)
            all_y.extend((nn_mean - nn_std).tolist())
            all_y.extend((nn_mean + nn_std).tolist())
            all_y.extend(b_mean.tolist())
    y_min_data, y_max_data = min(all_y), max(all_y)
    y_span = max(0.5, y_max_data - y_min_data)
    y_lim = (y_min_data - 0.08 * y_span, y_max_data + 0.12 * y_span)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout="constrained")
    fig.suptitle(
        "拓展第一关 Boss 1：无噪/含噪裸前缀下 GRU 与精确贝叶斯的 Δ(k) 曲线及超窗外推\n"
        "Noiseless vs Noisy Bare Prefixes: GRU ($H=16$, $n_{\\mathrm{seeds}}=3$, mean ± 1σ) vs Exact Infinite-Horizon Bayes",
        fontsize=14.5,
        fontweight="bold",
    )
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    window_line_info: Dict[str, Any] = {}
    for idx, (W, L) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        g = _find_group(groups, W, L)
        extend_for_window_line = (W - 1) > max(K_EVAL)
        x_right = float(max(K_EVAL)) + 0.45
        if extend_for_window_line:
            x_right = float(W - 1) + 0.9
        if extend_for_window_line:
            ax.axvspan(float(max(K_EVAL)) + 0.5, x_right, color="#F3F4F6", zorder=0)
            ax.text(
                float(max(K_EVAL)) + 0.5 + 0.5 * (x_right - float(max(K_EVAL)) - 0.5),
                y_lim[1] - 0.13 * (y_lim[1] - y_lim[0]),
                "评估区外\nBeyond eval k≤12",
                ha="center",
                va="top",
                fontsize=8.8,
                color="#6B7280",
            )
        # Δ=0 翻转水平线
        ax.axhline(0.0, color="#374151", linestyle="--", linewidth=1.2, zorder=1)
        for eta in NOISE_RATES:
            ek = f"{eta:.2f}"
            color = colors[eta]
            nn_mean = np.asarray(g["by_noise"][ek]["curve_nn"]["mean"], dtype=np.float64)
            nn_std = np.asarray(g["by_noise"][ek]["curve_nn"]["std"], dtype=np.float64)
            b_mean = np.asarray(g["by_noise"][ek]["curve_bayes"]["mean"], dtype=np.float64)
            bw_mean = np.asarray(g["by_noise"][ek]["curve_bayes_W"]["mean"], dtype=np.float64)
            ax.fill_between(
                k_arr,
                nn_mean - nn_std,
                nn_mean + nn_std,
                color=color,
                alpha=0.16,
                linewidth=0.0,
                zorder=2,
            )
            ax.plot(
                k_arr,
                nn_mean,
                color=color,
                linestyle="-",
                linewidth=2.0,
                marker=noise_styles[eta]["marker"],
                markersize=5.2,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=f"GRU 实测均值 ±1σ（$\\eta={eta:.2f}$）",
                zorder=4,
            )
            ax.plot(
                k_arr,
                b_mean,
                color=color,
                linestyle=(0, (5.0, 3.0)),
                linewidth=1.7,
                alpha=0.90,
                label=f"无限视野 Bayes $\\Delta_{{\\infty}}$（$\\eta={eta:.2f}$）",
                zorder=3,
            )
            if W <= max(K_EVAL):
                ax.plot(
                    k_arr,
                    bw_mean,
                    color=color,
                    linestyle="-.",
                    linewidth=1.5,
                    alpha=0.92,
                    zorder=3.5,
                )
        if W <= max(K_EVAL):
            ax.axvspan(float(W), x_right, color="#FFF7ED", alpha=0.65, zorder=0)
        # 训练窗口上限垂线 k=W-1
        wl_x = float(W - 1)
        ax.axvline(
            wl_x,
            color="#6B7280",
            linestyle=":",
            linewidth=1.8,
            zorder=5,
        )
        if extend_for_window_line:
            ax.text(
                wl_x - 0.15,
                y_lim[0] + 0.06 * (y_lim[1] - y_lim[0]),
                f"训练窗口上限\n$k=W-1={W-1}$\n（超出评估区）",
                ha="right",
                va="bottom",
                fontsize=8.8,
                color="#4B5563",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D1D5DB", "alpha": 0.9},
            )
        else:
            ax.text(
                wl_x + 0.16,
                y_lim[0] + 0.06 * (y_lim[1] - y_lim[0]),
                f"训练窗口上限\n$k=W-1={W-1}$",
                ha="left",
                va="bottom",
                fontsize=8.8,
                color="#4B5563",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D1D5DB", "alpha": 0.9},
            )
        ticks = list(K_EVAL)
        if extend_for_window_line:
            ticks = ticks + [W - 1]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlim(-0.45, x_right)
        ax.set_ylim(*y_lim)
        ax.set_xlabel("裸前缀长度 $k$（Bare prefix length $k$）")
        ax.set_ylabel("带符号对数后验赔率 $\\Delta = \\ln((1-p_0)/p_0)$")
        regime = "超窗外推区 $k \\geq W$ 已覆盖" if W <= 12 else "全部 $k=0\\ldots12$ 在训练窗内（$k<W$）"
        ax.set_title(
            f"{panel_labels[idx]} $W={W},\\ L={L}$：{regime}\n"
            f"GRU vs Exact Bayes under η ∈ {{0.0, 0.10, 0.25}}",
            fontsize=11.8,
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.25, linestyle=":", linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#4B5563")
        window_line_info[f"W={W},L={L}"] = {
            "W_minus_1": W - 1,
            "within_plotted_k_range_0_12": bool(W - 1 <= max(K_EVAL)),
            "axis_extended_to_show_window_line": bool(extend_for_window_line),
            "displayed_xlim": [-0.45, x_right],
        }
    # 图例放在子图下方（不遮挡任何曲线）
    handles: List[Any] = []
    for eta in NOISE_RATES:
        c = colors[eta]
        m = noise_styles[eta]["marker"]
        handles.append(
            Line2D(
                [0], [0], color=c, linestyle="-", linewidth=2.0,
                marker=m, markersize=5.5, markerfacecolor=c, markeredgecolor="white",
                label=f"GRU $\\eta={eta:.2f}$（实线+阴影=3种子均值±1σ）",
            )
        )
        handles.append(
            Line2D(
                [0], [0], color=c, linestyle=(0, (5.0, 3.0)), linewidth=1.8,
                label=f"Bayes 精确 $\\eta={eta:.2f}$（虚线）",
            )
        )
    handles.extend(
        [
            Line2D([0], [0], color="#4B5563", linestyle="-.", linewidth=1.6, label="有限记忆 Bayes $\\Delta_{\\mathrm{Bayes},W}$（点划线）"),
            Line2D([0], [0], color="#374151", linestyle="--", linewidth=1.2, label="翻转水平线 $\\Delta=0$"),
            Line2D([0], [0], color="#6B7280", linestyle=":", linewidth=1.8, label="训练窗口上限 $k=W-1$（淡橙区 $k>W$ 为超窗未见梯度区）"),
        ]
    )
    note_text = (
        "注：阴影带为 3 个独立随机种子的均值 ± 1σ（ddof=1）；虚线为无限视野精确贝叶斯解析均值"
        "（含噪情形为固定 M=200 条前缀上的均值）。\n"
        "负值偏向存续侧（0 多），正值偏向失败侧；W=16 两图评估 k=0..12 全部位于训练窗口内，"
        "右侧灰区仅用于展示 k=W-1=15 垂线。"
    )
    legend = fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        framealpha=0.96,
        columnspacing=1.2,
        handlelength=2.8,
        title=note_text,
        title_fontsize=9.3,
    )
    legend.get_title().set_ha("center")
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    return {
        "png_path": str(png_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "pdf_path": str(pdf_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "figsize_inches": [15.0, 11.0],
        "dpi": 300,
        "panels": [{"W": W, "L": L} for W, L in panels],
        "shared_ylim": [float(y_lim[0]), float(y_lim[1])],
        "window_line_info": window_line_info,
    }


def verify_figure_outputs(
    figure_meta: Dict[str, Any],
    png_path: Path,
    pdf_path: Path,
) -> Dict[str, Any]:
    if not png_path.is_file() or not pdf_path.is_file():
        raise RuntimeError(f"图文件缺失: {png_path} / {pdf_path}")
    w, h = png_dimensions(png_path)
    expected_w = int(round(float(figure_meta["figsize_inches"][0]) * 300))
    expected_h = int(round(float(figure_meta["figsize_inches"][1]) * 300))
    if [w, h] != [expected_w, expected_h]:
        raise RuntimeError(
            f"PNG 像素尺寸异常: {png_path} 实际=({w},{h}), 期望=({expected_w},{expected_h})"
        )
    pdf_bytes = pdf_path.read_bytes()
    if not pdf_bytes.startswith(b"%PDF-"):
        raise RuntimeError(f"PDF 文件头异常: {pdf_path}")
    contains_raster = b"/Subtype /Image" in pdf_bytes or b"/Subtype/Image" in pdf_bytes
    if contains_raster:
        raise RuntimeError(f"PDF 中检测到栅格图像对象，非纯矢量: {pdf_path}")
    return {
        "png_bytes": int(png_path.stat().st_size),
        "png_pixels": [int(w), int(h)],
        "png_expected_pixels": [expected_w, expected_h],
        "png_dpi": 300,
        "pdf_bytes": int(pdf_path.stat().st_size),
        "pdf_header_ok": True,
        "pdf_contains_raster_images": bool(contains_raster),
    }


# ---------------------------------------------------------------------------
# 九、主流程：梯度自检 -> 多子进程并行网格 -> 聚合 -> 绘图 -> JSON -> 汇总
# ---------------------------------------------------------------------------
def main() -> int:
    t_program = time.perf_counter()
    deadline = t_program + TOTAL_TIME_BUDGET_SECONDS
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("拓展第一关 Boss 1：有限视野与噪声干扰下的神经网络偏离战")
    print(
        f"网格 W∈{W_GRID} × L∈{L_GRID} × {N_SEEDS} 种子 = {len(W_GRID)*len(L_GRID)*N_SEEDS} 个 GRU 模型；"
        f"噪声 η∈{NOISE_RATES}，k=0..12，M={M_NOISE}；总时长护栏 < {TOTAL_TIME_BUDGET_SECONDS/60:.0f} 分钟"
    )
    print("=" * 100, flush=True)

    # 1) 启动前 float64 中心差分梯度自检（仅一次）
    print("\n[1/5] 启动前 float64 中心差分梯度自检（全部 1027 个标量参数，T=12）...", flush=True)
    grad_check = finite_difference_gradient_check()
    print(
        f"  梯度自检: max_rel_error={grad_check['max_rel_error']:.6e}, "
        f"max_abs_error={grad_check['max_abs_error']:.6e}, passed={grad_check['passed']} "
        f"(tolerance={GRAD_CHECK_TOL:.1e}, {grad_check['wall_seconds']:.2f}s)",
        flush=True,
    )
    if not grad_check["passed"]:
        raise RuntimeError(
            f"梯度自检未通过: max_rel_error={grad_check['max_rel_error']:.6e} >= {GRAD_CHECK_TOL:.1e}"
        )

    # 2) 构建任务并按 W 由重到轻调度
    tasks: List[Tuple[int, int, int, float]] = []
    for W in W_GRID:
        for L in L_GRID:
            for sidx in range(N_SEEDS):
                # 估计成本 = steps * W，作为最长任务优先调度依据
                cost = float(STEPS_BY_W[W] * W)
                tasks.append((int(W), int(L), int(sidx), cost))
    tasks_sorted = sorted(tasks, key=lambda t: (-t[3], -t[0], -t[1], t[2]))
    max_workers = min(len(tasks_sorted), max(1, int(os.cpu_count() or 1)))
    print(
        f"\n[2/5] 并行训练与评估 {len(tasks_sorted)} 个模型（单线程 BLAS，max_workers={max_workers}，"
        f"按估算成本 steps×W 由重到轻调度，同 W 任务均衡铺开）...",
        flush=True,
    )
    t_grid_start = time.perf_counter()
    temp_dir = OUTPUT_DIR / f"_boss1_workers_{os.getpid()}"
    if temp_dir.exists():
        if temp_dir.parent.resolve() != OUTPUT_DIR.resolve() or not temp_dir.name.startswith("_boss1_workers_"):
            raise RuntimeError(f"临时目录路径异常，拒绝清理: {temp_dir}")
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=False)
    script_path = str(Path(__file__).resolve())

    raw_results: List[Dict[str, Any]] = []
    running: Dict[int, Dict[str, Any]] = {}
    pending = list(tasks_sorted)
    task_seq = 0
    try:
        while pending or running:
            now = time.perf_counter()
            if now - t_grid_start > GRID_TIMEOUT_SECONDS or now > deadline:
                raise TimeoutError(
                    f"网格运行超时: elapsed={now - t_grid_start:.1f}s, "
                    f"pending={len(pending)}, running={len(running)}；已触发看门狗中止。"
                )
            # 补满并发槽位
            while pending and len(running) < max_workers:
                W, L, sidx, _cost = pending.pop(0)
                tid = task_seq
                task_seq += 1
                frag_path = temp_dir / f"task_{tid:02d}_W{W}_L{L}_s{sidx}.json"
                log_path = temp_dir / f"task_{tid:02d}_W{W}_L{L}_s{sidx}.log"
                log_handle = log_path.open("wb")
                cmd = [
                    sys.executable,
                    script_path,
                    "--worker",
                    str(W),
                    str(L),
                    str(sidx),
                    str(frag_path),
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    cwd=str(ROOT_DIR),
                    close_fds=True,
                )
                running[tid] = {
                    "tid": tid,
                    "W": W,
                    "L": L,
                    "seed_index": sidx,
                    "frag": frag_path,
                    "log": log_path,
                    "handle": log_handle,
                    "proc": proc,
                    "started_at": time.perf_counter(),
                }
            # 检查完成
            completed_tids = [tid for tid, info in running.items() if info["proc"].poll() is not None]
            for tid in completed_tids:
                info = running.pop(tid)
                rc = info["proc"].returncode
                info["handle"].close()
                if rc != 0:
                    log_text = (
                        info["log"].read_text(encoding="utf-8", errors="replace")
                        if info["log"].exists()
                        else ""
                    )
                    raise RuntimeError(
                        f"worker 失败: W={info['W']}, L={info['L']}, seed_index={info['seed_index']}, "
                        f"exit_code={rc}\n{log_text[-4000:]}"
                    )
                with info["frag"].open("r", encoding="utf-8") as f:
                    res = json.load(f)
                bad = _find_nonfinite(res)
                if bad:
                    raise ValueError(
                        f"worker 结果含非有限数值: W={info['W']}, L={info['L']}, "
                        f"seed={info['seed_index']}, {bad[:10]}"
                    )
                raw_results.append(res)
                dg0 = res["evaluation"]["by_noise"]["0.00"]["D_signed_global_k0_8"]
                dg25 = res["evaluation"]["by_noise"]["0.25"]["D_signed_global_k0_8"]
                elapsed = time.perf_counter() - info["started_at"]
                print(
                    f"  [完成 {len(raw_results):2d}/{len(tasks_sorted)}] W={info['W']:2d}, L={info['L']:4d}, "
                    f"seed={info['seed_index']} | D_glob(η0)={dg0:+.4f}, D_glob(η.25)={dg25:+.4f} | "
                    f"tokens={res['corpus']['total_tokens']}, F_traj={res['corpus']['n_F_cycles']} | "
                    f"{elapsed:.1f}s",
                    flush=True,
                )
            if pending or running:
                time.sleep(0.15)
    finally:
        for info in list(running.values()):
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
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
        # 无条件清理本次运行创建的临时 worker 目录（只删除已确认的本次固定路径）
        if temp_dir.exists():
            resolved_temp = temp_dir.resolve()
            if resolved_temp.parent == OUTPUT_DIR.resolve() and resolved_temp.name.startswith("_boss1_workers_"):
                shutil.rmtree(temp_dir, ignore_errors=True)
            else:
                raise RuntimeError(f"拒绝清理非预期临时目录: {temp_dir}")
    grid_wall_seconds = float(time.perf_counter() - t_grid_start)
    leftover_worker_dirs = sorted(
        str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        for p in OUTPUT_DIR.glob("_boss1_workers_*")
    )
    if leftover_worker_dirs or temp_dir.exists():
        raise RuntimeError(f"临时 worker 目录未清理: {leftover_worker_dirs}")
    if len(raw_results) != len(tasks_sorted):
        raise RuntimeError(f"模型结果数量不完整: {len(raw_results)} != {len(tasks_sorted)}")
    print(
        f"\n  网格全部完成：{len(raw_results)} 个模型，网格墙钟耗时 {grid_wall_seconds:.2f}s，"
        f"worker 目录已清理。",
        flush=True,
    )

    # 3) 聚合 16 组 × 3 种子并生成噪声测试元数据
    print("\n[3/5] 聚合 3 个独立种子并计算带符号偏离度、阈值偏移与固定测试集元数据...", flush=True)
    groups = aggregate_results(raw_results)
    noise_sets = make_noise_test_sets()
    noise_meta = noise_test_set_metadata(noise_sets)
    highlights = compute_highlights(groups)
    print(
        f"  聚合完成：{len(groups)} 组，n_seeds={N_SEEDS}（每组），std 使用 ddof=1。",
        flush=True,
    )

    # 4) 绘图并校验双格式输出
    print("\n[4/5] 绘制两张学术级图表（300 dpi PNG + 矢量 PDF）...", flush=True)
    t_plot0 = time.perf_counter()
    heatmap_meta = make_heatmap_figure(groups, HEATMAP_PNG, HEATMAP_PDF)
    heatmap_verify = verify_figure_outputs(heatmap_meta, HEATMAP_PNG, HEATMAP_PDF)
    curves_meta = make_noise_curves_figure(groups, CURVES_PNG, CURVES_PDF)
    curves_verify = verify_figure_outputs(curves_meta, CURVES_PNG, CURVES_PDF)
    plot_seconds = float(time.perf_counter() - t_plot0)
    print(
        f"  热力图: {HEATMAP_PNG.name} ({HEATMAP_PNG.stat().st_size} bytes, "
        f"{heatmap_verify['png_pixels'][0]}×{heatmap_verify['png_pixels'][1]} px), "
        f"{HEATMAP_PDF.name} ({HEATMAP_PDF.stat().st_size} bytes, vector, "
        f"raster_objects={heatmap_verify['pdf_contains_raster_images']})",
        flush=True,
    )
    print(
        f"  噪声曲线: {CURVES_PNG.name} ({CURVES_PNG.stat().st_size} bytes, "
        f"{curves_verify['png_pixels'][0]}×{curves_verify['png_pixels'][1]} px), "
        f"{CURVES_PDF.name} ({CURVES_PDF.stat().st_size} bytes, vector, "
        f"raster_objects={curves_verify['pdf_contains_raster_images']})",
        flush=True,
    )

    # 5) 组装 JSON 并写入、读回校验、打印汇总
    print("\n[5/5] 写入 JSON 数据汇总并校验...", flush=True)
    try:
        import scipy as _scipy
        scipy_version = str(_scipy.__version__)
    except Exception:
        scipy_version = "unavailable"
    try:
        import matplotlib as _matplotlib
        matplotlib_version = str(_matplotlib.__version__)
    except Exception:
        matplotlib_version = "unavailable"

    anomaly_notes = build_anomaly_notes(grad_check, groups, highlights, noise_meta)
    timing = {
        "gradient_check_seconds": float(grad_check["wall_seconds"]),
        "grid_wall_seconds": float(grid_wall_seconds),
        "plot_seconds": float(plot_seconds),
        "sum_worker_total_seconds": float(
            sum(float(sr["timings"]["worker_total_seconds"]) for g in groups for sr in g["raw_seeds"])
        ),
        "sum_train_seconds": float(
            sum(float(sr["timings"]["train_seconds"]) for g in groups for sr in g["raw_seeds"])
        ),
        "sum_corpus_generation_seconds": float(
            sum(float(sr["timings"]["corpus_generation_seconds"]) for g in groups for sr in g["raw_seeds"])
        ),
        "total_wall_seconds_at_json_write": float(time.perf_counter() - t_program),
    }
    total_tokens_all = [int(sr["corpus"]["total_tokens"]) for g in groups for sr in g["raw_seeds"]]
    fcycles_all = [int(sr["corpus"]["n_F_cycles"]) for g in groups for sr in g["raw_seeds"]]
    results: Dict[str, Any] = {
        "metadata": {
            "experiment": "Boss 1 (Advanced Sandbox A): Neural Deviation under Finite Window and Noise Interference",
            "short_name": "boss1_window_noise",
            "script": "experiments/boss1_window_noise.py",
            "run_timestamp_local": datetime.now().isoformat(timespec="seconds"),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy_version,
            "matplotlib_version": matplotlib_version,
            "platform": platform.platform(),
            "cpu_count": int(os.cpu_count() or 1),
            "max_workers": int(max_workers),
            "blas_threads_env": "1 (set before numpy import; inherited by workers)",
            "n_seeds": int(N_SEEDS),
            "master_seeds": [int(s) for s in MASTER_SEEDS],
            "reproduction_command": "python experiments/boss1_window_noise.py",
            "outputs": {
                "json": "outputs/data/boss1_window_noise.json",
                "heatmap_png": "outputs/figures/fig_boss1_heatmap.png",
                "heatmap_pdf": "outputs/figures/fig_boss1_heatmap.pdf",
                "noise_curves_png": "outputs/figures/fig_boss1_noise_curves.png",
                "noise_curves_pdf": "outputs/figures/fig_boss1_noise_curves.pdf",
            },
            "total_wall_seconds": None,  # 写入前更新
        },
        "mathematical_spec": {
            "symbols": list(SYMBOLS),
            "encoding": {"0": 0, "1": 1, "X": 2},
            "no_bos_or_extra_special_symbols": True,
            "eps": float(EPS),
            "source_sampling": "i.i.d. Bernoulli(0.5) per complete trajectory",
            "S_source": {
                "P_S(0)": "(1 - 1/L) * 0.95",
                "P_S(1)": "(1 - 1/L) * 0.05",
                "P_S(X)": "1/L",
                "stop": "geometric(p=1/L), no fixed truncation, mean length including X = L",
            },
            "F_source": {
                "P_F(0)": 0.08,
                "P_F(1)": 0.72,
                "P_F(X)": 0.20,
                "stop": "geometric(p=0.20), no fixed truncation, mean length including X = 5",
            },
            "grid": {
                "W": [int(w) for w in W_GRID],
                "L": [int(l) for l in L_GRID],
                "n_combinations": len(W_GRID) * len(L_GRID),
                "n_seeds": int(N_SEEDS),
                "n_models_total": len(W_GRID) * len(L_GRID) * N_SEEDS,
                "master_seeds": [int(s) for s in MASTER_SEEDS],
            },
            "evaluation": {
                "noise_rates": [float(e) for e in NOISE_RATES],
                "k_values": [int(k) for k in K_EVAL],
                "M_noise_for_eta_gt_0": int(M_NOISE),
                "global_region_K": [int(k) for k in K_GLOBAL],
                "critical_region_K": [int(k) for k in K_CRITICAL],
                "test_set_shared_across_models_and_seeds": True,
                "eta_0_prefix": "1^k (single bare prefix)",
                "eta_gt_0_prefix_generation": (
                    "start from 1^k and independently flip each position to 0 with probability eta; "
                    "fixed M=200 test set per (eta,k)"
                ),
            },
            "formulas": {
                "R_Bayes(c_{1:k};L)": "(5/L) * (0.72 / ((1 - 1/L) * 0.05))^n1 * (0.08 / ((1 - 1/L) * 0.95))^n0",
                "p_Bayes(0|c_{1:k})": "(P_S(0) + R_Bayes * P_F(0)) / (1 + R_Bayes)",
                "Delta_Bayes(c_{1:k})": "ln((1 - p_Bayes) / p_Bayes)",
                "Delta_NN(c_{1:k})": "ln((1 - p_NN(0|c_{1:k})) / p_NN(0|c_{1:k}))",
                "noisy_expectation": "E[Delta_NN] and E[Delta_Bayes] over the fixed M=200 prefixes, then mean and std (ddof=1) over 3 independent seeds",
                "D_signed(W,L)": "(1/|K|) * sum_{k in K} (E[Delta_NN(k,L)] - E[Delta_Bayes(k,L)])",
                "K_global": "0..8",
                "K_critical": "0..5",
                "kstar_cont": "linear-interpolation zero crossing of Delta(k) between adjacent integer k in 0..12 (first negative-to-nonnegative crossing; 0 if Delta(0)>=0)",
                "delta_kstar(W,L)": "kstar_cont_NN - kstar_cont_Bayes",
                "sign_convention": {
                    "D_signed > 0": "premature collapse (earlier flip to failure than Bayes)",
                    "D_signed < 0": "resistance inertia (sticks to survival side longer than Bayes)",
                    "delta_kstar < 0": "premature collapse",
                    "delta_kstar > 0": "resistance inertia",
                },
                "std_definition": "sample standard deviation across 3 independent seeds (ddof=1)",
            },
        },
        "gradient_check": grad_check,
        "training_config": TRAIN_CONFIG,
        "noise_test_sets": noise_meta,
        "groups": groups,
        "highlights": highlights,
        "anomaly_notes": anomaly_notes,
        "timing": timing,
        "corpus_summary": {
            "target_tokens_by_L": {str(k): int(v) for k, v in TARGET_TOKENS_BY_L.items()},
            "actual_total_tokens_min": int(min(total_tokens_all)),
            "actual_total_tokens_max": int(max(total_tokens_all)),
            "actual_F_cycles_min": int(min(fcycles_all)),
            "actual_F_cycles_max": int(max(fcycles_all)),
            "per_group_corpus_tokens_and_F_cycles": [
                {
                    "W": int(g["W"]),
                    "L": int(g["L"]),
                    "total_tokens_per_seed": [
                        int(sr["corpus"]["total_tokens"]) for sr in g["raw_seeds"]
                    ],
                    "F_cycles_per_seed": [
                        int(sr["corpus"]["n_F_cycles"]) for sr in g["raw_seeds"]
                    ],
                }
                for g in groups
            ],
        },
        "figure_metadata": {
            "heatmap": heatmap_meta,
            "heatmap_verification": heatmap_verify,
            "noise_curves": curves_meta,
            "noise_curves_verification": curves_verify,
        },
        "outputs_verification": {
            "leftover_worker_temp_dirs": leftover_worker_dirs,
            "all_48_models_present": bool(len(groups) == 16 and all(g["n_seeds"] == N_SEEDS for g in groups)),
            "n_models_total": int(sum(len(g["raw_seeds"]) for g in groups)),
            "all_figures_exist": bool(
                all(p.is_file() for p in (HEATMAP_PNG, HEATMAP_PDF, CURVES_PNG, CURVES_PDF))
            ),
        },
    }
    results = _to_builtin(results)
    bad = _find_nonfinite(results)
    if bad:
        raise ValueError(f"最终 JSON 含非有限数值: {bad[:10]}")
    results["metadata"]["total_wall_seconds"] = float(time.perf_counter() - t_program)
    results["timing"]["total_wall_seconds_at_json_write"] = float(
        results["metadata"]["total_wall_seconds"]
    )
    results = _to_builtin(results)
    bad = _find_nonfinite(results)
    if bad:
        raise ValueError(f"最终 JSON 含非有限数值: {bad[:10]}")
    with JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, allow_nan=False)
    with JSON_PATH.open("r", encoding="utf-8") as f:
        reloaded = json.load(f)
    if len(reloaded["groups"]) != len(W_GRID) * len(L_GRID):
        raise RuntimeError("JSON 组数不完整")
    if reloaded["metadata"]["n_seeds"] != N_SEEDS:
        raise RuntimeError("JSON n_seeds 字段异常")
    if int(reloaded["outputs_verification"]["n_models_total"]) != 48:
        raise RuntimeError("JSON 模型总数不是 48")
    if not reloaded["gradient_check"]["passed"]:
        raise RuntimeError("JSON 梯度自检未通过")
    print(
        f"  JSON 已生成并通过读回校验: {JSON_PATH} ({JSON_PATH.stat().st_size} bytes)",
        flush=True,
    )

    print_summary(groups, highlights)
    print("\n关键异常/边界说明（与 JSON anomaly_notes 一致）：")
    for note in anomaly_notes:
        print(f"  - {note}")
    total_seconds = float(time.perf_counter() - t_program)
    print(
        f"\n完成：总耗时 {total_seconds:.2f}s（< 12 分钟护栏），网格 {grid_wall_seconds:.2f}s，"
        f"绘图 {plot_seconds:.2f}s；退出码 0。"
    )
    if total_seconds >= 720.0:
        raise RuntimeError(f"总耗时超过 12 分钟护栏: {total_seconds:.2f}s")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        sys.exit(worker_main(sys.argv[2:]))
    sys.exit(main())
