#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
English Publication-Grade Figure Generator for open-loop-mirrors-anti-homeostasis.

Re-renders all 13 dual-format (300 DPI PNG + vector PDF) publication figures in pure
English directly from the verified raw JSON logs in `outputs/data/` (plus exact
deterministic ODE integration and Boss 3 original-5-seed replay where dense trajectory
curves are required), without altering any underlying numerical data.

Outputs:
    outputs/figures_en/<stem>.png  (300 DPI)
    outputs/figures_en/<stem>.pdf  (vector PDF)

Usage:
    python experiments/generate_english_figures.py                 # All 13 figure pairs
    python experiments/generate_english_figures.py --fast          # 12 pairs (<15s, skips Boss 3 Fig 2 GRU replay)
    python experiments/generate_english_figures.py --only boss4    # Subset: sa, b1, sb, sc, b2, b3, b4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import FormatStrFormatter, NullFormatter
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "data"
FIG_EN_DIR = ROOT / "outputs" / "figures_en"
FIG_EN_DIR.mkdir(parents=True, exist_ok=True)

if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))


def set_english_style(base_font: float = 10.2, grid: bool = False) -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": base_font,
            "axes.titlesize": base_font + 1.3,
            "axes.labelsize": base_font + 0.3,
            "legend.fontsize": max(7.2, base_font - 1.8),
            "xtick.labelsize": max(8.2, base_font - 0.8),
            "ytick.labelsize": max(8.2, base_font - 0.8),
            "axes.grid": grid,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _load_json(name: str) -> Dict[str, Any]:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


# ===========================================================================
# 1. Sandbox A 1.1: Prefix Reversal Scaling & Continuous Log-Odds Delta(k, L)
# ===========================================================================
def render_sandbox_a() -> None:
    import sandbox_a_prefix_reversal as sa

    set_english_style(base_font=10.8, grid=False)
    results = _load_json("sandbox_a_results.json")
    groups = results["groups"]
    by_key = {(float(g["L"]), float(g["eps"])): g for g in groups}

    eps_colors = {0.01: "#1f77b4", 0.05: "#d62728", 0.15: "#2ca02c"}
    eps_markers_gru = {0.01: "o", 0.05: "s", 0.15: "^"}
    l_colors = {10: "#0072B2", 50: "#E69F00", 200: "#009E73", 1000: "#CC79A7"}
    l_markers_gru = {10: "o", 50: "s", 200: "^", 1000: "D"}

    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.8), layout="constrained")
    fig.suptitle(
        "Sandbox A 1.1: Information-Theoretic Prefix Reversal Scaling — Exact Analytic vs. NumPy GRU vs. 1-Layer Causal Transformer",
        fontsize=15.0,
        fontweight="bold",
    )

    x_grid = np.log10(np.asarray(sa.L_GRID, dtype=np.float64))
    L_dense = np.logspace(math.log10(10.0), math.log10(1000.0), 4000)
    x_dense = np.log10(L_dense)

    # (1) Integer threshold k*(L)
    ax = axes[0, 0]
    for eps in sa.EPS_GRID:
        kc_dense = sa.kstar_cont_exact_vec(L_dense, eps)
        kstar_dense = np.ceil(kc_dense - 1e-12)
        ax.step(x_dense, kstar_dense, where="post", color=eps_colors[eps], lw=2.0, alpha=0.85, zorder=2)
        y_gru = [by_key[(float(L), float(eps))]["gru"]["kstar_int"] for L in sa.L_GRID]
        y_tf = [by_key[(float(L), float(eps))]["transformer"]["kstar_int"] for L in sa.L_GRID]
        ax.plot(
            x_grid, y_gru, linestyle="none", marker=eps_markers_gru[eps], markersize=8.5,
            markerfacecolor=eps_colors[eps], markeredgecolor="white", markeredgewidth=1.1, zorder=5,
        )
        ax.plot(
            x_grid, y_tf, linestyle="none", marker="D", markersize=11.5,
            markerfacecolor="none", markeredgecolor=eps_colors[eps], markeredgewidth=1.7, zorder=6,
        )
    handles_11 = [Line2D([0], [0], color=eps_colors[eps], lw=2.4, label=f"$\\varepsilon={eps:g}$") for eps in sa.EPS_GRID]
    handles_11.extend([
        Line2D([0], [0], color="#333333", lw=2.0, label="Step line = Exact Analytic"),
        Line2D([0], [0], linestyle="none", marker="o", markersize=8.0, markerfacecolor="#333333",
               markeredgecolor="white", markeredgewidth=1.0, label="Filled marker = GRU"),
        Line2D([0], [0], linestyle="none", marker="D", markersize=9.0, markerfacecolor="none",
               markeredgecolor="#333333", markeredgewidth=1.7, label="Hollow diamond = Transformer"),
    ])
    ax.set_xticks(x_grid)
    ax.set_xticklabels([str(L) for L in sa.L_GRID])
    ax.set_xlabel(r"$\log_{10} L$ (tick labels show $L$)")
    ax.set_ylabel(r"Integer Reversal Threshold $k^*(L)$")
    ax.set_title("(1) Integer Reversal Threshold Scaling (12/12 Exact Hits)")
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.set_ylim(0.5, 6.2)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.legend(handles=handles_11, loc="upper left", ncol=2, framealpha=0.93, fontsize=8.2, columnspacing=0.9)

    # (2) Continuous threshold k*_cont(L)
    ax = axes[0, 1]
    kc_max_plot = 0.0
    for eps in sa.EPS_GRID:
        kc_dense = sa.kstar_cont_exact_vec(L_dense, eps)
        kc_max_plot = max(kc_max_plot, float(np.max(kc_dense)))
        ax.plot(x_dense, kc_dense, color=eps_colors[eps], lw=2.4, zorder=2)
        y_gru = [by_key[(float(L), float(eps))]["gru"]["kstar_cont_linear_interp"] for L in sa.L_GRID]
        y_tf = [by_key[(float(L), float(eps))]["transformer"]["kstar_cont_linear_interp"] for L in sa.L_GRID]
        kc_max_plot = max(kc_max_plot, max(y_gru), max(y_tf))
        ax.plot(
            x_grid, y_gru, linestyle="none", marker=eps_markers_gru[eps], markersize=8.5,
            markerfacecolor=eps_colors[eps], markeredgecolor="white", markeredgewidth=1.1, zorder=5,
        )
        ax.plot(
            x_grid, y_tf, linestyle="none", marker="D", markersize=11.5,
            markerfacecolor="none", markeredgecolor=eps_colors[eps], markeredgewidth=1.7, zorder=6,
        )
    handles_12 = [Line2D([0], [0], color=eps_colors[eps], lw=2.4, label=f"$\\varepsilon={eps:g}$") for eps in sa.EPS_GRID]
    handles_12.extend([
        Line2D([0], [0], color="#333333", lw=2.0, label="Solid line = Exact Analytic"),
        Line2D([0], [0], linestyle="none", marker="o", markersize=8.0, markerfacecolor="#333333",
               markeredgecolor="white", markeredgewidth=1.0, label="Filled = GRU linear interp."),
        Line2D([0], [0], linestyle="none", marker="D", markersize=9.0, markerfacecolor="none",
               markeredgecolor="#333333", markeredgewidth=1.7, label="Hollow = Transformer interp."),
    ])
    ax.set_xticks(x_grid)
    ax.set_xticklabels([str(L) for L in sa.L_GRID])
    ax.set_xlabel(r"$\log_{10} L$ (tick labels show $L$)")
    ax.set_ylabel(r"Continuous Threshold $k^*_{\mathrm{cont}}(L)$")
    ax.set_title(r"(2) Continuous Reversal Scaling: $\Theta(\log L)$")
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.set_ylim(0.0, max(4.8, kc_max_plot + 1.55))
    ax.legend(handles=handles_12, loc="upper left", ncol=2, framealpha=0.93, fontsize=8.2, columnspacing=0.9)

    # (3) Streaming prior control (bare 1^k vs X+1^k)
    ax = axes[0, 2]
    L_v, eps_v = 1000.0, 0.05
    g_x = by_key[(L_v, eps_v)]
    blue, orange = "#1f77b4", "#d95f02"
    k_dense = np.linspace(0.0, 6.0, 400)
    delta_bare_dense = np.asarray(sa.delta_exact(k_dense, L_v, eps_v, prior_odds=5.0 / L_v))
    delta_x_dense = np.asarray(sa.delta_exact(k_dense, L_v, eps_v, prior_odds=1.0))
    ax.plot(k_dense, delta_bare_dense, color=blue, lw=2.5, label=r"Exact: bare $1^k$ (prior $5/L=0.005$)", zorder=2)
    ax.plot(k_dense, delta_x_dense, color=orange, lw=2.5, label=r"Exact: $X+1^k$ (reset prior $1:1$)", zorder=2)
    ax.plot(sa.K_EVAL, g_x["gru"]["delta_given_1k"], ls="none", marker="o", ms=8.5, mfc=blue, mec="white", mew=1.1,
            label=r"GRU: bare $1^k$", zorder=5)
    ax.plot(sa.K_EVAL, g_x["transformer"]["delta_given_1k"], ls="none", marker="D", ms=11.0, mfc="none", mec=blue,
            mew=1.7, label=r"Transformer: bare $1^k$", zorder=6)
    ax.plot(sa.K_EVAL, g_x["x_control"]["gru"]["delta_given_X_1k"], ls="none", marker="s", ms=8.5, mfc=orange,
            mec="white", mew=1.1, label=r"GRU: $X+1^k$", zorder=5)
    ax.plot(sa.K_EVAL, g_x["x_control"]["transformer"]["delta_given_X_1k"], ls="none", marker="D", ms=11.0, mfc="none",
            mec=orange, mew=1.7, label=r"Transformer: $X+1^k$", zorder=6)
    ax.axhline(0.0, color="black", linestyle="--", lw=1.4, label=r"Reversal $\Delta=0$", zorder=1)
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-4.0, 3.65)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticks(sa.K_EVAL)
    ax.set_xlabel(r"Prefix length $k$ (count of token `1` in $1^k$)")
    ax.set_ylabel(r"Continuous Log-Odds $\Delta(k)$")
    ax.set_title(r"(3) Streaming-Prior Control ($L=1000,\ \varepsilon=0.05$)")
    ax.grid(True, alpha=0.28, linestyle=":")
    ax.legend(loc="lower right", ncol=2, framealpha=0.94, fontsize=7.5, columnspacing=0.8)

    gru_xc = g_x["x_control"]["gru"]
    tf_xc = g_x["x_control"]["transformer"]
    note_lines = [
        f"Exact: bare $k^*={g_x['exact']['kstar_int']}$, $k^*_{{\\mathrm{{cont}}}}={g_x['exact']['kstar_cont']:.3f}$; "
        f"$X+1^k$: $k^*={g_x['x_control']['exact_kstar_int']}$, $k^*_{{\\mathrm{{cont}}}}={g_x['x_control']['exact_kstar_cont_real_root']:.3f}$",
        f"GRU: bare $k^*={g_x['gru']['kstar_int']}$ ({g_x['gru']['kstar_cont_linear_interp']:.3f}); "
        f"$X+1^k$: $k^*={gru_xc['kstar_int']}$ ({gru_xc['kstar_cont_linear_interp']:.3f})",
        f"Transformer: bare $k^*={g_x['transformer']['kstar_int']}$ ({g_x['transformer']['kstar_cont_linear_interp']:.3f}); "
        f"$X+1^k$: $k^*={tf_xc['kstar_int']}$ ({tf_xc['kstar_cont_linear_interp']:.3f})",
        r"Separator $X$ resets streaming prior $5/L=0.005 \to 1$ ($F:S=1:1$)",
    ]
    ax.text(
        0.02, 0.98, "\n".join(note_lines), transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
    )

    # (4)-(6) Delta(k, L) panels by eps
    k_eval_arr = np.asarray(sa.K_EVAL, dtype=np.float64)
    for j, eps in enumerate(sa.EPS_GRID):
        ax = axes[1, j]
        k_line = np.linspace(0.0, 6.0, 300)
        panel_deltas: List[float] = []
        for L in sa.L_GRID:
            color = l_colors[L]
            delta_line = np.asarray(sa.delta_exact(k_line, L, eps))
            panel_deltas.extend(delta_line.tolist())
            ax.plot(k_line, delta_line, color=color, lw=2.0, alpha=0.92, zorder=2)
            g = by_key[(float(L), float(eps))]
            panel_deltas.extend(g["gru"]["delta_given_1k"])
            panel_deltas.extend(g["transformer"]["delta_given_1k"])
            ax.plot(
                k_eval_arr, g["gru"]["delta_given_1k"], ls="none", marker=l_markers_gru[L], ms=8.0,
                mfc=color, mec="white", mew=1.0, zorder=5,
            )
            ax.plot(
                k_eval_arr, g["transformer"]["delta_given_1k"], ls="none", marker="D", ms=10.5,
                mfc="none", mec=color, mew=1.7, zorder=6,
            )
        ax.axhline(0.0, color="black", linestyle="--", lw=1.5, zorder=1)
        handles = [
            Line2D([0], [0], color=l_colors[L], lw=2.0, marker=l_markers_gru[L], ms=7.0,
                   mfc=l_colors[L], mec="white", label=f"$L={L}$ (line/filled = Exact/GRU)")
            for L in sa.L_GRID
        ]
        handles.append(
            Line2D([0], [0], ls="none", marker="D", ms=8.0, mfc="none", mec="#444444", mew=1.7,
                   label="Transformer (hollow, same color)")
        )
        handles.append(Line2D([0], [0], color="black", lw=1.5, ls="--", label=r"Reversal $\Delta=0$"))
        dmin, dmax = min(panel_deltas), max(panel_deltas)
        ax.set_ylim(dmin - 2.15, dmax + 0.35)
        ax.set_xticks(sa.K_EVAL)
        ax.set_xlim(-0.2, 6.2)
        ax.set_xlabel(r"Bare prefix length $k$ (input $1^k$)")
        if j == 0:
            ax.set_ylabel(r"Continuous Log-Odds $\Delta(k,L)=\ln\frac{1-p(0\mid 1^k)}{p(0\mid 1^k)}$")
        ax.set_title(f"({4 + j}) Continuous Log-Odds $\\Delta(k,L)$ at $\\varepsilon={eps:g}$")
        ax.grid(True, alpha=0.28, linestyle=":")
        ax.legend(handles=handles, loc="lower right", ncol=2, framealpha=0.94, fontsize=7.6, columnspacing=0.8)

    png_path = FIG_EN_DIR / "sandbox_a_scaling_and_delta.png"
    pdf_path = FIG_EN_DIR / "sandbox_a_scaling_and_delta.pdf"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"  [OK] {png_path.name} / .pdf")


# ===========================================================================
# 2. Boss 1: Finite-Memory Bayesian Decomposition & Noise Curves
# ===========================================================================
def render_boss1() -> None:
    import boss1_window_noise as b1

    set_english_style(base_font=10.6, grid=False)
    data = _load_json("boss1_window_noise.json")
    groups = data["groups"]

    def load_mats(eta_key: str, metric_key: str) -> Tuple[np.ndarray, np.ndarray]:
        mean_m = np.empty((len(b1.W_GRID), len(b1.L_GRID)), dtype=np.float64)
        std_m = np.empty((len(b1.W_GRID), len(b1.L_GRID)), dtype=np.float64)
        for i, W in enumerate(b1.W_GRID):
            for j, L in enumerate(b1.L_GRID):
                g = b1._find_group(groups, W, L)
                e = g["by_noise"][eta_key][metric_key]
                mean_m[i, j] = float(e["mean"])
                std_m[i, j] = float(e["std"])
        return mean_m, std_m

    # --- Fig 1: 2x3 Decomposition Heatmap ---
    m0_tot, s0_tot = load_mats("0.00", "D_signed_global_k0_8")
    m0_tr, s0_tr = load_mats("0.00", "D_trunc_W_global_k0_8")
    m0_bi, s0_bi = load_mats("0.00", "D_bias_W_global_k0_8")
    m25_tot, s25_tot = load_mats("0.25", "D_signed_global_k0_8")
    m25_tr, s25_tr = load_mats("0.25", "D_trunc_W_global_k0_8")
    m25_bi, s25_bi = load_mats("0.25", "D_bias_W_global_k0_8")

    vmax = float(max(
        np.max(np.abs(m0_tot)), np.max(np.abs(m0_tr)), np.max(np.abs(m0_bi)),
        np.max(np.abs(m25_tot)), np.max(np.abs(m25_tr)), np.max(np.abs(m25_bi)),
    ))
    vmax_plot = vmax * 1.04
    norm = TwoSlopeNorm(vmin=-vmax_plot, vcenter=0.0, vmax=vmax_plot)
    cmap = plt.get_cmap("RdBu_r")

    fig, axes = plt.subplots(2, 3, figsize=(18.6, 10.0), layout="constrained")
    fig.suptitle(
        "Boss 1: Exact Finite-Memory Bayesian Decomposition — Total Deviation = Information Truncation + True Model Inductive Bias\n"
        r"Exact Identity ($k=0\ldots 8$): $(\Delta_{\mathrm{NN}}-\Delta_{\mathrm{Bayes},\infty}) = "
        r"(\Delta_{\mathrm{Bayes},W}-\Delta_{\mathrm{Bayes},\infty}) + (\Delta_{\mathrm{NN}}-\Delta_{\mathrm{Bayes},W})$",
        fontsize=13.8, fontweight="bold",
    )
    specs = [
        (axes[0, 0], m0_tot, s0_tot, False, r"(a) $\eta=0.00$ Total Dev. $\Delta_{\mathrm{NN}}-\Delta_{\mathrm{Bayes},\infty}$"),
        (axes[0, 1], m0_tr, s0_tr, True, r"(b) $\eta=0.00$ Info Truncation $\Delta_{\mathrm{Bayes},W}-\Delta_{\mathrm{Bayes},\infty}$"),
        (axes[0, 2], m0_bi, s0_bi, False, r"(c) $\eta=0.00$ True Model Bias $\Delta_{\mathrm{NN}}-\Delta_{\mathrm{Bayes},W}$"),
        (axes[1, 0], m25_tot, s25_tot, False, r"(d) $\eta=0.25$ Total Dev. $\Delta_{\mathrm{NN}}-\Delta_{\mathrm{Bayes},\infty}$"),
        (axes[1, 1], m25_tr, s25_tr, True, r"(e) $\eta=0.25$ Info Truncation $\Delta_{\mathrm{Bayes},W}-\Delta_{\mathrm{Bayes},\infty}$"),
        (axes[1, 2], m25_bi, s25_bi, False, r"(f) $\eta=0.25$ True Model Bias $\Delta_{\mathrm{NN}}-\Delta_{\mathrm{Bayes},W}$"),
    ]
    x_edges = np.arange(len(b1.L_GRID) + 1, dtype=np.float64) - 0.5
    y_edges = np.arange(len(b1.W_GRID) + 1, dtype=np.float64) - 0.5
    im = None
    for ax, mat, sd_mat, is_exact, title in specs:
        im = ax.pcolormesh(x_edges, y_edges, mat, cmap=cmap, norm=norm, shading="flat", edgecolors="white", lw=1.6)
        ax.set_xticks(np.arange(len(b1.L_GRID)))
        ax.set_xticklabels([f"L={L}" for L in b1.L_GRID])
        ax.set_yticks(np.arange(len(b1.W_GRID)))
        ax.set_yticklabels([f"W={W}" for W in b1.W_GRID])
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[0], y_edges[-1])
        ax.set_xlabel("Mean Survival Length $L$")
        ax.set_ylabel("Training Window $W$")
        ax.set_title(title, pad=8, fontsize=11.0, fontweight="bold")
        for i in range(len(b1.W_GRID)):
            for j in range(len(b1.L_GRID)):
                val = float(mat[i, j])
                sd = float(sd_mat[i, j])
                txt = f"{val:+.3f}" if is_exact else f"{val:+.3f}\n±{sd:.3f}"
                tc = "white" if abs(val) > 0.55 * vmax_plot else "#111827"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.8, color=tc, fontweight="bold")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.015, shrink=0.92)
    cbar.solids.set_rasterized(False)
    cbar.set_label("Signed Difference (Blue < 0: More Conservative / Red > 0: Earlier Reversal)", fontsize=10.5)
    fig.supxlabel(
        f"Shared symmetric scale vmax = ±{vmax_plot:.4f}. Middle column: exact finite-memory truncation error (nonzero only where W < max(k)=8); "
        "Right column: true GRU inductive bias / out-of-window extrapolation drift after removing information truncation.",
        fontsize=9.6,
    )
    p_png = FIG_EN_DIR / "fig_boss1_heatmap.png"
    p_pdf = FIG_EN_DIR / "fig_boss1_heatmap.pdf"
    fig.savefig(p_png, dpi=300, facecolor="white")
    fig.savefig(p_pdf, facecolor="white")
    plt.close(fig)
    print(f"  [OK] {p_png.name} / .pdf")

    # --- Fig 2: 2x2 Noise Curves ---
    panels = [(4, 200), (4, 1000), (16, 200), (16, 1000)]
    colors = {0.0: "#3E6C8E", 0.10: "#4F9A8A", 0.25: "#C07A66"}
    markers = {0.0: "o", 0.10: "s", 0.25: "^"}
    k_arr = np.asarray(b1.K_EVAL, dtype=np.int64)

    all_y: List[float] = [0.0]
    for W, L in panels:
        g = b1._find_group(groups, W, L)
        for eta in b1.NOISE_RATES:
            ek = f"{eta:.2f}"
            nn_m = np.asarray(g["by_noise"][ek]["curve_nn"]["mean"], dtype=np.float64)
            nn_s = np.asarray(g["by_noise"][ek]["curve_nn"]["std"], dtype=np.float64)
            bm = np.asarray(g["by_noise"][ek]["curve_bayes"]["mean"], dtype=np.float64)
            all_y.extend((nn_m - nn_s).tolist())
            all_y.extend((nn_m + nn_s).tolist())
            all_y.extend(bm.tolist())
    ymin, ymax = min(all_y), max(all_y)
    yspan = max(0.5, ymax - ymin)
    y_lim = (ymin - 0.08 * yspan, ymax + 0.12 * yspan)

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.2), layout="constrained")
    fig.suptitle(
        "Boss 1: Noiseless vs. Noisy Bare-Prefix Log-Odds Curves & Out-of-Window Extrapolation\n"
        r"GRU ($H=16$, $n_{\mathrm{seeds}}=3$, mean $\pm 1\sigma$) vs. Exact Infinite-Horizon & Finite-Memory Bayes",
        fontsize=14.0, fontweight="bold",
    )
    plabels = ["(a)", "(b)", "(c)", "(d)"]
    for idx, (W, L) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        g = b1._find_group(groups, W, L)
        ext = (W - 1) > max(b1.K_EVAL)
        x_right = float(W - 1) + 0.9 if ext else float(max(b1.K_EVAL)) + 0.45
        if ext:
            ax.axvspan(float(max(b1.K_EVAL)) + 0.5, x_right, color="#F3F4F6", zorder=0)
            ax.text(
                float(max(b1.K_EVAL)) + 0.5 + 0.5 * (x_right - float(max(b1.K_EVAL)) - 0.5),
                y_lim[1] - 0.13 * (y_lim[1] - y_lim[0]),
                "Beyond\neval $k\\leq 12$", ha="center", va="top", fontsize=8.5, color="#6B7280",
            )
        ax.axhline(0.0, color="#374151", ls="--", lw=1.2, zorder=1)
        for eta in b1.NOISE_RATES:
            ek = f"{eta:.2f}"
            c = colors[eta]
            nn_m = np.asarray(g["by_noise"][ek]["curve_nn"]["mean"], dtype=np.float64)
            nn_s = np.asarray(g["by_noise"][ek]["curve_nn"]["std"], dtype=np.float64)
            bm = np.asarray(g["by_noise"][ek]["curve_bayes"]["mean"], dtype=np.float64)
            bw = np.asarray(g["by_noise"][ek]["curve_bayes_W"]["mean"], dtype=np.float64)
            ax.fill_between(k_arr, nn_m - nn_s, nn_m + nn_s, color=c, alpha=0.16, lw=0.0, zorder=2)
            ax.plot(k_arr, nn_m, color=c, ls="-", lw=2.0, marker=markers[eta], ms=5.2, mfc=c, mec="white", mew=0.8, zorder=4)
            ax.plot(k_arr, bm, color=c, ls=(0, (5.0, 3.0)), lw=1.7, alpha=0.90, zorder=3)
            if W <= max(b1.K_EVAL):
                ax.plot(k_arr, bw, color=c, ls="-.", lw=1.5, alpha=0.92, zorder=3.5)
        if W <= max(b1.K_EVAL):
            ax.axvspan(float(W), x_right, color="#FFF7ED", alpha=0.65, zorder=0)
        wl_x = float(W - 1)
        ax.axvline(wl_x, color="#6B7280", ls=":", lw=1.8, zorder=5)
        if ext:
            ax.text(
                wl_x - 0.15, y_lim[0] + 0.06 * (y_lim[1] - y_lim[0]),
                f"Train window cap\n$k=W-1={W-1}$\n(outside eval range)",
                ha="right", va="bottom", fontsize=8.4, color="#4B5563",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D1D5DB", "alpha": 0.9},
            )
        else:
            ax.text(
                wl_x + 0.16, y_lim[0] + 0.06 * (y_lim[1] - y_lim[0]),
                f"Train window cap\n$k=W-1={W-1}$",
                ha="left", va="bottom", fontsize=8.4, color="#4B5563",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D1D5DB", "alpha": 0.9},
            )
        ticks = list(b1.K_EVAL) + ([W - 1] if ext else [])
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlim(-0.45, x_right)
        ax.set_ylim(*y_lim)
        ax.set_xlabel("Bare Prefix Length $k$")
        ax.set_ylabel(r"Signed Log-Odds $\Delta = \ln((1-p_0)/p_0)$")
        regime = r"Out-of-window $k \geq W$ covered" if W <= 12 else r"All $k=0\ldots 12$ in-window ($k < W$)"
        ax.set_title(
            f"{plabels[idx]} $W={W},\\ L={L}$: {regime}\n"
            r"GRU vs. Exact Bayes under $\eta \in \{0.00, 0.10, 0.25\}$",
            fontsize=11.2, fontweight="bold", pad=8,
        )
        ax.grid(True, alpha=0.25, ls=":", lw=0.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#4B5563")

    handles = []
    for eta in b1.NOISE_RATES:
        c = colors[eta]
        handles.append(Line2D([0], [0], color=c, ls="-", lw=2.0, marker=markers[eta], ms=5.5,
                              mfc=c, mec="white", label=f"GRU $\\eta={eta:.2f}$ (mean ± 1σ)"))
        handles.append(Line2D([0], [0], color=c, ls=(0, (5.0, 3.0)), lw=1.8,
                              label=f"Infinite Bayes $\\Delta_\\infty$, $\\eta={eta:.2f}$"))
    handles.extend([
        Line2D([0], [0], color="#4B5563", ls="-.", lw=1.6, label=r"Finite-Memory Bayes $\Delta_{\mathrm{Bayes},W}$ (dash-dot)"),
        Line2D([0], [0], color="#374151", ls="--", lw=1.2, label=r"Reversal threshold $\Delta=0$"),
        Line2D([0], [0], color="#6B7280", ls=":", lw=1.8, label=r"Train window $k=W-1$ (shaded orange: unseen $k>W$)"),
    ])
    note_text = (
        "Shaded bands show mean ± 1σ across 3 independent seeds (ddof=1); dashed lines show exact infinite-horizon Bayes "
        "(averaged over M=200 fixed noisy prefixes when η > 0).\n"
        "Negative values favor survival (token 0); positive values favor failure. At W=16, all evaluated k=0..12 lie inside the training window."
    )
    leg = fig.legend(
        handles=handles, loc="outside lower center", ncol=3, frameon=True, facecolor="white",
        edgecolor="#D1D5DB", framealpha=0.96, columnspacing=1.2, handlelength=2.6,
        title=note_text, title_fontsize=9.0, fontsize=8.8,
    )
    leg.get_title().set_ha("center")
    p_png2 = FIG_EN_DIR / "fig_boss1_noise_curves.png"
    p_pdf2 = FIG_EN_DIR / "fig_boss1_noise_curves.pdf"
    fig.savefig(p_png2, dpi=300, facecolor="white")
    fig.savefig(p_pdf2, facecolor="white")
    plt.close(fig)
    print(f"  [OK] {p_png2.name} / .pdf")


# ===========================================================================
# 3. Sandbox B 1.0: Slow-Fast Replicator Evolution, Phase Space & Bifurcation
# ===========================================================================
def render_sandbox_b() -> None:
    set_english_style(base_font=10.2, grid=True)
    data = _load_json("sandbox_b_results.json")

    U_OLD, U_NEW_BASE, U_NEW_SLOPE = 0.60, 0.20, 0.80
    MU, GAMMA, DELTA, RHO, BETA = 0.005, 0.04, 0.01, 0.25, 1.2
    T_BISECT = 40000.0

    COLORS = {
        "act1": "#1f77b4", "act2": "#d62728", "s": "#2ca02c", "z": "#ff7f0e",
        "a050": "#9467bd", "a070": "#8c564b", "a076": "#17becf",
        "saddle": "#d62728", "high": "#1f4e79", "jump": "#e67e22",
        "lock": "#17becf", "upper": "#2ca02c", "stat": "#c0392b",
        "dyn": "#d35400", "right": "#2e7d32",
    }

    def utility(p, s):
        return (1.0 - p) * U_OLD + p * (U_NEW_BASE + U_NEW_SLOPE * s)

    def s_of_p(p):
        return GAMMA * p / (DELTA + GAMMA * p)

    def rhs(t, y, alpha):
        p, s, z = y
        dp = p * (1.0 - p) * (U_NEW_BASE + U_NEW_SLOPE * s - U_OLD + z) + MU * (1.0 - 2.0 * p)
        ds = GAMMA * p * (1.0 - s) - DELTA * s
        dz = (1.0 - alpha) * (1.0 - p) * (1.0 - s) - BETA * z
        return [dp, ds, dz]

    def add_arrows(ax, xs, ys, color, fractions=(0.30, 0.66), ms=15, min_span=0.0):
        pts = np.column_stack([xs, ys])
        seg = np.hypot(np.diff(xs), np.diff(ys))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        tot = cum[-1]
        if tot < 1e-6 or tot < min_span:
            return
        for frac in fractions:
            idx = int(np.searchsorted(cum, frac * tot))
            i0 = max(0, min(len(xs) - 2, idx - 1))
            i1 = min(len(xs) - 1, i0 + 3)
            if np.hypot(xs[i1] - xs[i0], ys[i1] - ys[i0]) < 1e-5:
                continue
            ax.add_patch(FancyArrowPatch(
                (xs[i0], ys[i0]), (xs[i1], ys[i1]),
                arrowstyle="-|>", mutation_scale=ms, color=color, lw=1.6, zorder=8,
            ))

    fps = data["static_analysis"]["alpha_1_fixed_points"]
    p_L, s_L = fps[0]["p"], fps[0]["s"]
    p_M, p_H = fps[1]["p"], fps[2]["p"]
    y0_low = np.array([p_L, s_L, 0.0], dtype=float)

    sol_act1 = solve_ivp(lambda t, y: rhs(t, y, 1.0), (0.0, 600.0), y0_low, method="RK45", rtol=1e-10, atol=1e-12, max_step=0.05, dense_output=True)
    sol_act2 = solve_ivp(lambda t, y: rhs(t, y, 0.0), (0.0, 600.0), y0_low, method="RK45", rtol=1e-10, atol=1e-12, max_step=0.05, dense_output=True)
    sol_050 = solve_ivp(lambda t, y: rhs(t, y, 0.50), (0.0, 600.0), y0_low, method="RK45", rtol=1e-10, atol=1e-12, max_step=0.05, dense_output=True)
    sol_070 = solve_ivp(lambda t, y: rhs(t, y, 0.70), (0.0, 600.0), y0_low, method="RK45", rtol=1e-10, atol=1e-12, max_step=0.05, dense_output=True)
    sol_076 = solve_ivp(lambda t, y: rhs(t, y, 0.76), (0.0, 600.0), y0_low, method="RK45", rtol=1e-10, atol=1e-12, max_step=0.05, dense_output=True)

    act2 = data["act2"]
    extra_sums = data["extra_alpha_trajectories"]
    ts_act = np.linspace(0.0, 600.0, 2401)
    Y_act2 = sol_act2.sol(ts_act)
    Y_050 = sol_050.sol(ts_act)
    Y_070 = sol_070.sol(ts_act)
    Y_076 = sol_076.sol(ts_act)
    p1_ts = sol_act1.sol(ts_act)[0]

    # --- Fig 1: Evolution & Phase Space ---
    fig1 = plt.figure(figsize=(16.2, 12.2), layout="constrained")
    fig1.suptitle(
        "Sandbox B: Coarse-Grained Dual-Module Weighted-Voting Dynamics — Three-Act Evolution & Phase Space",
        fontsize=15.5, fontweight="bold",
    )
    ax11, ax12, ax21, ax22 = fig1.subplots(2, 2).ravel()

    # (1,1) State evolution
    ax11.plot(ts_act, p1_ts, color=COLORS["act1"], lw=2.0, label=r"Act 1 $p(t)$ ($\alpha=1,\ z\equiv 0$)")
    ax11.plot(ts_act, Y_act2[0], color=COLORS["act2"], lw=2.5, label=r"Act 2 $p(t)$ ($\alpha=0$)")
    ax11.plot(ts_act, Y_070[0], color=COLORS["a070"], lw=2.0, ls="-.", label=r"$\alpha=0.70$ $p(t)$ (delayed transition)")
    ax11.plot(ts_act, Y_076[0], color=COLORS["a076"], lw=2.0, ls="--", label=r"$\alpha=0.76$ $p(t)$ (analgesic lock-in)")
    ax11.plot(ts_act, Y_act2[1], color=COLORS["s"], lw=2.0, label=r"Act 2 slow skill $s(t)$")
    ax11.plot(ts_act, Y_act2[2], color=COLORS["z"], lw=2.0, label=r"Act 2 tension $z(t)$")
    ax11.scatter([act2["t_z_peak"]], [act2["z_peak"]], color=COLORS["z"], s=38, zorder=6)
    ax11.annotate(
        f"$z$ surges to peak {act2['z_peak']:.4f}\n($t={act2['t_z_peak']:.2f}$), then decays",
        xy=(act2["t_z_peak"], act2["z_peak"]), xytext=(78, 0.80), fontsize=8.8, color="#7f3f00",
        arrowprops=dict(arrowstyle="->", color="#7f3f00", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff7e6", ec="#e0b070", alpha=0.92),
    )
    ax11.annotate(
        f"$z$ decays to small positive residual\n$z={act2['z_end']:.5f}>0$ ({100*act2['z_decay_fraction']:.2f}% decay)",
        xy=(200.0, float(sol_act2.sol(200.0)[2])), xytext=(68, 0.255), fontsize=8.5, color="#7f3f00",
        arrowprops=dict(arrowstyle="->", color="#7f3f00", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff7e6", ec="#e0b070", alpha=0.92),
    )
    ax11.annotate(
        f"Slow variable $s$ catches up to {act2['s_end']:.3f}",
        xy=(360.0, float(sol_act2.sol(360.0)[1])), xytext=(320, 0.56), fontsize=8.8, color="#1b5e20",
        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.28", fc="#edf7ed", ec="#8fbf8f", alpha=0.92),
    )
    ax11.set_xlim(0, 600)
    ax11.set_ylim(-0.03, 1.06)
    ax11.set_xlabel(r"Time $t$")
    ax11.set_ylabel(r"States: Share $p$ / Skill $s$ / Tension $z$")
    ax11.set_title(r"(1,1) Three-Act & Critical Comparison: $p(t),\ s(t),\ z(t)$")
    ax11.legend(loc="lower right", ncol=1, framealpha=0.94, fontsize=8.0)

    # (1,2) Utility evolution & transition dip
    U_act1 = utility(sol_act1.sol(ts_act)[0], sol_act1.sol(ts_act)[1])
    U_act2 = utility(Y_act2[0], Y_act2[1])
    U_050 = utility(Y_050[0], Y_050[1])
    U_070 = utility(Y_070[0], Y_070[1])
    U_076 = utility(Y_076[0], Y_076[1])
    ax12.fill_between(ts_act, U_act2, U_OLD, where=(U_act2 < U_OLD), interpolate=True,
                      color="#ff9f80", alpha=0.38, label=r"Act 2 transition dip ($\bar{U}(t)<0.60$)")
    ax12.plot(ts_act, U_act1, color=COLORS["act1"], lw=1.9, label=r"Act 1 $\bar{U}(t)$ ($\alpha=1$)")
    ax12.plot(ts_act, U_act2, color=COLORS["act2"], lw=2.4, label=r"Act 2 $\bar{U}(t)$ ($\alpha=0$)")
    ax12.plot(ts_act, U_050, color=COLORS["a050"], lw=1.5, ls=":", label=r"$\alpha=0.50$ $\bar{U}(t)$")
    ax12.plot(ts_act, U_070, color=COLORS["a070"], lw=1.9, ls="-.", label=r"$\alpha=0.70$ $\bar{U}(t)$")
    ax12.plot(ts_act, U_076, color=COLORS["a076"], lw=1.9, ls="--", label=r"$\alpha=0.76$ $\bar{U}(t)$")
    ax12.axhline(U_OLD, color="#444444", lw=1.5, ls="--", label=r"Old-tool baseline $U_{\mathrm{old}}=0.60$")
    ax12.axhline(0.45, color="#d62728", lw=1.4, ls=(0, (3, 2)), label="0.45 reference line")
    ax12.scatter([act2["t_dip"]], [act2["min_U"]], color="#b71c1c", s=45, zorder=7)
    ax12.annotate(
        f"Act 2 trough {act2['min_U']:.5f} ($t={act2['t_dip']:.2f}$)\n"
        f"+{act2['min_U'] - 0.45:.5f} above 0.45 ref.",
        xy=(act2["t_dip"], act2["min_U"]), xytext=(92, 0.458), fontsize=8.6, color="#8b0000",
        arrowprops=dict(arrowstyle="->", color="#8b0000", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.30", fc="#fff0f0", ec="#d98880", alpha=0.95),
    )
    ax12.scatter([act2["t_recross_Uold"]], [U_OLD], color="#333333", s=32, zorder=7)
    ax12.annotate(
        f"Recrosses $U_{{\\mathrm{{old}}}}=0.60$: $t={act2['t_recross_Uold']:.2f}$\nDip duration = {act2['duration_below_Uold']:.2f}",
        xy=(act2["t_recross_Uold"], U_OLD), xytext=(120, 0.642), fontsize=8.6, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#bbbbbb", alpha=0.93),
    )
    ax12.scatter([600.0], [act2["U_end"]], color=COLORS["act2"], s=40, zorder=7)
    ax12.annotate(
        f"Act 2 high steady $\\bar{{U}}_H^*={act2['U_end']:.5f}$",
        xy=(600.0, act2["U_end"]), xytext=(365, 0.785), fontsize=8.8, color="#8b0000",
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff5f5", ec="#d98880", alpha=0.93),
    )
    ax12.set_xlim(0, 600)
    ax12.set_ylim(0.42, 0.87)
    ax12.set_xlabel(r"Time $t$")
    ax12.set_ylabel(r"Net Utility $\bar{U}(t)$")
    ax12.set_title("(1,2) Net Utility Evolution & Transitional Pain Dip")
    ax12.legend(loc="lower right", framealpha=0.95, fontsize=7.5, ncol=1)

    # (2,1) 2D (p, s) phase portrait
    p_man = np.linspace(0.0, 1.0, 600)
    ax21.plot(p_man, s_of_p(p_man), color="#333333", lw=1.8, alpha=0.75, label=r"Slow manifold $s^*(p)=p/(p+0.25)$")
    ax21.scatter([fps[0]["p"]], [fps[0]["s"]], marker="o", s=105, fc="#1f77b4", ec="black", zorder=9, label=r"Act 1 equilibria ($\alpha=1$)")
    ax21.scatter([fps[1]["p"]], [fps[1]["s"]], marker="X", s=115, color=COLORS["saddle"], ec="black", zorder=9)
    ax21.scatter([fps[2]["p"]], [fps[2]["s"]], marker="*", s=190, color="#e6a100", ec="black", zorder=9)
    ax21.annotate(
        f"Comfort-zone eq.\n$p_L^*={p_L:.4f},\\ s_L^*={s_L:.4f}$", xy=(p_L, s_L), xytext=(0.45, 0.03), fontsize=8.4,
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef4fb", ec="#9bb8d3", alpha=0.93),
    )
    ax21.annotate(
        f"Unstable saddle\n$p_M^*={p_M:.4f},\\ s_M^*={fps[1]['s']:.4f}$", xy=(p_M, fps[1]["s"]), xytext=(0.20, 0.62), fontsize=8.4,
        arrowprops=dict(arrowstyle="->", color=COLORS["saddle"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf0ee", ec="#d8a59d", alpha=0.93),
    )
    ax21.annotate(
        f"High steady state\n$p_H^*={p_H:.4f},\\ s_H^*={fps[2]['s']:.4f}$", xy=(p_H, fps[2]["s"]), xytext=(0.60, 0.54), fontsize=8.4,
        arrowprops=dict(arrowstyle="->", color="#b8860b", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec="#d4b45a", alpha=0.93),
    )
    ax21.plot(Y_act2[0], Y_act2[1], color=COLORS["act2"], lw=2.3, label=r"Act 2 orbit ($\alpha=0$: crosses barrier)", zorder=5)
    add_arrows(ax21, Y_act2[0], Y_act2[1], COLORS["act2"], fractions=(0.30, 0.66))
    ax21.plot(Y_076[0], Y_076[1], color=COLORS["a076"], lw=2.4, ls="--", label=r"$\alpha=0.76$ orbit (trapped low)", zorder=5)
    add_arrows(ax21, Y_076[0], Y_076[1], COLORS["a076"], fractions=(0.42,), ms=14, min_span=0.020)
    ax21.scatter([Y_076[0, -1]], [Y_076[1, -1]], marker="s", s=42, color=COLORS["a076"], ec="#08606b", zorder=9)
    ax21.annotate(
        r"$\alpha=0.76$ terminal (locked low)", xy=(float(Y_076[0, -1]), float(Y_076[1, -1])), xytext=(0.12, 0.21),
        fontsize=8.0, color="#0e6f78", arrowprops=dict(arrowstyle="->", color=COLORS["a076"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#e9fbfc", ec="#8ecbd0", alpha=0.93), zorder=9,
    )
    ax21.scatter([p1_ts[0]], [sol_act1.sol(0.0)[1]], marker="o", s=70, fc="none", ec=COLORS["act1"], lw=1.8, zorder=8,
                 label=r"Act 1 orbit (stationary at IC)")
    ax21.set_xlim(-0.02, 1.03)
    ax21.set_ylim(-0.02, 0.88)
    ax21.set_xlabel(r"New-Tool Share $p$")
    ax21.set_ylabel(r"Slow Skill $s$")
    ax21.set_title(r"(2,1) 2D $(p,s)$ Phase Portrait: Slow Manifold, Equilibria & Orbits")
    ax21.legend(loc="upper left", framealpha=0.94, fontsize=8.0)

    # (2,2) 3D (p, s, z)
    ax22.remove()
    ax22 = fig1.add_subplot(2, 2, 4, projection="3d")
    t3d = np.linspace(0.0, 600.0, 1801)
    Y3_000, Y3_070, Y3_076 = sol_act2.sol(t3d), sol_070.sol(t3d), sol_076.sol(t3d)
    ax22.plot(Y3_000[0], Y3_000[1], Y3_000[2], color=COLORS["act2"], lw=2.3, label=r"$\alpha=0$: high-state transition")
    ax22.plot(Y3_070[0], Y3_070[1], Y3_070[2], color=COLORS["a070"], lw=2.0, ls="-.", label=r"$\alpha=0.70$: delayed transition")
    ax22.plot(Y3_076[0], Y3_076[1], Y3_076[2], color=COLORS["a076"], lw=2.2, ls="--", label=r"$\alpha=0.76$: analgesic lock-in")
    ax22.scatter([y0_low[0]], [y0_low[1]], [y0_low[2]], color="black", s=28, depthshade=False)
    ax22.scatter([act2["p_end"]], [act2["s_end"]], [act2["z_end"]], color=COLORS["act2"], marker="*", s=95, depthshade=False)
    ax22.scatter([extra_sums[1]["p_end"]], [extra_sums[1]["s_end"]], [extra_sums[1]["z_end"]], color=COLORS["a070"], marker="^", s=55, depthshade=False)
    ax22.scatter([extra_sums[2]["p_end"]], [extra_sums[2]["s_end"]], [extra_sums[2]["z_end"]], color=COLORS["a076"], marker="s", s=48, depthshade=False)
    ax22.set_xlim(0.0, 1.04)
    ax22.set_ylim(0.0, 0.88)
    ax22.set_zlim(0.0, 0.82)
    ax22.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax22.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax22.set_zticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax22.set_xlabel(r"New-Tool Share $p$", labelpad=8)
    ax22.set_ylabel(r"Slow Skill $s$", labelpad=8)
    ax22.set_zlabel(r"Tension $z$", labelpad=6)
    ax22.set_title(r"(2,2) 3D $(p,s,z)$ Phase Trajectories & Damping Lock-in")
    ax22.view_init(elev=22, azim=-125)
    ax22.set_box_aspect((1.12, 0.92, 0.80))
    ax22.legend(loc="upper left", framealpha=0.9, fontsize=8.2)
    ax22.grid(True, alpha=0.25)

    p1_png = FIG_EN_DIR / "sandbox_b_evolution_and_phase.png"
    p1_pdf = FIG_EN_DIR / "sandbox_b_evolution_and_phase.pdf"
    fig1.savefig(p1_png, dpi=300, bbox_inches="tight")
    fig1.savefig(p1_pdf, bbox_inches="tight")
    plt.close(fig1)
    print(f"  [OK] {p1_png.name} / .pdf")

    # --- Fig 2: Bifurcation & Alpha Sweep ---
    sn = data["static_analysis"]["saddle_node"]
    p_sn = sn["p_SN"]
    alpha_c_stat = sn["alpha_c_stat"]
    dyn = data["dynamic_bifurcation"]
    alpha_c_dyn = dyn["alpha_c_dyn"]
    diff_dyn_stat = dyn["difference_dyn_minus_stat"]
    bisect_lo_res = dyn["low_endpoint_check"]
    lower_scan = data["third_act_scan"]["lower_start"]
    upper_scan = data["third_act_scan"]["upper_start"]

    # Analytic static branches directly from static_scan + dense parameterization alpha(p)
    def alpha_of_p(p):
        H = p * (1.0 - p) * 0.40 * (p - 0.25) / (p + RHO) + MU * (1.0 - 2.0 * p)
        G = p * (1.0 - p) * 0.25 * (1.0 - p) / (p + RHO)
        return 1.0 + BETA * H / G

    p_low_dense = np.linspace(p_L, p_sn, 400)
    a_low_dense = np.array([alpha_of_p(pp) for pp in p_low_dense])
    U_low_dense = utility(p_low_dense, s_of_p(p_low_dense))
    p_mid_dense = np.linspace(p_sn, p_M, 400)
    a_mid_dense = np.array([alpha_of_p(pp) for pp in p_mid_dense])
    p_high_0 = data["static_analysis"]["alpha0_unique_high_equilibrium"]["p"]
    p_high_dense = np.linspace(p_H, p_high_0, 400)
    a_high_dense = np.array([alpha_of_p(pp) for pp in p_high_dense])
    U_high_dense = utility(p_high_dense, s_of_p(p_high_dense))

    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(15.4, 6.2), layout="constrained")
    fig2.suptitle(
        "Sandbox B: Utilitarian Suppression Sweep — Static Analytic vs. Dynamic Saddle-Node Bifurcation",
        fontsize=15.0, fontweight="bold",
    )
    _mant, _expo = f"{abs(diff_dyn_stat):.2e}".split("e")
    diff_abs_tex = f"{_mant}\\times 10^{{{int(_expo)}}}"

    lower_alphas = np.array([r["alpha"] for r in lower_scan])
    lower_p_end = np.array([r["p_end"] for r in lower_scan])
    lower_jumped = np.array([r["jumped"] for r in lower_scan])
    upper_alphas = np.array([r["alpha"] for r in upper_scan])
    upper_p_end = np.array([r["p_end"] for r in upper_scan])

    bx1.axvspan(0.0, alpha_c_stat, color="#fff2e3", alpha=0.62, zorder=0)
    bx1.axvspan(alpha_c_stat, 1.0, color="#e8f2fb", alpha=0.62, zorder=0)
    bx1.plot(a_high_dense, p_high_dense, color=COLORS["high"], lw=2.4, label="Analytic stable branch", zorder=6)
    bx1.plot(a_low_dense, p_low_dense, color=COLORS["high"], lw=2.4, zorder=6)
    bx1.plot(a_mid_dense, p_mid_dense, color="#555555", lw=2.0, ls="--", label="Analytic unstable saddle branch", zorder=6)
    bx1.scatter(lower_alphas[lower_jumped], lower_p_end[lower_jumped], s=14, color=COLORS["jump"], ec="#8a3d00", lw=0.5, alpha=0.86, zorder=5,
                label="Low-IC terminal (transitioned high)")
    bx1.scatter(lower_alphas[~lower_jumped], lower_p_end[~lower_jumped], s=16, marker="s", color=COLORS["lock"], ec="#08606b", lw=0.5, alpha=0.86, zorder=5,
                label="Low-IC terminal (locked low)")
    bx1.scatter(upper_alphas, upper_p_end, s=13, marker="D", fc="none", ec=COLORS["upper"], lw=0.9, alpha=0.72, zorder=5,
                label="High-IC terminal (stays high)")
    bx1.axvline(alpha_c_stat, color=COLORS["stat"], lw=1.8, ls="-", zorder=8, label=r"Static $\alpha_{c,\mathrm{stat}}$")
    bx1.axvline(alpha_c_dyn, color=COLORS["dyn"], lw=1.7, ls=(0, (4, 2)), zorder=8, label=r"Dynamic $\alpha_{c,\mathrm{dyn}}$ ($T=40000$)")

    bx1.text(0.18, 0.84, "Transition Corridor Open\n(Low IC $\\to$ High State)", fontsize=9.0, color="#9a4a00", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.30", fc="#fffaf4", ec="#e5b47d", alpha=0.94), zorder=8)
    bx1.text(0.79, 0.56, "Analgesic Lock-in Zone\n(Low IC trapped; High IC\nstays high: bistability)", fontsize=8.0, color="#17466f",
             ha="center", va="center", bbox=dict(boxstyle="round,pad=0.30", fc="#f5faff", ec="#93b8d8", alpha=0.94), zorder=8)
    bx1.annotate(
        f"$\\alpha_{{c,\\mathrm{{stat}}}}={alpha_c_stat:.8f}$", xy=(alpha_c_stat, 0.44), xytext=(0.45, 0.325),
        fontsize=8.3, color=COLORS["stat"], arrowprops=dict(arrowstyle="->", color=COLORS["stat"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["stat"], alpha=0.95), zorder=9,
    )
    bx1.annotate(
        f"$\\alpha_{{c,\\mathrm{{dyn}}}}={alpha_c_dyn:.8f}$\n($T=40000$, 18-step bisect; $\\Delta=-{diff_abs_tex}$)",
        xy=(alpha_c_dyn, 0.25), xytext=(0.425, 0.165), fontsize=7.6, color="#a35400",
        arrowprops=dict(arrowstyle="->", color=COLORS["dyn"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.23", fc="white", ec=COLORS["dyn"], alpha=0.95), zorder=9,
    )
    bx1.annotate("", xy=(0.975, 0.90), xytext=(0.975, 0.09), arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.2), zorder=4)
    bx1.text(0.948, 0.46, "Bistable hysteresis", rotation=90, fontsize=8.0, color="#444444", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.78))
    bx1.set_xlim(0.0, 1.0)
    bx1.set_ylim(-0.03, 1.05)
    bx1.set_xlabel(r"Utilitarian Analgesic Suppression $\alpha$")
    bx1.set_ylabel(r"Steady Share $p^*$ / Terminal $p_{\mathrm{end}}$")
    bx1.set_title(r"Static Branches & Dynamic Endpoints: $\alpha$-Bifurcation")
    bx1.legend(loc="center left", bbox_to_anchor=(0.005, 0.60), fontsize=7.0, framealpha=0.94, borderpad=0.32, labelspacing=0.30)

    axins = bx1.inset_axes([0.075, 0.055, 0.34, 0.305])
    inset_half = 1.35e-4
    axins.plot(a_low_dense, p_low_dense, color=COLORS["high"], lw=1.8)
    axins.plot(a_mid_dense, p_mid_dense, color="#555555", lw=1.5, ls="--")
    axins.axvline(alpha_c_stat, color=COLORS["stat"], lw=1.3, ls="-")
    axins.axvline(alpha_c_dyn, color=COLORS["dyn"], lw=1.3, ls=(0, (3, 2)))
    axins.scatter([alpha_c_stat], [p_sn], color=COLORS["stat"], s=18, zorder=6)
    axins.set_xlim(alpha_c_dyn - inset_half, alpha_c_stat + inset_half)
    axins.set_ylim(p_sn - 0.0042, p_sn + 0.0042)
    axins.set_title("Saddle-Node Zoom", fontsize=8.0, pad=3)
    axins.tick_params(labelsize=6.9)
    axins.set_xticks([0.73525, 0.73535, 0.73545])
    axins.set_xticklabels(["0.73525", "0.73535", "0.73545"])
    axins.set_yticks([0.058, 0.060, 0.062, 0.064])
    axins.grid(True, alpha=0.25)
    axins.text(0.03, 0.04, "Red: static\nOrange: dyn.", transform=axins.transAxes, fontsize=6.8, va="bottom", ha="left",
               bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#cccccc", alpha=0.88))

    # Right panel
    lower_U_end = np.array([r["U_end"] for r in lower_scan])
    lower_min_U = np.array([r["min_U"] for r in lower_scan])
    lower_T_jump = np.array([r["T_jump_p_0.5"] if r["T_jump_p_0.5"] is not None else np.nan for r in lower_scan], dtype=float)
    bx2.plot(a_high_dense, U_high_dense, color="#9e9e9e", lw=1.2, alpha=0.65, label=r"Static stable $\bar{U}^*$ (ref.)", zorder=2)
    bx2.plot(a_low_dense, U_low_dense, color="#9e9e9e", lw=1.2, alpha=0.65, zorder=2)
    bx2.plot(lower_alphas, lower_U_end, color=COLORS["high"], lw=1.8, marker="o", ms=3.4, label=r"Terminal $\bar{U}_{\mathrm{end}}$ (low IC)", zorder=4)
    bx2.plot(lower_alphas, lower_min_U, color=COLORS["act2"], lw=1.6, ls="--", marker="v", ms=3.4, alpha=0.9, label=r"Transition dip $\min_t \bar{U}(t)$", zorder=4)
    bx2.axhline(0.45, color=COLORS["dyn"], lw=1.3, ls=(0, (3, 2)), label="0.45 reference", zorder=3)
    bx2.axvline(alpha_c_stat, color=COLORS["stat"], lw=1.7, ls="-", zorder=3)
    bx2.axvline(alpha_c_dyn, color=COLORS["dyn"], lw=1.5, ls=(0, (4, 2)), zorder=3)
    bx2.set_xlim(0.0, 1.0)
    bx2.set_ylim(0.43, 0.87)
    bx2.set_xlabel(r"Utilitarian Analgesic Suppression $\alpha$")
    bx2.set_ylabel(r"Net Utility $\bar{U}^*$ / Dip $\min_t \bar{U}(t)$")
    bx2.set_title(r"Terminal Utility, Pain Dip & Transition Time vs. $\alpha$")
    bx2.grid(True, alpha=0.25)

    bx2.scatter([0.0], [act2["min_U"]], color="#8b0000", s=42, zorder=7)
    bx2.annotate(
        f"$\\alpha=0$ dip {act2['min_U']:.5f}\n+{act2['min_U'] - 0.45:.5f} above 0.45 ref.",
        xy=(0.0, act2["min_U"]), xytext=(0.05, 0.625), fontsize=7.9, color="#8b0000",
        arrowprops=dict(arrowstyle="->", color="#8b0000", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.26", fc="#fff2f2", ec="#d98880", alpha=0.94), zorder=8,
    )
    fold_U = sn["U_SN"]
    bx2.annotate(
        f"Utility cliff past $\\alpha_c$\n{act2['U_end']:.4f} $\\to$ {fold_U:.4f} (low branch)\nrising to {fps[0]['U']:.4f} at $\\alpha=1$",
        xy=(alpha_c_stat, 0.586), xytext=(0.28, 0.685), fontsize=7.9, color="#17466f",
        arrowprops=dict(arrowstyle="->", color="#17466f", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.28", fc="#f5faff", ec="#93b8d8", alpha=0.94), zorder=8,
    )
    bx2.annotate(
        f"High plateau $\\approx {act2['U_end']:.4f}$", xy=(0.24, data["static_analysis"]["alpha0_unique_high_equilibrium"]["U"]),
        xytext=(0.07, 0.798), fontsize=8.3, color="#17466f",
        arrowprops=dict(arrowstyle="->", color="#17466f", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#93b8d8", alpha=0.92), zorder=8,
    )

    bx2r = bx2.twinx()
    valid_tj = np.isfinite(lower_T_jump)
    bx2r.plot(lower_alphas[valid_tj], lower_T_jump[valid_tj], color=COLORS["right"], lw=1.7, marker="s", ms=3.4,
              label=r"Transition time $T_{\mathrm{jump}}$ (right, log)", zorder=5)
    lo_tj = bisect_lo_res["T_jump_p_0.5"]
    if lo_tj is not None:
        bx2r.scatter([bisect_lo_res["alpha"]], [lo_tj], color="#1b5e20", marker="*", s=95, zorder=8,
                     label=r"Bisection edge ($T=40000$)")
    bx2r.axhline(T_BISECT, color=COLORS["right"], lw=1.2, ls=":", alpha=0.8, label=r"$T=40000$ cutoff")
    bx2r.set_yscale("log")
    bx2r.set_ylim(5.0, 1.5e5)
    bx2r.set_ylabel(r"Transition Time $T_{\mathrm{jump}}$ (log scale)")
    bx2r.grid(False)
    bx2r.annotate(
        "Critical slowing down:\n$T_{\\mathrm{jump}} \\to T=40000$ cutoff",
        xy=(bisect_lo_res["alpha"], lo_tj if lo_tj is not None else 30000), xytext=(0.45, 7800),
        fontsize=7.9, color="#1b5e20", arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f1faf1", ec="#8fbf8f", alpha=0.94), zorder=9,
    )
    h1, l1 = bx2.get_legend_handles_labels()
    h2, l2 = bx2r.get_legend_handles_labels()
    bx2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.6, framealpha=0.96, ncol=2, columnspacing=0.9, handlelength=1.7)

    p2_png = FIG_EN_DIR / "sandbox_b_bifurcation.png"
    p2_pdf = FIG_EN_DIR / "sandbox_b_bifurcation.pdf"
    fig2.savefig(p2_png, dpi=300, bbox_inches="tight")
    fig2.savefig(p2_pdf, bbox_inches="tight")
    plt.close(fig2)
    print(f"  [OK] {p2_png.name} / .pdf")


# ===========================================================================
# 4. Sandbox C 1.0: Purely Blind Symmetric Corridor & 3-Generation Relay
# ===========================================================================
def render_sandbox_c() -> None:
    set_english_style(base_font=10.0, grid=True)
    data = _load_json("sandbox_c_results.json")
    m1 = data["module1_blind_two_module"]
    m3 = data["module3_multigeneration_relay"]

    U_OLD, U_FLOOR = 0.60, 0.54
    MU, GAMMA, DELTA, BETA = 0.005, 0.04, 0.01, 1.30
    DELTA0_BASE, SLOPE_OFFSET = 0.40, 0.40
    U3_BASE, U3_SLOPE = 0.52, 0.88
    KAPPA_ALPHA0 = 1.0 / BETA
    T_STAGE1, T_STAGE2_END = 350.0, 1000.0

    COL_T1 = "#1f4e79"
    COL_TRUE = "#1f4e79"
    COL_T2 = "#d97706"
    COL_FALSE = "#d97706"
    COL_T3 = "#2e7d32"
    COL_LOCK = "#c0392b"
    COL_REF = "#7f8c8d"

    def s_of_p(p):
        return GAMMA * p / (DELTA + GAMMA * p)

    def u_true(s, d0=DELTA0_BASE):
        return (U_OLD - d0) + (SLOPE_OFFSET + d0) * s

    def kappa_req_true(p, d0=DELTA0_BASE):
        g = u_true(s_of_p(p), d0) - U_OLD
        return -(p * (1.0 - p) * g + MU * (1.0 - 2.0 * p)) / (p * (1.0 - p) * (1.0 - 2.0 * p) ** 3)

    def rhs_true(t, y, alpha):
        p, s, z = y
        return [
            p * (1.0 - p) * (u_true(s) - U_OLD + z * (1.0 - 2.0 * p)) + MU * (1.0 - 2.0 * p),
            GAMMA * p * (1.0 - s) - DELTA * s,
            (1.0 - alpha) * (1.0 - 2.0 * p) ** 2 - BETA * z,
        ]

    def rhs_false(t, y, alpha):
        p, s, z = y
        return [
            p * (1.0 - p) * (-DELTA0_BASE + z * (1.0 - 2.0 * p)) + MU * (1.0 - 2.0 * p),
            GAMMA * p * (1.0 - s) - DELTA * s,
            (1.0 - alpha) * (1.0 - 2.0 * p) ** 2 - BETA * z,
        ]

    def rhs_m3(t, y, alpha):
        p1, p2, s2, s3, z = y
        p3 = 1.0 - p1 - p2
        U1, U2, U3 = U_OLD, u_true(s2), U3_BASE + U3_SLOPE * s3
        f1, f2, f3 = U1 + z * (1.0 / 3.0 - p1), U2 + z * (1.0 / 3.0 - p2), U3 + z * (1.0 / 3.0 - p3)
        fb = p1 * f1 + p2 * f2 + p3 * f3
        phi_h = (3.0 * (p1 * p1 + p2 * p2 + p3 * p3) - 1.0) / 2.0
        return [
            p1 * (f1 - fb) + MU * (1.0 - 3.0 * p1),
            p2 * (f2 - fb) + MU * (1.0 - 3.0 * p2),
            GAMMA * p2 * (1.0 - s2) - DELTA * s2,
            GAMMA * p3 * (1.0 - s3) - DELTA * s3,
            (1.0 - alpha) * phi_h - BETA * z,
        ]

    ic = m1["initial_low_steady"]
    y0 = [ic["p"], ic["s"], ic["z"]]
    sol_true_a0 = solve_ivp(lambda t, y: rhs_true(t, y, 0.0), (0.0, 500.0), y0, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)
    sol_lock = solve_ivp(lambda t, y: rhs_true(t, y, 0.72), (0.0, 500.0), y0, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)
    sol_false_a0 = solve_ivp(lambda t, y: rhs_false(t, y, 0.0), (0.0, 500.0), y0, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)

    t_show = np.linspace(0.0, 500.0, 1001)
    yt = sol_true_a0.sol(t_show)
    yl = sol_lock.sol(t_show)
    yf = sol_false_a0.sol(t_show)
    true_u = (1.0 - yt[0]) * U_OLD + yt[0] * u_true(yt[1])
    lock_u = (1.0 - yl[0]) * U_OLD + yl[0] * u_true(yl[1])
    false_u = U_OLD - DELTA0_BASE * yf[0]

    base_cmp = m1["baseline_comparison_alpha0"]
    rec_final_true = base_cmp["true_alpha0"]["final"]
    rec_lock_low = base_cmp["true_alpha0_72_locked"]["final"]
    rec_false_eq = base_cmp["false_alpha0"]["final"]
    min_ubar_true = base_cmp["true_alpha0"]["min_Ubar"]
    t_min_true = base_cmp["true_alpha0"]["t_min"]

    sn = m1["static_saddle_node"]
    p_sn, kappa_c, alpha_c_stat = sn["p_SN"], sn["kappa_c"], sn["alpha_c_stat"]
    alpha_c_dyn = m1["dynamic_saddle_node_bisection"]["alpha_c_dyn"]
    fps = m1["alpha1_fixed_points"]

    # Static branches for (1,2)
    p_low = np.linspace(fps[0]["p"], p_sn, 300)
    a_low = 1.0 - BETA * np.array([kappa_req_true(float(pp)) for pp in p_low])
    p_mid = np.linspace(p_sn, fps[1]["p"], 300)
    a_mid = 1.0 - BETA * np.array([kappa_req_true(float(pp)) for pp in p_mid])
    p_high = np.linspace(rec_final_true["p"], fps[2]["p"], 300)
    a_high = 1.0 - BETA * np.array([kappa_req_true(float(pp)) for pp in p_high])
    a_false_line = np.linspace(0.0, 1.0, 120)
    p_false_line = []
    for aa in a_false_line:
        kk = (1.0 - aa) / BETA
        p_false_line.append(brentq(lambda p: p * (1.0 - p) * (-DELTA0_BASE + kk * (1.0 - 2.0 * p) ** 3) + MU * (1.0 - 2.0 * p), 1e-6, 0.499))

    # Sparse dynamic verification markers matching original
    a_dyn_low = np.linspace(0.70, 1.0, 10)
    p_dyn_low = [solve_ivp(lambda t, y: rhs_true(t, y, float(aa)), (0.0, 3000.0), y0, method="RK45", rtol=1e-9, atol=1e-11).y[0, -1] for aa in a_dyn_low]
    y0_hi = [rec_final_true["p"], rec_final_true["s"], rec_final_true["z"]]
    a_dyn_hi = np.linspace(0.0, 1.0, 11)
    p_dyn_hi = [solve_ivp(lambda t, y: rhs_true(t, y, float(aa)), (0.0, 2000.0), y0_hi, method="RK45", rtol=1e-9, atol=1e-11).y[0, -1] for aa in a_dyn_hi]

    # --- Fig 1: 2x2 Blind Symmetric Corridor ---
    fig = plt.figure(figsize=(16.2, 12.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.965, top=0.925, bottom=0.065, hspace=0.31, wspace=0.22)
    fig.suptitle(
        "Sandbox C: Purely Blind Symmetric Dual-Module Dynamics — Anti-Homeostatic Tension & Robust Self-Iteration Corridor",
        fontsize=14.6, fontweight="bold", y=0.978,
    )

    # (1,1) Same-parameter comparison
    inner = gs[0, 0].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.10)
    ax1 = fig.add_subplot(inner[0])
    ax1u = fig.add_subplot(inner[1], sharex=ax1)
    ax1.set_title("(1) Same-Parameter Screening: True vs. False Innovation ($\\alpha=0$) & Lock-in ($\\alpha=0.72$)",
                  loc="left", fontsize=11.0, fontweight="bold", pad=7)
    ax1.plot(t_show, yt[0], color=COL_TRUE, lw=2.5, label=r"True innovation $\alpha=0$ (high coexistence)")
    ax1.plot(t_show, yl[0], color=COL_LOCK, lw=2.1, ls="--", label=r"True innovation $\alpha=0.72$ (locked low)")
    ax1.plot(t_show, yf[0], color=COL_FALSE, lw=2.3, ls="-.", label=r"False innovation $\alpha=0$ (auto stop-loss)")
    ax1.axhline(0.5, color="#7f8c8d", lw=0.9, ls=":", alpha=0.8)
    ax1.set_ylabel(r"Share $p(t)$")
    ax1.set_ylim(-0.01, 0.96)
    ax1.set_xlim(0.0, 500.0)
    ax1.legend(loc="upper left", framealpha=0.92, fontsize=8.0)
    ax1.text(
        0.41, 0.43,
        f"True $\\alpha=0$: $p_H^*={rec_final_true['p']:.4f}$ (old fallback {rec_final_true['old_share']*100:.2f}%)\n"
        f"Analgesic $\\alpha=0.72$: $p^*={rec_lock_low['p']:.4f}$ (locked)\n"
        f"False $\\alpha=0$: $p_{{\\mathrm{{false}}}}^*={rec_false_eq['p']:.4f}$ (stop-loss)",
        transform=ax1.transAxes, fontsize=7.8, va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )
    plt.setp(ax1.get_xticklabels(), visible=False)

    ax1u.axhline(U_OLD, color="#555555", lw=1.1, ls=":", label=r"Old baseline $U_{\mathrm{old}}=0.60$")
    ax1u.plot(t_show, true_u, color=COL_TRUE, lw=2.5)
    ax1u.plot(t_show, lock_u, color=COL_LOCK, lw=2.1, ls="--")
    ax1u.plot(t_show, false_u, color=COL_FALSE, lw=2.3, ls="-.")
    ax1u.scatter([t_min_true], [min_ubar_true], color=COL_TRUE, s=42, zorder=5, ec="white", lw=0.8)
    ax1u.annotate(
        f"True-tool dip {min_ubar_true:.4f}\n($t={t_min_true:.2f}$)", xy=(t_min_true, min_ubar_true), xytext=(62, 0.548),
        fontsize=8.0, arrowprops=dict(arrowstyle="->", color=COL_TRUE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax1u.annotate(
        f"False-tool stop-loss {rec_false_eq['U_bar']:.4f} (>0.55)", xy=(500, rec_false_eq["U_bar"]), xytext=(255, 0.536),
        fontsize=7.9, arrowprops=dict(arrowstyle="->", color=COL_FALSE, lw=0.9),
    )
    ax1u.annotate(f"Steady {rec_final_true['U_bar']:.4f}", xy=(500, rec_final_true["U_bar"]), xytext=(390, 0.742), fontsize=8.0, color=COL_TRUE)
    ax1u.set_xlabel(r"Time $t$")
    ax1u.set_ylabel(r"Net Utility $\bar{U}(t)$")
    ax1u.set_ylim(0.532, 0.802)
    ax1u.set_xlim(0.0, 500.0)
    ax1u.legend(loc="center right", framealpha=0.92, fontsize=8.0)

    # (1,2) Bifurcation diagram
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title(r"(2) Purely Blind Symmetric Model: Suppression Bifurcation ($p^*$ vs. $\alpha$)", loc="left", fontsize=11.0, fontweight="bold", pad=7)
    ax2.plot(a_low, p_low, color=COL_TRUE, lw=2.4, label="Analytic stable lower branch")
    ax2.plot(a_mid, p_mid, color=COL_TRUE, lw=1.7, ls="--", label="Analytic unstable saddle branch")
    ax2.plot(a_high, p_high, color=COL_TRUE, lw=2.4, label="Analytic stable upper branch")
    ax2.plot(a_false_line, p_false_line, color=COL_FALSE, lw=2.0, ls="-.", label=r"False-innovation stop-loss $p_{\mathrm{false}}^*(\alpha)$")
    ax2.scatter(a_dyn_low, p_dyn_low, s=40, fc="white", ec=COL_LOCK, lw=1.6, zorder=6, label="Dynamic endpoint (low IC)")
    ax2.scatter(a_dyn_hi, p_dyn_hi, s=38, marker="^", fc="#f7f9fc", ec=COL_TRUE, lw=1.4, zorder=5, label="Dynamic endpoint (high IC)")
    ax2.axvline(alpha_c_stat, color=COL_LOCK, lw=1.5, ls="-", label=f"Static $\\alpha_{{c,\\mathrm{{stat}}}}={alpha_c_stat:.6f}$")
    ax2.axvline(alpha_c_dyn, color="#e67e22", lw=1.7, ls="--", label=f"Dynamic $\\alpha_{{c,\\mathrm{{dyn}}}}={alpha_c_dyn:.6f}$")
    ax2.scatter([alpha_c_stat], [p_sn], marker="*", s=170, color=COL_LOCK, ec="white", lw=0.8, zorder=8)
    ax2.annotate(
        f"Static saddle-node\n($\\alpha_{{c,\\mathrm{{stat}}}}={alpha_c_stat:.6f}$, $p_{{\\mathrm{{SN}}}}={p_sn:.5f}$)",
        xy=(alpha_c_stat, p_sn), xytext=(0.28, 0.235), fontsize=7.9,
        arrowprops=dict(arrowstyle="->", color=COL_LOCK, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax2.scatter([0.0], [rec_final_true["p"]], color=COL_TRUE, s=38, zorder=6)
    ax2.scatter([0.0], [rec_false_eq["p"]], color=COL_FALSE, s=38, zorder=6)
    ax2.annotate(f"$p_H^*={rec_final_true['p']:.4f}$", xy=(0.0, rec_final_true["p"]), xytext=(0.05, 0.895), fontsize=8.0, color=COL_TRUE,
                 arrowprops=dict(arrowstyle="->", color=COL_TRUE, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.92))
    ax2.annotate(f"$p_{{\\mathrm{{false}}}}^*={rec_false_eq['p']:.4f}$", xy=(0.0, rec_false_eq["p"]), xytext=(0.06, 0.165), fontsize=8.0, color="#b35a00",
                 arrowprops=dict(arrowstyle="->", color=COL_FALSE, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#e0c9a6", alpha=0.92))
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel(r"Suppression Coefficient $\alpha$ ($\kappa=(1-\alpha)/\beta$)")
    ax2.set_ylabel(r"Steady Share $p^*$")
    ax2.legend(loc="center left", bbox_to_anchor=(0.012, 0.53), fontsize=7.0, framealpha=0.93, ncol=1)

    ins = ax2.inset_axes([0.57, 0.40, 0.39, 0.33])
    p_il = np.linspace(p_sn - 0.0030, p_sn, 200)
    a_il = 1.0 - BETA * np.array([kappa_req_true(float(pp)) for pp in p_il])
    p_im = np.linspace(p_sn, p_sn + 0.0030, 200)
    a_im = 1.0 - BETA * np.array([kappa_req_true(float(pp)) for pp in p_im])
    ins.plot(a_il, p_il, color=COL_TRUE, lw=1.8)
    ins.plot(a_im, p_im, color=COL_TRUE, lw=1.2, ls="--")
    ins.axvline(alpha_c_stat, color=COL_LOCK, lw=1.3)
    ins.axvline(alpha_c_dyn, color="#e67e22", lw=1.4, ls="--")
    ins.scatter([alpha_c_stat], [p_sn], marker="*", s=80, color=COL_LOCK, ec="white", zorder=6)
    ins.set_xlim(alpha_c_dyn - 4.5e-5, alpha_c_stat + 4.5e-5)
    ins.set_ylim(p_sn - 0.0045, p_sn + 0.0045)
    ins.xaxis.set_major_formatter(FormatStrFormatter("%.5f"))
    ins.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ins.tick_params(labelsize=6.6)
    ins.set_title("Saddle-Node Zoom", fontsize=7.8, pad=3)
    ins.text(0.28, 0.95, f"Dyn.\n{alpha_c_dyn:.6f}", transform=ins.transAxes, fontsize=5.8, color="#b35a00", ha="center", va="top")
    ins.text(0.72, 0.95, f"Stat.\n{alpha_c_stat:.6f}", transform=ins.transAxes, fontsize=5.8, color=COL_LOCK, ha="center", va="top")
    ins.set_facecolor("#fbfbfb")

    # (2,1) 1D kappa scan
    ax3 = fig.add_subplot(gs[1, 0])
    kscan = m1["kappa_scan_1d"]
    kappa_up = kscan["kappa_upper"]
    arrs = kscan["arrays"]
    ks = np.asarray(arrs["kappa"], dtype=float)
    ut_s = np.asarray(arrs["U_bar_true"], dtype=float)
    uf_s = np.asarray(arrs["U_bar_false"], dtype=float)
    pt_s = np.asarray(arrs["p_true"], dtype=float)
    pf_s = np.asarray(arrs["p_false"], dtype=float)

    ax3.set_title(r"(3) 1D Exploration Drive Sweep ($\Delta_0=0.40,\ \kappa\in[0,2.0]$): Three Regimes",
                  loc="left", fontsize=11.0, fontweight="bold", pad=7)
    ax3.axvspan(0.0, kappa_c, color="#f4cccc", alpha=0.72, zorder=0)
    ax3.axvspan(kappa_c, kappa_up, color="#d9ead3", alpha=0.76, zorder=0)
    ax3.axvspan(kappa_up, 2.0, color="#fce5cd", alpha=0.78, zorder=0)
    ax3.axvline(kappa_c, color=COL_LOCK, lw=1.5, ls="--")
    ax3.axvline(kappa_up, color=COL_FALSE, lw=1.5, ls="--")
    ax3.axvline(KAPPA_ALPHA0, color="#555555", lw=1.1, ls=":", alpha=0.85)
    ax3.plot(ks, ut_s, color=COL_TRUE, lw=2.5, label=r"True innovation $\bar{U}_{\mathrm{true}}^*(\kappa)$")
    ax3.plot(ks, uf_s, color=COL_FALSE, lw=2.4, label=r"False innovation $\bar{U}_{\mathrm{false}}^*(\kappa)$")
    ax3.axhline(U_OLD, color="#555555", lw=1.1, ls=":", label=f"Old baseline $U_{{\\mathrm{{old}}}}={U_OLD:.2f}$")
    ax3.axhline(U_FLOOR, color=COL_LOCK, lw=1.3, ls="--", label=f"Survival floor $U_{{\\mathrm{{floor}}}}={U_FLOOR:.2f}$")
    ax3.text(kappa_c * 0.5, 0.861, "Lock-in\nZone", ha="center", va="top", fontsize=8.4, color="#7b241c", fontweight="bold")
    ax3.text(0.5 * (kappa_c + kappa_up), 0.861, "Robust Self-Iteration Corridor", ha="center", va="top", fontsize=8.8, color="#1e5631", fontweight="bold")
    ax3.text(0.5 * (kappa_up + 2.0), 0.861, "Over-Exploration\nBleeding Zone", ha="center", va="top", fontsize=8.2, color="#7e4a12", fontweight="bold")
    ax3.text(kappa_c + 0.03, 0.514, f"$\\kappa_c={kappa_c:.4f}$", ha="left", va="bottom", fontsize=7.8, color=COL_LOCK,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#e6b0aa", alpha=0.92))
    ax3.text(kappa_up + 0.03, 0.514, f"$\\kappa_{{\\mathrm{{upper}}}}={kappa_up:.4f}$", ha="left", va="bottom", fontsize=7.8, color="#a85a00",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#f0c999", alpha=0.92))
    ax3.scatter([KAPPA_ALPHA0], [rec_final_true["U_bar"]], color=COL_TRUE, s=46, ec="white", zorder=6)
    ax3.scatter([KAPPA_ALPHA0], [rec_false_eq["U_bar"]], color=COL_FALSE, s=46, ec="white", zorder=6)
    ax3.annotate(
        f"Baseline point\n$\\kappa={KAPPA_ALPHA0:.4f}$\nTrue {rec_final_true['U_bar']:.4f} / False {rec_false_eq['U_bar']:.4f}",
        xy=(KAPPA_ALPHA0, rec_final_true["U_bar"]), xytext=(0.94, 0.780), fontsize=7.6,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#bbbbbb", alpha=0.93),
    )
    ax3.set_xlim(0.0, 2.0)
    ax3.set_ylim(0.500, 0.875)
    ax3.set_xlabel(r"Effective Exploration Drive $\kappa=(1-\alpha)/\beta$")
    ax3.set_ylabel(r"Steady Net Utility $\bar{U}^*(\kappa)$")

    ax3b = ax3.twinx()
    ax3b.plot(ks, pt_s, color=COL_TRUE, lw=1.2, ls=":", alpha=0.72, label=r"True share $p_{\mathrm{true}}^*$ (right)")
    ax3b.plot(ks, pf_s, color=COL_FALSE, lw=1.2, ls=":", alpha=0.80, label=r"False share $p_{\mathrm{false}}^*$ (right)")
    ax3b.set_ylim(0.0, 1.20)
    ax3b.set_ylabel(r"Steady Share $p^*(\kappa)$")
    ax3b.grid(False)
    ax3b.tick_params(labelsize=8.8)
    h3, l3 = ax3.get_legend_handles_labels()
    h3b, l3b = ax3b.get_legend_handles_labels()
    ax3.legend(h3 + h3b, l3 + l3b, loc="lower center", bbox_to_anchor=(0.56, 0.285), fontsize=6.9, ncol=2, framealpha=0.93)

    # (2,2) 2D Corridor Phase Diagram
    ax4 = fig.add_subplot(gs[1, 1])
    cpd = m1["corridor_phase_diagram"]
    dg = np.asarray(cpd["delta0_grid"], dtype=float)
    kc_eff = np.asarray(cpd["kappa_c_effective_nonnegative_grid"], dtype=float)
    ku_g = np.asarray(cpd["kappa_upper_grid"], dtype=float)
    ku_clip = np.clip(ku_g, 0.0, 1.8)
    kc_clip = np.clip(kc_eff, 0.0, 1.8)

    ax4.set_title(r"(4) 2D Self-Iteration Corridor ($\Delta_0\in[0.15,0.70]$, Baseline-Slice Closure)",
                  loc="left", fontsize=11.0, fontweight="bold", pad=7)
    ax4.fill_between(dg, 0.0, np.minimum(kc_clip, ku_clip), color="#f4cccc", alpha=0.85, zorder=1)
    ax4.fill_between(dg, kc_clip, ku_clip, where=(kc_clip <= ku_clip), interpolate=True, color="#d9ead3", alpha=0.88, zorder=1)
    ax4.fill_between(dg, np.maximum(kc_clip, ku_clip), 1.8, color="#fce5cd", alpha=0.90, zorder=1)
    ax4.fill_between(dg, ku_clip, kc_clip, where=(kc_clip >= ku_clip), interpolate=True, color="#e1d5e7", alpha=0.90, zorder=2)
    ax4.plot(dg, kc_clip, color=COL_LOCK, lw=2.5, zorder=4, label=r"Lower bound $\kappa_c(\Delta_0)$ (non-neg.)")
    ax4.plot(dg, ku_g, color="#1f4e79", lw=2.5, zorder=4, label=r"Upper bound $\kappa_{\mathrm{upper}}(\Delta_0)$")
    ax4.scatter([DELTA0_BASE], [KAPPA_ALPHA0], marker="*", s=240, color="#ffd966", ec="#333333", lw=1.0, zorder=8,
                label="Baseline (0.40, 0.769)")
    ce = cpd["closure_extended"]
    if ce["exists"]:
        d_cl, k_cl = ce["Delta0_max"], ce["kappa_at_closure"]
        ax4.scatter([d_cl], [k_cl], marker="D", s=95, color="#6c3483", ec="white", lw=1.1, zorder=9,
                    label=f"Numerical closure ($\\Delta_{{0,\\max}}={d_cl:.4f}$)")
        ax4.annotate(
            f"Numerical closure boundary\n$\\Delta_{{0,\\max}}={d_cl:.4f},\\ \\kappa={k_cl:.3f}$\n(Tier-3 baseline slice)",
            xy=(d_cl, k_cl), xytext=(0.575, 1.44), fontsize=7.4, ha="center", color="#4a235a",
            arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.26", fc="#f8f2fc", ec="#a569bd", alpha=0.95), zorder=10,
        )
    ax4.annotate(
        f"Baseline $\\Delta_0=0.40, \\kappa={KAPPA_ALPHA0:.3f}$\nTrue {rec_final_true['U_bar']:.4f} / False {rec_false_eq['U_bar']:.4f}",
        xy=(DELTA0_BASE, KAPPA_ALPHA0), xytext=(0.275, 0.76), fontsize=7.5, ha="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#bbbbbb", alpha=0.94),
    )
    ax4.text(0.565, 0.24, "Lock-in\nZone", ha="center", va="center", fontsize=8.8, color="#7b241c", fontweight="bold")
    ax4.text(0.295, 1.24, "Robust Self-Iteration\nCorridor", ha="center", va="center", fontsize=9.0, color="#1e5631", fontweight="bold")
    ax4.text(0.355, 1.63, "Over-Exploration Bleeding Zone", ha="center", va="center", fontsize=8.6, color="#7e4a12", fontweight="bold")
    ax4.set_xlim(0.15, 0.70)
    ax4.set_ylim(0.0, 1.8)
    ax4.set_xlabel(r"Initial Pain-Gap Depth $\Delta_0$")
    ax4.set_ylabel(r"Effective Exploration Drive $\kappa=(1-\alpha)/\beta$")
    ax4.legend(loc="lower left", fontsize=7.2, framealpha=0.94)

    p1_png = FIG_EN_DIR / "sandbox_c_blind_and_corridor.png"
    p1_pdf = FIG_EN_DIR / "sandbox_c_blind_and_corridor.pdf"
    fig.savefig(p1_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(p1_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {p1_png.name} / .pdf")

    # --- Fig 2: Three-Generation Simplex Relay ---
    s1_ic = m3["stage1"]["initial_condition"]
    sol_s1 = solve_ivp(lambda t, y: rhs_true(t, y, 0.0), (0.0, T_STAGE1), [s1_ic["p2"], s1_ic["s2"], s1_ic["z"]],
                       method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)
    ps = m3["stage2_setup"]["post_intro_state"]
    y0_m3 = [ps["p1"], ps["p2"], ps["s2"], ps["s3"], ps["z"]]
    sol_A = solve_ivp(lambda t, y: rhs_m3(t, y, 0.0), (T_STAGE1, T_STAGE2_END), y0_m3, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)
    sol_B = solve_ivp(lambda t, y: rhs_m3(t, y, 0.70), (T_STAGE1, T_STAGE2_END), y0_m3, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)
    sol_R = solve_ivp(lambda t, y: rhs_m3(t, y, 0.90), (T_STAGE1, T_STAGE2_END), y0_m3, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)

    t1p = np.linspace(0.0, T_STAGE1, 701)
    y1p = sol_s1.sol(t1p)
    p2_s1, p1_s1 = y1p[0], 1.0 - y1p[0]
    u_s1 = p1_s1 * U_OLD + p2_s1 * u_true(y1p[1])

    t2p = np.linspace(T_STAGE1, T_STAGE2_END, 651)
    def m3_curves(sol):
        Y = sol.sol(t2p)
        p1, p2, s2, s3 = Y[0], Y[1], Y[2], Y[3]
        p3 = 1.0 - p1 - p2
        ub = p1 * U_OLD + p2 * u_true(s2) + p3 * (U3_BASE + U3_SLOPE * s3)
        return p1, p2, p3, ub

    pA1, pA2, pA3, uA = m3_curves(sol_A)
    pB1, pB2, pB3, uB = m3_curves(sol_B)
    pR1, pR2, pR3, uR = m3_curves(sol_R)

    fig2, (axL, axR) = plt.subplots(1, 2, figsize=(16.2, 6.6), facecolor="white")
    fig2.subplots_adjust(left=0.06, right=0.975, top=0.86, bottom=0.12, wspace=0.23)
    fig2.suptitle(
        "Sandbox C: Three-Generation Simplex Coexistence Relay — Share Handoff & Stepwise Utility Transitions",
        fontsize=14.5, fontweight="bold", y=0.965,
    )

    axL.set_title(r"(1) Three-Generation Simplex Share Evolution ($t\in[0,1000]$)", loc="left", fontsize=11.6, fontweight="bold", pad=8)
    axL.plot(t1p, p1_s1, color=COL_T1, lw=2.2, label=r"Branch A ($\alpha=0$): $T_1$")
    axL.plot(t1p, p2_s1, color=COL_T2, lw=2.2, label=r"Branch A ($\alpha=0$): $T_2$")
    axL.plot(t2p, pA3, color=COL_T3, lw=2.6, label=r"Branch A ($\alpha=0$): $T_3$")
    axL.plot(t2p, pA1, color=COL_T1, lw=2.2)
    axL.plot(t2p, pA2, color=COL_T2, lw=2.2)
    axL.plot(t2p, pB1, color=COL_T1, lw=1.5, ls="--", alpha=0.82, label=r"Branch B ($\alpha=0.70$, dashed): $T_1/T_2/T_3$")
    axL.plot(t2p, pB2, color=COL_T2, lw=1.5, ls="--", alpha=0.82)
    axL.plot(t2p, pB3, color=COL_T3, lw=1.8, ls="--", alpha=0.88)
    axL.plot(t2p, pR1, color=COL_REF, lw=1.3, ls=":", alpha=0.75)
    axL.plot(t2p, pR2, color=COL_REF, lw=1.3, ls=":", alpha=0.75)
    axL.plot(t2p, pR3, color=COL_REF, lw=1.7, ls=":", alpha=0.95, label=r"Frozen ref. ($\alpha=0.90$, dotted): $T_1/T_2/T_3$")
    axL.axvline(T_STAGE1, color="#555555", lw=1.3, ls="--", alpha=0.85)
    axL.text(T_STAGE1 + 10, 0.985, "$t=350$ inject $T_3$\n($p_3=0.01$)", fontsize=7.6, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.9))

    t_cA = m3["branch_A_alpha0"]["t3_majority_time"]
    t_cB = m3["branch_B_alpha0_70"]["t3_majority_time"]
    axL.scatter([t_cA], [0.5], color=COL_T3, s=38, ec="white", zorder=8)
    axL.annotate(f"A handoff {t_cA:.1f}", xy=(t_cA, 0.5), xytext=(180, 0.61), fontsize=7.8, color=COL_T3,
                 arrowprops=dict(arrowstyle="->", color=COL_T3, lw=0.9))
    axL.scatter([t_cB], [0.5], color=COL_T2, marker="s", s=34, ec="white", zorder=8)
    axL.annotate(f"B delayed handoff {t_cB:.1f}\n($\\alpha=0.70$ not frozen)", xy=(t_cB, 0.5), xytext=(445, 0.345),
                 fontsize=7.6, color="#9a4a00", arrowprops=dict(arrowstyle="->", color=COL_T2, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#e0c9a6", alpha=0.9))
    axL.text(
        0.02, 0.988,
        f"A: T3 {pA3[-1]:.3f} | T1 {pA1[-1]:.3f} | T2 {pA2[-1]:.3f}\n"
        f"B($\\alpha$=.70): T3 {pB3[-1]:.3f} | T1 {pB1[-1]:.3f} | T2 {pB2[-1]:.3f}\n"
        f"$\\alpha$=.90: T2 {pR2[-1]:.3f} | T3 {pR3[-1]:.3f} | T1 {pR1[-1]:.3f}",
        transform=axL.transAxes, fontsize=6.8, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#bbbbbb", alpha=0.94), zorder=10,
    )
    axL.set_xlim(0.0, T_STAGE2_END)
    axL.set_ylim(-0.015, 1.02)
    axL.set_xlabel(r"Time $t$")
    axL.set_ylabel(r"Simplex Share $p_i(t)$")
    axL.legend(loc="center right", bbox_to_anchor=(0.992, 0.68), fontsize=7.2, framealpha=0.93)

    # Right: Net utility
    u_post = m3["stage2_setup"]["Ubar_post_intro"]
    t_full = np.concatenate([t1p, [T_STAGE1], t2p])
    uA_f = np.concatenate([u_s1, [u_post], uA])
    uB_f = np.concatenate([u_s1, [u_post], uB])
    uR_f = np.concatenate([u_s1, [u_post], uR])
    axR.set_title(r"(2) Two-Stage Net Utility $\bar{U}(t)$: Stepwise Leap & Pain Dips", loc="left", fontsize=11.6, fontweight="bold", pad=8)
    axR.axhline(U_OLD, color="#555555", lw=1.0, ls=":", alpha=0.85, label="Old baseline 0.60")
    axR.plot(t_full, uA_f, color=COL_TRUE, lw=2.5, label=r"Branch A ($\alpha=0$, two leaps)")
    axR.plot(t_full, uB_f, color=COL_FALSE, lw=2.2, ls="--", label=r"Branch B ($\alpha=0.70$ from $t=350$: delayed leap)")
    axR.plot(t_full, uR_f, color=COL_REF, lw=1.8, ls=":", label=r"Frozen ref. ($\alpha=0.90$: locked on $T_2$ plateau)")

    axR.scatter([m3["stage1"]["t_min"]], [m3["stage1"]["min_Ubar"]], color=COL_TRUE, s=44, ec="white", zorder=8)
    axR.annotate(f"Round-1 dip\n{m3['stage1']['min_Ubar']:.4f} @ $t={m3['stage1']['t_min']:.2f}$",
                 xy=(m3["stage1"]["t_min"], m3["stage1"]["min_Ubar"]), xytext=(55, 0.575), fontsize=7.8,
                 arrowprops=dict(arrowstyle="->", color=COL_TRUE, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.9))
    axR.scatter([m3["branch_A_alpha0"]["t_min_stage2"]], [m3["branch_A_alpha0"]["min_Ubar_stage2_t350_1000"]], color=COL_T3, s=44, ec="white", zorder=8)
    axR.annotate(f"Round-2 dip\n{m3['branch_A_alpha0']['min_Ubar_stage2_t350_1000']:.4f} @ $t={m3['branch_A_alpha0']['t_min_stage2']:.2f}$",
                 xy=(m3["branch_A_alpha0"]["t_min_stage2"], m3["branch_A_alpha0"]["min_Ubar_stage2_t350_1000"]), xytext=(362, 0.655), fontsize=7.8,
                 arrowprops=dict(arrowstyle="->", color=COL_T3, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.9))
    axR.axvline(T_STAGE1, color="#555555", lw=1.3, ls="--", alpha=0.85)
    axR.text(T_STAGE1 - 12, 0.96, "$t=350$\ninject $T_3$", fontsize=7.6, ha="right", va="top", color="#444444")
    u_s1_end = m3["stage1"]["terminal_t350"]["U_bar"]
    recA = m3["branch_A_alpha0"]["final_t1000"]
    recB = m3["branch_B_alpha0_70"]["final_t1000"]
    recR = m3["reference_frozen_alpha0_90"]["final_t1000"]
    axR.axhline(u_s1_end, color=COL_T2, lw=1.0, ls=":", alpha=0.7)
    axR.axhline(recA["U_bar"], color=COL_T3, lw=1.0, ls=":", alpha=0.65)
    axR.text(
        0.015, 0.985,
        f"Branch A: 0.60 $\\to$ Stage I {u_s1_end:.3f} $\\to$ Stage II {recA['U_bar']:.3f}\n"
        f"Branch B: $\\alpha=0.70$ still leaps at $t\\approx{t_cB:.1f}$ to {recB['U_bar']:.3f}\n"
        f"Frozen ref.: $\\alpha=0.90$ holds $T_2$ plateau {recR['U_bar']:.3f} ($p_3={recR['p3']:.3f}$)",
        transform=axR.transAxes, fontsize=7.2, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#bbbbbb", alpha=0.95), zorder=11,
    )
    a23 = m3["alpha_c_2to3_bisection"]["alpha_c_2to3"]
    axR.text(
        0.992, 0.035,
        f"Round-2 bifurcation threshold: $\\alpha_c^{{(2\\to 3)}}={a23:.6f}$\n"
        r"Since $\alpha=0.70 < \alpha_c^{(2\to 3)}$, $T_2$ era is not permanently frozen",
        transform=axR.transAxes, fontsize=7.7, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff8ef", ec=COL_T2, alpha=0.96), zorder=11,
    )
    axR.set_xlim(0.0, T_STAGE2_END)
    axR.set_ylim(0.530, 1.275)
    axR.set_xlabel(r"Time $t$")
    axR.set_ylabel(r"Net Utility $\bar{U}(t)$")
    axR.legend(loc="upper left", bbox_to_anchor=(0.012, 0.845), fontsize=7.2, framealpha=0.93)

    p2_png = FIG_EN_DIR / "sandbox_c_multigen_relay.png"
    p2_pdf = FIG_EN_DIR / "sandbox_c_multigen_relay.pdf"
    fig2.savefig(p2_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig2.savefig(p2_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"  [OK] {p2_png.name} / .pdf")


# ===========================================================================
# 5. Boss 2: Blind Exploration + Poison-Apple Three-Zone Phase & Trajectories
# ===========================================================================
def render_boss2() -> None:
    set_english_style(base_font=10.2, grid=False)
    data = _load_json("boss2_poison_corridor.json")

    COLOR_GREY, COLOR_GREEN, COLOR_RED = "#D6D6D6", "#A9D6BC", "#F1B6B2"
    ZONE_COLORS = [COLOR_GREY, COLOR_GREEN, COLOR_RED]
    COLOR_TRUE, COLOR_POISON = "#1F5C7A", "#B5533C"
    COLOR_U_OLD, COLOR_U_MET, COLOR_E_ZERO = "#5E5E5E", "#8A6D3B", "#8C2D2D"
    COLOR_LOCK_LINE, COLOR_BT_LINE, COLOR_POISON_LINE, COLOR_DYN_LINE = "#3A3A3A", "#1F5C7A", "#8C2D2D", "#5E3C73"

    U_OLD, U_CAND_BASE, SLOPE_TRUE, SLOPE_POISON = 0.60, 0.20, 0.80, 0.25
    MU, GAMMA, DELTA, BETA = 0.005, 0.04, 0.01, 1.2
    U_MET_BASE, E_MAX, T_END = 0.52, 5.0, 300.0

    ab = data["analytic_boundaries"]
    kappa_lock = ab["kappa_lock"]["value"]
    kappa_bt = ab["kappa_breakthrough_finite_T300"]["value"]
    kappa_pdeath = ab["kappa_poison_death_steady"]["value"]
    kappa_d1 = ab["kappa_death_1_T400"]["value"]

    pl = data["phase_diagram_left"]
    pr = data["phase_diagram_right"]
    k_grid = np.asarray(pl["kappa_grid"], dtype=float)
    q_grid = np.asarray(pl["q_poison_grid"], dtype=float)
    u_grid = np.asarray(pr["U_metabolic_grid"], dtype=float)
    left_zone = np.asarray(pl["zone_codes_grid"], dtype=int)
    left_surv = np.asarray(pl["survival_rate_mean"], dtype=float)
    left_bt = np.asarray(pl["breakthrough_rate_pooled"], dtype=float)
    right_zone = np.asarray(pr["zone_codes_grid"], dtype=int)
    closure = data["corridor_closure"]

    # --- Fig 1: Three-Zone 2D Phase Diagram ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.6, 6.6))
    fig.subplots_adjust(left=0.055, right=0.988, top=0.825, bottom=0.185, wspace=0.165)
    fig.suptitle(
        "Boss 2: Restoring Representational Blindness & the Poison-Apple Trap — Three-Zone Survival Corridor",
        x=0.5, y=0.975, fontsize=13.8, fontweight="bold", va="top",
    )
    cmap = ListedColormap(ZONE_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    # Left panel
    axL.pcolormesh(k_grid, q_grid, left_zone.T, cmap=cmap, norm=norm, shading="nearest", edgecolors="none", lw=0.0, rasterized=False, zorder=1)
    axL.set_xlim(0.0, 1.0)
    axL.set_ylim(0.0, 0.8)
    cs = axL.contour(k_grid, q_grid, left_surv.T, levels=[0.2, 0.4, 0.6, 0.8], colors="#263238", linewidths=0.85, alpha=0.82, zorder=3)
    axL.clabel(cs, fmt="S=%.1f", fontsize=6.8, inline=True, inline_spacing=2)
    cb = axL.contour(k_grid, q_grid, left_bt.T, levels=[0.25, 0.5, 0.75], colors="#1F4E79", linewidths=1.05, linestyles="dashed", alpha=0.9, zorder=4)
    axL.clabel(cb, fmt="B=%.2f", fontsize=6.8, inline=True, inline_spacing=2)
    axL.axvline(kappa_lock, color=COLOR_LOCK_LINE, lw=1.6, ls=(0, (5, 2.5)), zorder=6)
    axL.axvline(kappa_bt, color=COLOR_BT_LINE, lw=1.25, ls=(0, (2, 2)), zorder=6)
    axL.axvline(kappa_pdeath, color=COLOR_POISON_LINE, lw=1.75, ls=(0, (6, 2, 1.5, 2)), zorder=6)
    axL.axvline(kappa_d1, color=COLOR_DYN_LINE, lw=1.5, ls=(0, (1.5, 2)), zorder=6)

    rep_specs = [
        ("A", 0.12, 0.30, "o", (0.028, 0.105), "Grey: Comfort Lock-in"),
        ("B", 0.35, 0.30, "s", (0.030, 0.105), "Green: Survival Corridor"),
        ("C", 0.68, 0.30, "D", (0.040, 0.100), "Red: Blind Bankruptcy"),
    ]
    for lbl, kx, qy, mk, (dx, dy), desc in rep_specs:
        axL.scatter([kx], [qy], s=92, marker=mk, fc="white", ec="#111111", lw=1.7, zorder=12)
        axL.annotate(
            f"{lbl}  {desc}\n($\\kappa={kx:.2f},\\ q_{{\\mathrm{{poison}}}}={qy:.2f}$)",
            xy=(kx, qy), xytext=(kx + dx, qy + dy), fontsize=7.8, fontweight="bold", color="#111111", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#777777", alpha=0.90, lw=0.7),
            arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=2, shrinkB=4), zorder=13,
        )
    axL.text(
        0.992, 0.982,
        "Classification: S < 80% $\\to$ Red; else B < 50% $\\to$ Grey; else Green\n"
        "MC: 500 lives (5×100), $N_{\\mathrm{trials}}=8$, $T_{\\mathrm{round}}=300$, $U_{\\mathrm{met}}=0.52$",
        transform=axL.transAxes, ha="right", va="top", fontsize=6.7, color="#222222",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#BBBBBB", alpha=0.88, lw=0.6), zorder=14,
    )
    lh = [
        Line2D([0], [0], color="#263238", lw=1.0, label="Iso-survival contour S"),
        Line2D([0], [0], color="#1F4E79", lw=1.1, ls=(0, (4, 2.5)), label="Iso-breakthrough contour B"),
        Line2D([0], [0], color=COLOR_LOCK_LINE, lw=1.5, ls=(0, (5, 2.5)), label=f"$\\kappa_{{\\mathrm{{lock}}}}={kappa_lock:.4f}$ (static lock-in)"),
        Line2D([0], [0], color=COLOR_BT_LINE, lw=1.2, ls=(0, (2, 2)), label=f"$\\kappa_{{\\mathrm{{BT}}}}={kappa_bt:.4f}$ (T=300 leap)"),
        Line2D([0], [0], color=COLOR_POISON_LINE, lw=1.6, ls=(0, (6, 2, 1.5, 2)), label=f"$\\kappa_{{\\mathrm{{poison}}}}={kappa_pdeath:.4f}$ (steady balance)"),
        Line2D([0], [0], color=COLOR_DYN_LINE, lw=1.4, ls=(0, (1.5, 2)), label=f"$\\kappa_{{\\mathrm{{death,1}}}}={kappa_d1:.4f}$ (T=400 death)"),
    ]
    legL = axL.legend(handles=lh, loc="upper left", ncol=1, fontsize=7.0, frameon=True, framealpha=0.94, facecolor="white", edgecolor="#BBBBBB", borderpad=0.38, labelspacing=0.30)
    legL.get_frame().set_linewidth(0.6)
    axL.set_title(r"(a) Phase Diagram: Exploration Drive $\kappa$ vs. Poison Probability $q_{\mathrm{poison}}$ ($U_{\mathrm{met}}=0.52$)",
                  fontsize=10.6, fontweight="bold", pad=9)
    axL.set_xlabel(r"Exploration Drive $\kappa = (1-\alpha)/\beta$", fontsize=10.4)
    axL.set_ylabel(r"Poison-Apple Probability $q_{\mathrm{poison}}$", fontsize=10.4)
    axL.set_xticks(np.linspace(0, 1, 6))
    axL.set_yticks(np.linspace(0, 0.8, 5))

    # Right panel
    axR.pcolormesh(k_grid, u_grid, right_zone.T, cmap=cmap, norm=norm, shading="nearest", edgecolors="none", lw=0.0, rasterized=False, zorder=1)
    axR.set_xlim(0.0, 1.0)
    axR.set_ylim(0.46, 0.60)
    green_field = (right_zone == 1).T.astype(float)
    axR.contour(k_grid, u_grid, green_field, levels=[0.5], colors=["#225A41"], linewidths=1.35, alpha=0.95, zorder=5)
    axR.axhline(0.58, color="#3F3F3F", lw=1.15, ls=(0, (2, 2.2)), zorder=6)
    axR.text(0.012, 0.5812, "Primary scan ceiling 0.58", fontsize=7.2, color="#2D2D2D", ha="left", va="bottom", zorder=14,
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#BBBBBB", alpha=0.84, lw=0.5))

    u_cl, k_cl = closure["U_metabolic_max"], closure["kappa_at_closure"]
    axR.axhline(u_cl, color=COLOR_POISON_LINE, lw=1.6, ls=(0, (6, 2, 1.5, 2)), zorder=7)
    axR.scatter([k_cl], [u_cl], marker="*", s=190, fc="#7A1F1F", ec="white", lw=1.0, zorder=13)
    axR.annotate(
        f"Corridor Closure\n$U_{{\\mathrm{{met,max}}}}={u_cl:.6f}$\n$\\kappa^*={k_cl:.6f}$",
        xy=(k_cl, u_cl), xytext=(0.45, 0.5865), fontsize=7.8, fontweight="bold", color="#4E1111", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#8C4A4A", alpha=0.94, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#6E1B1B", lw=1.15, shrinkA=3, shrinkB=4), zorder=14,
    )
    axR.axhline(U_MET_BASE, color="#1F5C7A", lw=0.9, ls=(0, (1.2, 2.2)), alpha=0.8, zorder=6)
    axR.text(0.012, U_MET_BASE + 0.0010, r"Baseline $U_{\mathrm{met}}=0.52$", fontsize=7.1, color="#143D52", ha="left", va="bottom", zorder=14)

    for u_arr in (0.52, 0.58):
        j_idx = int(np.argmin(np.abs(u_grid - u_arr)))
        g_ks = k_grid[right_zone[:, j_idx] == 1]
        if len(g_ks) >= 2:
            x0, x1 = float(g_ks.min()), float(g_ks.max())
            axR.add_patch(FancyArrowPatch((x0, u_arr - 0.0045), (x1, u_arr - 0.0045), arrowstyle="<->", mutation_scale=9, lw=1.0, color="#184A33", zorder=11))
            axR.text(0.5 * (x0 + x1), u_arr - 0.0066, f"$\\Delta\\kappa={x1-x0:.3f}$", fontsize=6.9, color="#184A33", ha="center", va="top", zorder=12,
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72))

    rh = [
        Line2D([0], [0], color="#225A41", lw=1.35, label="Green corridor boundary"),
        Line2D([0], [0], color=COLOR_POISON_LINE, lw=1.6, ls=(0, (6, 2, 1.5, 2)), label="Corridor closure line"),
        Line2D([0], [0], marker="*", color="none", mfc="#7A1F1F", mec="white", ms=11, label="Closure point"),
        Line2D([0], [0], color="#3F3F3F", lw=1.15, ls=(0, (2, 2.2)), label="Primary ceiling 0.58"),
    ]
    legR = axR.legend(handles=rh, loc="lower right", fontsize=7.2, frameon=True, framealpha=0.93, facecolor="white", edgecolor="#BBBBBB", borderpad=0.40)
    legR.get_frame().set_linewidth(0.6)
    axR.set_title(r"(b) Metabolic Squeeze: $\kappa$ vs. $U_{\mathrm{metabolic}}$ ($q_{\mathrm{poison}}=0.30,\ T_{\mathrm{round}}=300$)",
                  fontsize=10.6, fontweight="bold", pad=9)
    axR.set_xlabel(r"Exploration Drive $\kappa = (1-\alpha)/\beta$", fontsize=10.4)
    axR.set_ylabel(r"Metabolic Baseline $U_{\mathrm{metabolic}}$", fontsize=10.4)
    axR.set_xticks(np.linspace(0, 1, 6))
    axR.set_yticks(np.arange(0.46, 0.601, 0.02))

    zh = [
        Patch(fc=COLOR_GREY, ec="#666666", lw=0.6, label="Grey: Comfort-Zone Lock-in"),
        Patch(fc=COLOR_GREEN, ec="#666666", lw=0.6, label="Green: Self-Iteration Survival Corridor"),
        Patch(fc=COLOR_RED, ec="#666666", lw=0.6, label="Red: Blind Trial-and-Error Bankruptcy"),
    ]
    fig.legend(handles=zh, loc="lower center", ncol=3, fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CCCCCC",
               framealpha=0.96, bbox_to_anchor=(0.5, 0.014), borderpad=0.45, columnspacing=1.6)
    fig.text(
        0.5, 0.088,
        "Note: Right panel scans [0.46, 0.58] on 61 rows (step 0.002) and extends 10 rows to 0.60 to expose corridor closure; "
        "above slow-manifold minimum 0.582843, true-tool drawdown diverges as κ → κ_lock+.",
        ha="center", va="center", fontsize=7.6, color="#333333",
    )
    p1_png = FIG_EN_DIR / "fig_boss2_three_zone_phase.png"
    p1_pdf = FIG_EN_DIR / "fig_boss2_three_zone_phase.pdf"
    fig.savefig(p1_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(p1_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {p1_png.name} / .pdf")

    # --- Fig 2: Three Representative Points Trajectories ---
    def sim_b2(kappa, slope):
        def rhs_b2(t, y):
            p, s, z = y
            return [
                p * (1.0 - p) * (U_CAND_BASE + slope * s - U_OLD + z) + MU * (1.0 - 2.0 * p),
                GAMMA * p * (1.0 - s) - DELTA * s,
                BETA * (kappa * (1.0 - p) - z),
            ]
        sol = solve_ivp(rhs_b2, (0.0, T_END), [0.0, 0.0, 0.0], method="RK45", rtol=1e-11, atol=1e-13, max_step=0.5, dense_output=True)
        t = np.linspace(0.0, T_END, int(round(T_END / 0.05)) + 1)
        Y = sol.sol(t)
        p, s = Y[0], Y[1]
        U = (1.0 - p) * U_OLD + p * (U_CAND_BASE + slope * s)
        # Reflected reserve E(t) <= E_MAX
        E = np.empty_like(t)
        E[0] = E_MAX
        death_t = None
        for i in range(1, len(t)):
            dt = t[i] - t[i - 1]
            dE = 0.5 * ((U[i - 1] - U_MET_BASE) + (U[i] - U_MET_BASE)) * dt
            en = E[i - 1] + dE
            if en > E_MAX:
                en = E_MAX
            if en <= 0.0 and death_t is None:
                frac = E[i - 1] / max(E[i - 1] - en, 1e-15)
                death_t = float(t[i - 1] + frac * dt)
                E[i] = 0.0
                break
            E[i] = en
        if death_t is not None:
            m = t <= death_t
            t_out = np.append(t[m], death_t)
            y_end = sol.sol(death_t)
            p_out = np.append(p[m], y_end[0])
            U_out = np.append(U[m], (1.0 - y_end[0]) * U_OLD + y_end[0] * (U_CAND_BASE + slope * y_end[1]))
            E_out = np.append(E[m], 0.0)
        else:
            t_out, p_out, U_out, E_out = t, p, U, E
        # Crossings
        idx_p = np.where(p_out >= 0.5)[0]
        p_cross = float(t_out[idx_p[0]]) if len(idx_p) else None
        idx_u = np.where(U_out < U_MET_BASE)[0]
        u_cross = float(t_out[idx_u[0]]) if len(idx_u) else None
        return t_out, p_out, U_out, E_out, death_t, p_cross, u_cross

    fig, axes = plt.subplots(3, 3, figsize=(15.2, 10.6), sharex="col")
    fig.subplots_adjust(left=0.062, right=0.988, top=0.855, bottom=0.112, wspace=0.155, hspace=0.25)
    fig.suptitle(
        "Boss 2: Coupled Dynamics at Three Representative Operating Points — True Tool vs. Poison Apple ($T_{\\mathrm{round}}=300$, $E(0)=E_{\\max}=5.0$)",
        x=0.5, y=0.982, fontsize=12.8, fontweight="bold", va="top",
    )
    fig.text(
        0.5, 0.928,
        "Multi-round blind-box protocol: $N_{\\mathrm{trials}}=8$, reset $(p_0,s_0,z_0)=(0,0,0)$ each round, inherited reserve $E(t)$ capped at $E_{\\max}=5.0$; bankruptcy if $E\\leq 0$.",
        ha="center", va="center", fontsize=8.4, color="#333333",
    )

    cols = [
        ("A_grey_lock", 0.12, "A · Grey: Comfort-Zone Lock-in ($\\kappa=0.12$)"),
        ("B_green_corridor", 0.35, "B · Green: Self-Iteration Corridor ($\\kappa=0.35$)"),
        ("C_red_bankruptcy", 0.68, "C · Red: Poison-Apple Bankruptcy ($\\kappa=0.68$)"),
    ]
    for j, (key, kval, ctitle) in enumerate(cols):
        tT, pT, UT, ET, dT, pcT, ucT = sim_b2(kval, SLOPE_TRUE)
        tP, pP, UP, EP, dP, pcP, ucP = sim_b2(kval, SLOPE_POISON)

        # Row 0: p(t)
        axp = axes[0, j]
        axp.axhspan(0.5, 1.03, color=COLOR_GREEN, alpha=0.10, zorder=0)
        axp.axhline(0.5, color="#555555", lw=1.0, ls=(0, (2, 2)), zorder=2)
        axp.plot(tT, pT, color=COLOR_TRUE, lw=2.1, label="True tool", zorder=4)
        axp.plot(tP, pP, color=COLOR_POISON, lw=2.1, ls=(0, (5, 2.3)), label="Poison apple", zorder=5)
        if dP is not None:
            axp.axvline(dP, color=COLOR_POISON, lw=1.0, ls=(0, (1.2, 2.0)), alpha=0.85, zorder=3)
        if pcT is not None:
            axp.scatter([pcT], [0.5], s=42, color=COLOR_TRUE, ec="white", lw=0.8, zorder=8)
            xy_lbl = (22.0, 0.62) if key == "B_green_corridor" else (95.0, 0.70)
            axp.annotate(f"$p=0.5$\n$t_\\times={pcT:.1f}$", xy=(pcT, 0.5), xytext=xy_lbl, fontsize=7.6, color=COLOR_TRUE,
                         fontweight="bold", bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#9CB8C4", alpha=0.88, lw=0.6),
                         arrowprops=dict(arrowstyle="-|>", color=COLOR_TRUE, lw=0.9), zorder=10)
        if key == "A_grey_lock":
            axp.text(0.97, 0.93, f"Locked: $p(T)$ True={pT[-1]:.4f} / Poison={pP[-1]:.4f}\nNeither reaches 0.5",
                     transform=axp.transAxes, ha="right", va="top", fontsize=7.5, color="#222222",
                     bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#BBBBBB", alpha=0.9, lw=0.6), zorder=11)
        elif key == "B_green_corridor":
            axp.text(0.97, 0.39, f"True: $p(T)={pT[-1]:.4f}$ (breakthrough)\nPoison: $p(T)={pP[-1]:.4f}$ (safe stop-loss)",
                     transform=axp.transAxes, ha="right", va="center", fontsize=7.5, color="#222222",
                     bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#BBBBBB", alpha=0.9, lw=0.6), zorder=11)
        else:
            axp.text(0.97, 0.80, f"True: leaps at $t_\\times={pcT:.1f}$\nPoison: bankrupt at $t_{{\\mathrm{{death}}}}={dP:.2f}$",
                     transform=axp.transAxes, ha="right", va="top", fontsize=7.5, color="#222222",
                     bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#BBBBBB", alpha=0.9, lw=0.6), zorder=11)
        axp.set_ylim(-0.02, 1.05)
        axp.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        axp.set_title(ctitle, fontsize=10.6, fontweight="bold", pad=8)
        if j == 0:
            axp.set_ylabel(r"Candidate Share $p(t)$", fontsize=10.2)
        axp.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#CCCCCC")

        # Row 1: E(t)
        axe = axes[1, j]
        axe.axhline(0.0, color=COLOR_E_ZERO, lw=1.25, ls=(0, (5, 2.2)), zorder=2)
        axe.axhline(E_MAX, color="#777777", lw=0.8, ls=(0, (1.5, 2.2)), alpha=0.8, zorder=1)
        axe.fill_between(tT, 0.0, ET, color=COLOR_TRUE, alpha=0.06, zorder=0)
        axe.plot(tT, ET, color=COLOR_TRUE, lw=2.1, zorder=4)
        axe.plot(tP, EP, color=COLOR_POISON, lw=2.1, ls=(0, (5, 2.3)), zorder=5)
        if dP is not None:
            axe.axvline(dP, color=COLOR_POISON, lw=1.0, ls=(0, (1.2, 2.0)), alpha=0.85, zorder=3)
            axe.scatter([dP], [0.0], marker="X", s=95, color=COLOR_POISON, ec="white", lw=0.9, zorder=10)
            axe.annotate(f"Poison bankruptcy\n$t_{{\\mathrm{{death}}}}={dP:.2f}$, $E=0$", xy=(dP, 0.0), xytext=(dP + 40.0, 1.25),
                         fontsize=7.7, color="#7A1F1F", fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C98B8B", alpha=0.93, lw=0.7),
                         arrowprops=dict(arrowstyle="-|>", color=COLOR_POISON, lw=1.0), zorder=11)
        if key in ("A_grey_lock", "B_green_corridor"):
            axe.text(0.97, 0.83, "Both True & Poison stay at $E\\equiv 5.0$\n(capped reserve, zero net bleeding)",
                     transform=axe.transAxes, ha="right", va="top", fontsize=7.5, color="#222222",
                     bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#BBBBBB", alpha=0.9, lw=0.6), zorder=11)
        else:
            idx_min = int(np.argmin(ET))
            E_dip, t_dip = float(ET[idx_min]), float(tT[idx_min])
            axe.annotate(f"True-tool drawdown {E_MAX - E_dip:.2f}\n$E_{{\\min}}={E_dip:.2f} \\to$ refills to 5.0",
                         xy=(t_dip, E_dip), xytext=(70.0, 3.05), fontsize=7.5, color=COLOR_TRUE, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#9CB8C4", alpha=0.92, lw=0.6),
                         arrowprops=dict(arrowstyle="-|>", color=COLOR_TRUE, lw=0.95), zorder=11)
        axe.text(0.015, 0.055, "Bankruptcy line $E=0$", transform=axe.transAxes, ha="left", va="bottom",
                 fontsize=7.5, color=COLOR_E_ZERO, fontweight="bold")
        axe.set_ylim(-0.22, 5.35)
        axe.set_yticks([0, 1, 2, 3, 4, 5])
        if j == 0:
            axe.set_ylabel(r"Survival Reserve $E(t)$", fontsize=10.2)

        # Row 2: Ubar(t)
        axu = axes[2, j]
        axu.axhspan(0.40, U_MET_BASE, color=COLOR_POISON, alpha=0.055, zorder=0)
        axu.axhline(U_OLD, color=COLOR_U_OLD, lw=1.15, ls=(0, (5, 2.2)), zorder=2)
        axu.axhline(U_MET_BASE, color=COLOR_U_MET, lw=1.25, ls=(0, (6, 2, 1.5, 2)), zorder=2)
        axu.plot(tT, UT, color=COLOR_TRUE, lw=2.1, zorder=4)
        axu.plot(tP, UP, color=COLOR_POISON, lw=2.1, ls=(0, (5, 2.3)), zorder=5)
        if dP is not None:
            axu.axvline(dP, color=COLOR_POISON, lw=1.0, ls=(0, (1.2, 2.0)), alpha=0.85, zorder=3)
            axu.scatter([dP], [UP[-1]], marker="X", s=75, color=COLOR_POISON, ec="white", lw=0.8, zorder=10)
        axu.text(0.992, U_OLD + 0.007, f"$U_{{\\mathrm{{old}}}}={U_OLD:.2f}$", transform=axu.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=7.5, color=COLOR_U_OLD, zorder=12,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
        axu.text(0.992, U_MET_BASE - 0.008, f"$U_{{\\mathrm{{met}}}}={U_MET_BASE:.2f}$", transform=axu.get_yaxis_transform(),
                 ha="right", va="top", fontsize=7.5, color=COLOR_U_MET, fontweight="bold", zorder=12,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78))
        if key == "A_grey_lock":
            axu.text(0.97, 0.95, "Both stay just below $U_{\\mathrm{old}}$\nNo breakthrough, no bleeding",
                     transform=axu.transAxes, ha="right", va="top", fontsize=7.5, color="#222222",
                     bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#BBBBBB", alpha=0.9, lw=0.6), zorder=11)
        elif key == "B_green_corridor":
            axu.text(0.97, 0.70, f"True final $\\bar{{U}}={UT[-1]:.3f}$ (well above $U_{{\\mathrm{{met}}}}$)\n"
                                 f"Poison min $\\bar{{U}}={np.min(UP):.3f} > 0.52$ (no bleeding)",
                     transform=axu.transAxes, ha="right", va="center", fontsize=7.4, color="#222222",
                     bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#BBBBBB", alpha=0.9, lw=0.6), zorder=11)
        else:
            axu.annotate(f"Poison drops below $U_{{\\mathrm{{met}}}}$\nat $t={ucP:.1f}$ $\\to$ continuous bleeding",
                         xy=(ucP, U_MET_BASE), xytext=(ucP + 55.0, 0.568), fontsize=7.5, color="#7A1F1F", fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#C98B8B", alpha=0.92, lw=0.6),
                         arrowprops=dict(arrowstyle="-|>", color=COLOR_POISON, lw=0.95), zorder=11)
        axu.set_ylim(0.42, 0.88)
        axu.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
        axu.set_xlim(0.0, T_END)
        axu.set_xticks([0, 50, 100, 150, 200, 250, 300])
        axu.set_xlabel(r"Time $t$", fontsize=10.0)
        if j == 0:
            axu.set_ylabel(r"Net Utility $\bar{U}(t)$", fontsize=10.2)

    lh2 = [
        Line2D([0], [0], color=COLOR_TRUE, lw=2.2, label="True-tool trajectory"),
        Line2D([0], [0], color=COLOR_POISON, lw=2.2, ls=(0, (5, 2.3)), label="Poison-apple trajectory"),
        Line2D([0], [0], color="#555555", lw=1.0, ls=(0, (2, 2)), label="Breakthrough threshold $p=0.5$"),
        Line2D([0], [0], color=COLOR_E_ZERO, lw=1.25, ls=(0, (5, 2.2)), label="Bankruptcy line $E=0$"),
        Line2D([0], [0], color="#777777", lw=0.9, ls=(0, (1.5, 2.2)), label="Reserve cap $E_{\\max}=5.0$"),
        Line2D([0], [0], color=COLOR_U_OLD, lw=1.15, ls=(0, (5, 2.2)), label="Old-tool baseline $U_{\\mathrm{old}}=0.60$"),
        Line2D([0], [0], color=COLOR_U_MET, lw=1.25, ls=(0, (6, 2, 1.5, 2)), label="Metabolic floor $U_{\\mathrm{met}}=0.52$"),
        Line2D([0], [0], marker="X", color="none", mfc=COLOR_POISON, mec="white", ms=8.5, label="Poison bankruptcy time"),
    ]
    fig.legend(handles=lh2, loc="lower center", ncol=4, fontsize=7.9, frameon=True, facecolor="white", edgecolor="#CCCCCC",
               framealpha=0.96, bbox_to_anchor=(0.5, 0.012), borderpad=0.42, columnspacing=1.3)
    p2_png = FIG_EN_DIR / "fig_boss2_trajectories.png"
    p2_pdf = FIG_EN_DIR / "fig_boss2_trajectories.pdf"
    fig.savefig(p2_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(p2_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {p2_png.name} / .pdf")


# ===========================================================================
# 6. Boss 3: Hero-Diary Distillation Controls & Typical OOD Trajectories
# ===========================================================================
def render_boss3(skip_fig2: bool = False) -> None:
    import boss3_hero_diary_distillation as b3

    set_english_style(base_font=10.2, grid=False)
    data = _load_json("boss3_hero_diary_distillation.json")
    axis_A_5 = data["axis_A_original_5_seeds"]["results"]
    axis_B_5 = data["axis_B_original_5_seeds"]["results"]
    axis_A_15 = data["axis_A_additional_15_seeds"]["results"]
    axis_B_15 = data["axis_B_additional_15_seeds"]["results"]
    controls = data["linear_and_residual_controls"]

    def series_ci(res, group, key):
        if group == "imitator" and key == "breakthrough_rate":
            m = np.array([p[group]["metrics"][key]["seed_level"]["rate"] for p in res], dtype=float)
            lo = np.array([p[group]["metrics"][key]["seed_level"]["wilson_95ci"][0] for p in res], dtype=float)
            hi = np.array([p[group]["metrics"][key]["seed_level"]["wilson_95ci"][1] for p in res], dtype=float)
            return m, lo, hi
        m = np.array([p[group]["metrics"][key]["mean"] for p in res], dtype=float)
        s = np.array([p[group]["metrics"][key].get("std", 0.0) for p in res], dtype=float)
        return m, m - s, m + s

    # --- Fig 1: Dual-Axis OOD Breakthrough Comparison ---
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(16.0, 6.8))
    fig.subplots_adjust(left=0.058, right=0.988, top=0.835, bottom=0.255, wspace=0.185)

    xA = np.array([p["delta0"] for p in axis_A_5], dtype=float)
    lin_A = np.array([r["breakthrough_rate"] for r in controls["pure_linear_ridge"]["axis_A"]], dtype=float)
    poly_A = np.array([r["breakthrough_rate"] for r in controls["poly2_ridge_no_invp"]["axis_A"]], dtype=float)
    rmlp_A = np.array([r["metrics"]["breakthrough_rate"]["mean"] for r in controls["residual_skip_mlp_5seeds"]["axis_A"]], dtype=float)

    axA.axvspan(0.292, 0.45, color=b3.COLOR_ID_BG, alpha=0.95, lw=0.0, zorder=0)
    axA.axvspan(0.45, 0.758, color=b3.COLOR_OOD_BG, alpha=0.95, lw=0.0, zorder=0)
    axA.axvline(0.45, color="#8C8C8C", lw=1.0, ls=(0, (4, 2)), zorder=1)
    nb_m, _, _ = series_ci(axis_A_5, "native", "breakthrough_rate")
    ib5_m, ib5_lo, ib5_hi = series_ci(axis_A_5, "imitator", "breakthrough_rate")
    ib15_m, ib15_lo, ib15_hi = series_ci(axis_A_15, "imitator", "breakthrough_rate")
    axA.fill_between(xA, ib5_lo, ib5_hi, color=b3.COLOR_IMIT_BREAK, alpha=0.13, lw=0.0, zorder=2)
    axA.fill_between(xA, ib15_lo, ib15_hi, color="#7A5195", alpha=0.15, lw=0.0, zorder=2)
    axA.plot(xA, nb_m, color=b3.COLOR_NATIVE_BREAK, lw=2.5, marker="o", ms=5.6, mfc="white", mew=1.5, zorder=7)
    axA.plot(xA, poly_A, color="#2E7D32", lw=2.0, ls=(0, (6, 2)), marker="D", ms=4.8, mfc="white", mew=1.35, zorder=6)
    axA.plot(xA, lin_A, color="#D97706", lw=1.9, ls=(0, (3, 2)), marker="^", ms=5.0, mfc="white", mew=1.35, zorder=6)
    axA.plot(xA, rmlp_A, color="#B85D6E", lw=1.8, ls=(0, (2, 1.8)), marker="v", ms=4.8, mfc="white", mew=1.3, zorder=5)
    axA.plot(xA, ib5_m, color=b3.COLOR_IMIT_BREAK, lw=2.0, ls=(0, (4.4, 2.2)), marker="s", ms=4.9, mfc="white", mew=1.35, zorder=5)
    axA.plot(xA, ib15_m, color="#7A5195", lw=2.05, ls="-", marker="P", ms=5.1, mfc="white", mew=1.35, zorder=5)
    axA.set_xlim(0.292, 0.758)
    axA.set_ylim(-0.055, 1.18)
    axA.set_xticks(xA)
    axA.set_xticklabels([f"{v:.2f}" for v in xA])
    axA.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axA.set_xlabel(r"Initial Pain-Gap Depth $\Delta_0$", labelpad=6)
    axA.set_ylabel("Breakthrough Rate (Shaded = Seed-Level Wilson 95% CI)", labelpad=7)
    axA.set_title(
        r"Axis A: Initial Pain-Gap Depth Sweep ($\gamma=0.04,\ T_{\mathrm{eval}}=400$)" + "\n"
        "Poly2 Ridge Achieves 100% OOD Breakthrough; GRU Stalling Is Architectural Saturation",
        fontsize=10.3, fontweight="bold", pad=10,
    )
    axA.text(0.371, 1.068, "ID Hero-Diary Region\n$\\Delta_0\\in[0.30,0.45]$", ha="center", va="bottom", fontsize=7.9, color="#28425F",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#B9CBDD", alpha=0.93, lw=0.7), zorder=10)
    axA.text(0.600, 1.068, "OOD Deep Pain-Gap Region\n$\\Delta_0\\in(0.45,0.75]$", ha="center", va="bottom", fontsize=7.9, color="#5B4A38",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D7C8B6", alpha=0.93, lw=0.7), zorder=10)

    gamma_B = np.array([p["gamma"] for p in axis_B_5], dtype=float)
    xB = b3.HERO_GAMMA / gamma_B
    lin_B = np.array([r["breakthrough_rate"] for r in controls["pure_linear_ridge"]["axis_B"]], dtype=float)
    poly_B = np.array([r["breakthrough_rate"] for r in controls["poly2_ridge_no_invp"]["axis_B"]], dtype=float)
    rmlp_B = np.array([r["metrics"]["breakthrough_rate"]["mean"] for r in controls["residual_skip_mlp_5seeds"]["axis_B"]], dtype=float)

    axB.set_xscale("log")
    axB.axvspan(0.72, 1.16, color=b3.COLOR_ID_BG, alpha=0.95, lw=0.0, zorder=0)
    axB.axvspan(1.16, 7.80, color=b3.COLOR_OOD_BG, alpha=0.95, lw=0.0, zorder=0)
    axB.axvline(1.16, color="#8C8C8C", lw=1.0, ls=(0, (4, 2)), zorder=1)
    nb2_m, _, _ = series_ci(axis_B_5, "native", "breakthrough_rate")
    ib2_5m, ib2_5lo, ib2_5hi = series_ci(axis_B_5, "imitator", "breakthrough_rate")
    ib2_15m, ib2_15lo, ib2_15hi = series_ci(axis_B_15, "imitator", "breakthrough_rate")
    axB.fill_between(xB, ib2_5lo, ib2_5hi, color=b3.COLOR_IMIT_BREAK, alpha=0.13, lw=0.0, zorder=2)
    axB.fill_between(xB, ib2_15lo, ib2_15hi, color="#7A5195", alpha=0.15, lw=0.0, zorder=2)
    axB.plot(xB, nb2_m, color=b3.COLOR_NATIVE_BREAK, lw=2.5, marker="o", ms=5.6, mfc="white", mew=1.5, zorder=7)
    axB.plot(xB, poly_B, color="#2E7D32", lw=2.0, ls=(0, (6, 2)), marker="D", ms=4.8, mfc="white", mew=1.35, zorder=6)
    axB.plot(xB, lin_B, color="#D97706", lw=1.9, ls=(0, (3, 2)), marker="^", ms=5.0, mfc="white", mew=1.35, zorder=6)
    axB.plot(xB, rmlp_B, color="#B85D6E", lw=1.8, ls=(0, (2, 1.8)), marker="v", ms=4.8, mfc="white", mew=1.3, zorder=5)
    axB.plot(xB, ib2_5m, color=b3.COLOR_IMIT_BREAK, lw=2.0, ls=(0, (4.4, 2.2)), marker="s", ms=4.9, mfc="white", mew=1.35, zorder=5)
    axB.plot(xB, ib2_15m, color="#7A5195", lw=2.05, ls="-", marker="P", ms=5.1, mfc="white", mew=1.35, zorder=5)
    axB.set_xlim(0.72, 7.80)
    axB.set_ylim(-0.055, 1.18)
    axB.set_xticks(xB)
    axB.set_xticklabels([f"{m:.2f}$\\times$\n$\\gamma={g:.3f}$" for m, g in zip(xB, gamma_B)], fontsize=7.9)
    axB.minorticks_off()
    axB.xaxis.set_minor_formatter(NullFormatter())
    axB.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.set_xlabel(r"Effective Pain-Duration Factor $0.04/\gamma$ (top) & Skill Ramp Rate $\gamma$ (bottom)", labelpad=6)
    axB.set_ylabel("Breakthrough Rate (Shaded = Seed-Level Wilson 95% CI)", labelpad=7)
    axB.set_title(
        r"Axis B: Slow-Ramp Prolonged-Pain Sweep ($\Delta_0=0.45,\ T_{\mathrm{eval}}=1200$)" + "\n"
        "All Linear, Poly2, Residual-MLP & GRU Controls Match 100% Breakthrough",
        fontsize=10.3, fontweight="bold", pad=10,
    )
    axB.text(1.04, 1.068, r"ID baseline $\gamma=0.04\ (1.00\times)$  |  OOD slow ramp ($1.33\times$–$6.67\times$)",
             ha="left", va="bottom", fontsize=7.8, color="#3D3D3D",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C9C2B7", alpha=0.93, lw=0.7), zorder=10)

    handles = [
        Line2D([0], [0], color=b3.COLOR_NATIVE_BREAK, lw=2.5, marker="o", ms=5.4, mfc="white", mew=1.5, label="Native Dual-Module Agent"),
        Line2D([0], [0], color="#2E7D32", lw=2.0, ls=(0, (6, 2)), marker="D", ms=4.8, mfc="white", mew=1.3, label="Poly2 Ridge (14 params, no $1/p$)"),
        Line2D([0], [0], color="#D97706", lw=1.9, ls=(0, (3, 2)), marker="^", ms=5.0, mfc="white", mew=1.3, label="Pure Linear Ridge (6 params)"),
        Line2D([0], [0], color="#B85D6E", lw=1.8, ls=(0, (2, 1.8)), marker="v", ms=4.8, mfc="white", mew=1.3, label="Linear-Skip Residual MLP (5 seeds)"),
        Line2D([0], [0], color=b3.COLOR_IMIT_BREAK, lw=2.0, ls=(0, (4.4, 2.2)), marker="s", ms=4.9, mfc="white", mew=1.3, label="5D-GRU Original 5 Seeds (Wilson 95% CI)"),
        Line2D([0], [0], color="#7A5195", lw=2.05, ls="-", marker="P", ms=5.1, mfc="white", mew=1.3, label="5D-GRU Additional 15 Seeds (Wilson 95% CI)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.050), ncol=3, frameon=True,
               facecolor="white", edgecolor="#CCCCCC", framealpha=0.96, fontsize=8.0, handlelength=2.2, columnspacing=1.1, borderpad=0.42)
    fig.text(
        0.5, 0.010,
        "Note: Bounded proportions strictly report seed-level Wilson 95% CI inside [0, 1] (no out-of-bounds mean ± std); original 5 seeds and additional 15 seeds are kept separate.",
        ha="center", va="bottom", fontsize=7.9, color="#444444",
    )
    p1_png = FIG_EN_DIR / "fig_boss3_breakthrough_comparison.png"
    p1_pdf = FIG_EN_DIR / "fig_boss3_breakthrough_comparison.pdf"
    fig.savefig(p1_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(p1_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {p1_png.name} / .pdf")

    if skip_fig2:
        print("  [SKIP] fig_boss3_failure_mode (--fast enabled)")
        return

    # --- Fig 2: Deterministic Replay of Original 5 GRU Seeds + Ridge Controls ---
    print("  [Boss 3 Fig 2] Replaying deterministic original 5 GRU seeds + Poly2/Linear Ridge...")
    t0 = time.perf_counter()
    train_corpus = b3.generate_corpus(b3.HERO_N, b3.HERO_T, b3.CORPUS_SEED, add_noise=True)
    val_corpus = b3.generate_corpus(b3.VAL_N, b3.HERO_T, b3.VAL_SEED, add_noise=False)
    cfg = {
        "epochs": b3.TRAIN_EPOCHS, "batch_traj": b3.TRAIN_BATCH_TRAJ, "window": b3.TRAIN_WINDOW,
        "lr_max": b3.ADAM_LR_MAX, "lr_min": b3.ADAM_LR_MIN, "eval_interval": b3.TRAIN_EVAL_INTERVAL_STEPS,
        "init_mode": "tiled_raw", "slope_raw": b3.TRAIN_INIT_SLOPE_RAW, "grad_clip": b3.GRAD_CLIP_NORM,
    }
    models, _ = b3.train_models_parallel(train_corpus, val_corpus, b3.MODEL_SEEDS, cfg, label="5D-GRU-orig5-en")
    _, _, ctrl_trajs = b3.run_linear_poly_rmlp_controls(train_corpus, val_corpus)
    axis_A_res, axis_B_res, _, _, state = b3.evaluate_axes(models)
    selA = b3._select_ood_figure_point(axis_A_res, 0.75, "delta0")
    selB = b3._select_ood_figure_point(axis_B_res, 0.006, "gamma")
    p0_idx = int(np.argmin(np.abs(b3.INIT_P0_VALUES - 0.02)))
    p0_val = float(b3.INIT_P0_VALUES[p0_idx])
    print(f"    Replay finished in {time.perf_counter() - t0:.1f}s")

    set_english_style(base_font=10.2, grid=False)
    fig = plt.figure(figsize=(15.8, 10.6))
    gs = fig.add_gridspec(2, 2, left=0.062, right=0.987, top=0.790, bottom=0.065, hspace=0.34, wspace=0.165)
    ax_tl = fig.add_subplot(gs[0, 0])
    ax_tr = fig.add_subplot(gs[0, 1], sharex=ax_tl)
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1], sharex=ax_bl)

    ptA = selA["selected"]
    d_fig, idxA = float(ptA["delta0"]), int(ptA["index"])
    tA = np.arange(b3.AXIS_A_T + 1, dtype=float)
    natA_p, natA_U = state["native_A"][d_fig]["P"][p0_idx], state["native_A"][d_fig]["Ubar"][p0_idx]
    imiA_p = [state["imitator_A"][si]["P"][idxA, p0_idx] for si in range(len(b3.MODEL_SEEDS))]
    imiA_U = [state["imitator_A"][si]["Ubar"][idxA, p0_idx] for si in range(len(b3.MODEL_SEEDS))]
    polyA_p, polyA_U = ctrl_trajs["poly2_ridge_no_invp"]["PA"][idxA, p0_idx], ctrl_trajs["poly2_ridge_no_invp"]["UA"][idxA, p0_idx]
    linA_p, linA_U = ctrl_trajs["pure_linear_ridge"]["PA"][idxA, p0_idx], ctrl_trajs["pure_linear_ridge"]["UA"][idxA, p0_idx]

    ptB = selB["selected"]
    g_fig, idxB = float(ptB["gamma"]), int(ptB["index"])
    tB = np.arange(b3.AXIS_B_T + 1, dtype=float)
    natB_p, natB_U = state["native_B"][g_fig]["P"][p0_idx], state["native_B"][g_fig]["Ubar"][p0_idx]
    imiB_p = [state["imitator_B"][si]["P"][idxB, p0_idx] for si in range(len(b3.MODEL_SEEDS))]
    imiB_U = [state["imitator_B"][si]["Ubar"][idxB, p0_idx] for si in range(len(b3.MODEL_SEEDS))]
    polyB_p, polyB_U = ctrl_trajs["poly2_ridge_no_invp"]["PB"][idxB, p0_idx], ctrl_trajs["poly2_ridge_no_invp"]["UB"][idxB, p0_idx]
    linB_p, linB_U = ctrl_trajs["pure_linear_ridge"]["PB"][idxB, p0_idx], ctrl_trajs["pure_linear_ridge"]["UB"][idxB, p0_idx]

    def plot_p(ax, t, nc, pc, lc, scs, ref_y, ref_lbl, ylim, title, ylabel):
        ax.axhline(ref_y, color="#7A7A7A", lw=1.05, ls=(0, (4, 2.4)), zorder=1.0, alpha=0.9)
        for si, c in enumerate(scs):
            ax.plot(t, c, color=b3.SEED_COLORS[si], lw=1.45, alpha=0.88, zorder=3.0 + 0.1 * si)
        ax.plot(t, lc, color="#D97706", lw=1.85, ls=(0, (3, 2)), zorder=6.5)
        ax.plot(t, pc, color="#2E7D32", lw=2.15, ls=(0, (6, 2)), zorder=7.5)
        ax.plot(t, nc, color=b3.COLOR_NATIVE_CURVE, lw=2.55, zorder=8.5)
        ax.set_xlim(0.0, float(t[-1]))
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            all_y = np.concatenate([nc, pc, lc, *scs, [ref_y]])
            lo, hi = float(np.min(all_y)), float(np.max(all_y))
            pad = max(0.018, 0.075 * (hi - lo))
            ax.set_ylim(lo - pad, hi + 0.82 * pad)
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=9)
        ax.set_ylabel(ylabel, labelpad=6)
        ax.text(0.985, ref_y, ref_lbl, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=7.4, color="#555555", zorder=12, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.78))

    plot_p(ax_tl, tA, natA_p, polyA_p, linA_p, imiA_p, 0.5, "Breakthrough threshold $p=0.5$", (-0.03, 1.045),
           f"Axis A · OOD Deep Gap ($\\Delta_0={d_fig:.2f},\\ \\gamma=0.04,\\ T=400$): Candidate Share $p(t)$\n"
           "Poly2 Ridge Tracks Native Breakthrough; Bounded 5D-GRU Stalls via Activation Saturation",
           r"Candidate Share $p(t)$")
    ax_tl.axhline(0.08, color="#9A9A9A", lw=0.85, ls=(0, (1.5, 2.4)), alpha=0.75, zorder=1.0)
    ax_tl.set_xlabel(r"Time $t$", labelpad=5)

    plot_p(ax_tr, tA, natA_U, polyA_U, linA_U, imiA_U, b3.U_OLD, r"$U_{\mathrm{old}}=0.60$", None,
           f"Axis A · OOD Deep Gap ($\\Delta_0={d_fig:.2f},\\ \\gamma=0.04,\\ T=400$): Net Utility $\\bar{{U}}(t)$",
           r"Net Utility $\bar{U}(t)$")
    ax_tr.set_xlabel(r"Time $t$", labelpad=5)
    ax_tr.tick_params(labelleft=True)

    plot_p(ax_bl, tB, natB_p, polyB_p, linB_p, imiB_p, 0.5, "Breakthrough threshold $p=0.5$", (-0.03, 1.045),
           f"Axis B · OOD Slow Ramp ($\\gamma={g_fig:.3f}$, ${b3.HERO_GAMMA/g_fig:.2f}\\times$ Pain Duration, $T=1200$): Share $p(t)$",
           r"Candidate Share $p(t)$")
    ax_bl.axhline(0.08, color="#9A9A9A", lw=0.85, ls=(0, (1.5, 2.4)), alpha=0.75, zorder=1.0)
    ax_bl.set_xlabel(r"Time $t$", labelpad=5)

    plot_p(ax_br, tB, natB_U, polyB_U, linB_U, imiB_U, b3.U_OLD, r"$U_{\mathrm{old}}=0.60$", None,
           f"Axis B · OOD Slow Ramp ($\\gamma={g_fig:.3f}$, ${b3.HERO_GAMMA/g_fig:.2f}\\times$ Pain Duration, $T=1200$): Net Utility $\\bar{{U}}(t)$",
           r"Net Utility $\bar{U}(t)$")
    ax_br.set_xlabel(r"Time $t$", labelpad=5)
    ax_br.tick_params(labelleft=True)

    fig.suptitle(
        f"Boss 3: Closed-Loop OOD Trajectories — Native vs. Poly2/Linear Ridge Controls vs. 5 Bounded 5D-GRU Seeds\n"
        f"(Representative Initial Condition $p_0={p0_val:.4f},\\ s_0=0.060$)",
        x=0.5, y=0.980, ha="center", va="top", fontsize=12.6, fontweight="bold", linespacing=1.28,
    )
    lh = [
        Line2D([0], [0], color=b3.COLOR_NATIVE_CURVE, lw=2.55, label="Native Dual-Module Agent"),
        Line2D([0], [0], color="#2E7D32", lw=2.15, ls=(0, (6, 2)), label="Poly2 Ridge (no $1/p$)"),
        Line2D([0], [0], color="#D97706", lw=1.85, ls=(0, (3, 2)), label="Pure Linear Ridge"),
    ] + [Line2D([0], [0], color=b3.SEED_COLORS[si], lw=1.6, label=f"5D-GRU Seed {si + 1}") for si in range(len(b3.MODEL_SEEDS))]
    fig.legend(handles=lh, loc="upper center", bbox_to_anchor=(0.5, 0.916), ncol=4, frameon=True,
               facecolor="white", edgecolor="#CCCCCC", framealpha=0.96, fontsize=8.3, handlelength=2.2, columnspacing=1.25)

    p2_png = FIG_EN_DIR / "fig_boss3_failure_mode.png"
    p2_pdf = FIG_EN_DIR / "fig_boss3_failure_mode.pdf"
    fig.savefig(p2_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(p2_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {p2_png.name} / .pdf")


# ===========================================================================
# 7. Boss 4: Part A (3-Tier Audit) & Part B (Equal-Authority Pure-alpha Fuse)
# ===========================================================================
def render_boss4() -> None:
    import boss4_sisyphus_and_protocol as b4

    set_english_style(base_font=10.0, grid=False)
    data = _load_json("boss4_sisyphus_and_protocol.json")
    part_a = data["part_a"]
    part_b = data["part_b"]
    rext = part_a["rigorous_extensions"]

    # Reconstruct fast ODE objects for Part A (~2s)
    low = part_a["low_comfort_state_alpha1"]
    ic1 = np.array([low.get("p", low.get("p_L", 0.01376158)), low.get("s", low.get("s_L", 0.0521743)), 0.0, 1.0], dtype=float)
    ic2 = b4.A_INIT_2.copy()
    sol1 = b4.integrate_a(b4.PRIOR_A, ic1, 1300.0, rtol=1e-10, atol=1e-12, max_step=1.0, dense=True)
    sol2 = b4.integrate_a(b4.PRIOR_A, ic2, 1300.0, rtol=1e-10, atol=1e-12, max_step=1.0, dense=True)

    hopf_m = rext["high_k_hopf_primary_Uc05824"]
    Uc_v, lp_v, lm_v, k_H = 0.5824, 0.35, 0.015, hopf_m["k_H"]

    def eq_r(pp, kv):
        ss = pp / (pp + 0.25)
        ub = b4.u_bar_a(pp, ss)
        arg = kv * (Uc_v - ub)
        sg = 1.0 / (1.0 + math.exp(-arg)) if arg >= 0 else math.exp(arg) / (1.0 + math.exp(arg))
        al = (lp_v * sg) / (lp_v * sg + lm_v * (1.0 - sg))
        zz = (1.0 - al) * (1.0 - pp) * (1.0 - ss) / 1.2
        return pp * (1.0 - pp) * (0.80 * ss - 0.40 + zz) + 0.005 * (1.0 - 2.0 * pp), ss, zz, al

    def get_r(kv):
        g = np.linspace(0.015, 0.14, 250)
        vs = [eq_r(float(x), kv)[0] for x in g]
        for i in range(len(g) - 1):
            if vs[i] * vs[i + 1] <= 0:
                return brentq(lambda x: eq_r(x, kv)[0], float(g[i]), float(g[i + 1]), xtol=1e-14)
        raise RuntimeError("Root not found")

    ks_h3 = np.linspace(150.0, k_H + 150.0, 60)
    vals_h3 = []
    for kv in ks_h3:
        rr = get_r(float(kv))
        _, ss, zz, al = eq_r(rr, float(kv))
        c = np.poly(b4.jacobian_a(rr, ss, zz, al, Uc_v, lp_v, lm_v, float(kv)))
        vals_h3.append(float(c[1] * c[2] * c[3] - c[3] ** 2 - c[1] ** 2 * c[4]))
    eqh = hopf_m["equilibrium"]
    sol_h = solve_ivp(lambda t, y: b4.rhs_a(t, y, Uc_v, lp_v, lm_v, k_H + 30.0), (0.0, 2500.0),
                      [eqh["p"] + 5e-5, eqh["s"], eqh["z"], eqh["alpha"]], method="Radau", rtol=1e-11, atol=1e-13, dense_output=True)

    hyb_m = rext["hybrid_hysteresis_057_059_saltation"]
    xon, xoff = np.array(hyb_m["x_on_h_on"], dtype=float), np.array(hyb_m["x_on_h_off"], dtype=float)

    def f_hyb(t, x, mode):
        pp, ss, zz, al = x
        return [
            pp * (1.0 - pp) * (0.80 * ss - 0.40 + zz) + 0.005 * (1.0 - 2.0 * pp),
            0.04 * pp * (1.0 - ss) - 0.01 * ss,
            (1.0 - al) * (1.0 - pp) * (1.0 - ss) - 1.2 * zz,
            0.35 * (1.0 - al) if mode == 1 else -0.015 * al,
        ]

    s1_h = solve_ivp(lambda t, y: f_hyb(t, y, 1), (0.0, hyb_m["T1_sedating"]), xon, method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
    s2_h = solve_ivp(lambda t, y: f_hyb(t, y, 0), (0.0, hyb_m["T2_weaning"]), xoff, method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)

    lag_m = rext["smooth_5d_perception_lag_monodromy"]
    lp = lag_m["parameters"]

    def f5(t, x):
        pp, ss, zz, al, uh = x
        ub = b4.u_bar_a(pp, ss)
        arg = lp["k_test"] * (lp["U_comfort"] - uh)
        sg = 1.0 / (1.0 + math.exp(-arg)) if arg >= 0 else math.exp(arg) / (1.0 + math.exp(arg))
        return [
            pp * (1.0 - pp) * (0.80 * ss - 0.40 + zz) + 0.005 * (1.0 - 2.0 * pp),
            0.04 * pp * (1.0 - ss) - 0.01 * ss,
            (1.0 - al) * (1.0 - pp) * (1.0 - ss) - 1.2 * zz,
            lp["lambda_plus"] * sg * (1.0 - al) - lp["lambda_minus"] * (1.0 - sg) * al,
            (ub - uh) / lp["tau_lag"],
        ]

    sol5_spin = solve_ivp(f5, (0.0, 3500.0), [0.085, 0.25, 0.15, 0.74, 0.585], method="Radau", rtol=1e-11, atol=1e-13)
    T5 = lag_m["period_T"]
    sol5_plot = solve_ivp(f5, (0.0, 2.5 * T5), sol5_spin.y[:, -1], method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)

    # --- Fig 1: Boss 4 Part A ---
    base = part_a["baseline"]
    attr = base["attractor_equilibrium"]
    alpha_c = part_a["static_bifurcation"]["alpha_c_stat"]
    Uc = float(b4.PRIOR_A["U_comfort"])
    iv_cert = rext["tier2_low_gain_box_iv_certification"]

    fig = plt.figure(figsize=(16.4, 11.4), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.060, right=0.958, top=0.895, bottom=0.065, wspace=0.265, hspace=0.335)
    fig.suptitle(
        "Boss 4 Part A: Rigorous 3-Tier Audit of the Adaptive Utilitarian Welfare Officer\n"
        "Low-Gain Interval Certification, High-k Supercritical Hopf, Hybrid Saltation & Smooth 5D Perception-Lag Cycles",
        fontsize=13.2, fontweight="bold", y=0.975, linespacing=1.30,
    )

    # (1,1) Low-gain focus + Tier-2 IV
    ax1 = fig.add_subplot(gs[0, 0])
    b4._style_axes(ax1)
    t_show = np.linspace(0.0, 1200.0, 3601)
    Y1, Y2 = sol1.sol(t_show), sol2.sol(t_show)
    U1 = b4.u_bar_a(Y1[0], Y1[1])
    ax1.plot(t_show, Y1[0], color=b4.COL_P, lw=1.9, zorder=3)
    ax1.plot(t_show, Y1[3], color=b4.COL_A, lw=1.9, zorder=3)
    ax1.plot(t_show, Y2[0], color=b4.COL_P, lw=1.15, ls=(0, (4, 2.2)), alpha=0.8, zorder=3)
    ax1.plot(t_show, Y2[3], color=b4.COL_A, lw=1.15, ls=(0, (4, 2.2)), alpha=0.8, zorder=3)
    ax1.axhline(alpha_c, color=b4.COL_AC, lw=1.25, ls=(0, (7, 2.5)), zorder=2)
    ax1.set_ylim(0.0, 1.06)
    ax1.set_xlim(0.0, 1200.0)
    ax1.set_xlabel(r"Time $t$")
    ax1.set_ylabel(r"Share $p$ / Adaptive Sedation $\alpha$")
    ax1_r = ax1.twinx()
    ax1_r.plot(t_show, U1, color=b4.COL_U, lw=1.9, zorder=3)
    ax1_r.axhline(Uc, color=b4.COL_UC, lw=1.25, ls=(0, (3, 2)), zorder=2)
    ax1_r.set_ylim(0.540, 0.615)
    ax1_r.set_ylabel(r"Net Utility $\bar{U}$", color=b4.COL_U)
    ax1_r.tick_params(axis="y", colors=b4.COL_U)
    ax1_r.spines["right"].set_color(b4.COL_U)
    ax1.set_title(
        f"(1,1) Low-Gain Prior ($U_c={Uc:.3f},\\ k=150 \\in [80,300]$):\n"
        "Stable Focus Convergence & Tier-2 mpmath.iv Certification",
        fontsize=10.3, fontweight="bold", pad=9,
    )
    h1 = [
        Line2D([0], [0], color=b4.COL_P, lw=1.8, label=r"$p(t)$ (solid=IC1, dash=IC2)"),
        Line2D([0], [0], color=b4.COL_A, lw=1.8, label=r"$\alpha(t)$"),
        Line2D([0], [0], color=b4.COL_U, lw=1.8, label=r"$\bar{U}(t)$ (right axis)"),
        Line2D([0], [0], color=b4.COL_AC, lw=1.25, ls=(0, (7, 2.5)), label=rf"$\alpha_c={alpha_c:.4f}$"),
    ]
    ax1.legend(handles=h1, loc="upper right", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    iv_box = (
        "[Tier-2 Outward-Rounded Certification: mpmath.iv (18 dps)]\n"
        f"• Low-gain box $k\\in[80,300]$: {iv_cert['total_certified_no_hopf_leaves']} leaves certified no local Hopf\n"
        f"• Unresolved boxes = {iv_cert['total_unresolved_boxes']}; complement root-free = {iv_cert['complementary_no_eq_certified']}\n"
        "• Caveat: No Poincaré–Bendixson in $\\mathbb{R}^4$ (local Hopf only)\n"
        f"• Focus: ($p^*={attr['p']:.4f},\\ \\alpha^*={attr['alpha']:.4f}$), amp.={base['long_time_validation_ic1']['steady_p_amplitude']:.1e}"
    )
    ax1_r.text(0.28, 0.44, iv_box, transform=ax1_r.transAxes, ha="left", va="top", fontsize=6.8, color="#222222", linespacing=1.35,
               bbox=dict(boxstyle="round,pad=0.28", fc="#FBF9F5", ec="#B9B0A4", lw=0.8, alpha=0.97), zorder=20)

    # (1,2) High-k Hopf
    ax2 = fig.add_subplot(gs[0, 1])
    b4._style_axes(ax2)
    ax2.axvspan(80.0, 300.0, color="#DCEBDD", alpha=0.55, label=r"Original low-gain box $k\in[80,300]$")
    ax2.axhline(0.0, color="#666666", lw=1.05, ls="--", zorder=2)
    ax2.plot(ks_h3, vals_h3, color=b4.COL_P, lw=2.1, label=r"Routh–Hurwitz $H_3(k)$", zorder=4)
    ax2.scatter([k_H], [0.0], color="#8C3B3B", s=85, zorder=6, ec="white", lw=0.8, label=rf"Supercritical Hopf $k_H={k_H:.2f}$")
    ax2.axvline(k_H, color="#8C3B3B", lw=1.1, ls=(0, (4, 2)), zorder=3)
    ax2.set_xlim(80.0, k_H + 180.0)
    ax2.set_xlabel(r"Switch Steepness $k$ ($U_c=0.5824,\ \lambda_+=0.35,\ \lambda_-=0.015$)")
    ax2.set_ylabel(r"Routh–Hurwitz Discriminant $H_3(k)$")
    ax2.set_title(
        "(1,2) Three-Pole Negative Feedback Instability at High Gain:\n"
        f"Finite-Steepness Supercritical Hopf at $k_H={k_H:.3f}$ ($l_1={hopf_m['kuznetsov_l1']:.2f}<0$)",
        fontsize=10.3, fontweight="bold", pad=9,
    )
    ax2.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.93, edgecolor="#CCCCCC")

    ins_h = ax2.inset_axes([0.14, 0.43, 0.47, 0.45])
    th_plot = np.linspace(2350.0, 2430.0, 1200)
    Yh = sol_h.sol(th_plot)
    ins_h.plot(th_plot - 2350.0, (Yh[0] - eqh["p"]) * 1e4, color="#8C3B3B", lw=1.35)
    ins_h.set_title(f"Radau Stiff Check $k=k_H+30$ ($T_0\\approx{hopf_m['period_T0']:.2f}$)", fontsize=7.0, pad=3)
    ins_h.set_xlabel(r"$\Delta t$", fontsize=6.6, labelpad=1)
    ins_h.set_ylabel(r"$(p-p^*)\times 10^4$", fontsize=6.6, labelpad=1)
    ins_h.tick_params(labelsize=6.3, pad=1)
    ins_h.grid(True, color="#E8E8E8", lw=0.5)
    ins_h.set_facecolor("#FCFBF8")
    stiff30 = hopf_m["stiff_solver_verification"][1]["solvers"]
    h_info = (
        f"Transversality $d(\\mathrm{{Re}}\\,\\lambda)/dk = {hopf_m['transversality_dRe_dk']:+.2e} > 0$\n"
        f"Symbolic Kuznetsov $l_1 = {hopf_m['kuznetsov_l1']:.3f} < 0$ (supercritical)\n"
        f"$k_H+30$ $\\Delta p$: Radau={stiff30['Radau']['ptp_p']:.3e} vs. BDF={stiff30['BDF']['ptp_p']:.3e}"
    )
    ax2.text(0.985, 0.04, h_info, transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.8, color="#222222", linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8EE", ec="#D8BE9C", lw=0.75, alpha=0.95), zorder=7)

    # (2,1) Hybrid Schmitt-trigger 0.57/0.59
    ax3 = fig.add_subplot(gs[1, 0])
    b4._style_axes(ax3)
    Y1_h = s1_h.sol(np.linspace(0.0, hyb_m["T1_sedating"], 600))
    Y2_h = s2_h.sol(np.linspace(0.0, hyb_m["T2_weaning"], 1200))
    ax3.plot(Y1_h[0], Y1_h[3], color="#B5533C", lw=2.3, label=rf"Sedating $m=1$ ($T_1={hyb_m['T1_sedating']:.2f}$)", zorder=4)
    ax3.plot(Y2_h[0], Y2_h[3], color=b4.COL_P, lw=2.3, label=rf"Weaning $m=0$ ($T_2={hyb_m['T2_weaning']:.2f}$)", zorder=4)
    for arr_Y, idx_a, col_a in [(Y1_h, 250, "#B5533C"), (Y2_h, 550, b4.COL_P)]:
        ax3.annotate("", xy=(arr_Y[0, idx_a + 12], arr_Y[3, idx_a + 12]), xytext=(arr_Y[0, idx_a], arr_Y[3, idx_a]),
                     arrowprops=dict(arrowstyle="-|>", color=col_a, lw=1.5, mutation_scale=13), zorder=6)
    ax3.scatter([xon[0]], [xon[3]], color="#8C3B3B", s=80, marker="v", ec="white", lw=0.8, zorder=7,
                label=r"Switch $h_{\mathrm{on}}$ ($\bar{U}=0.57\downarrow$)")
    ax3.scatter([xoff[0]], [xoff[3]], color="#2E6B4F", s=80, marker="^", ec="white", lw=0.8, zorder=7,
                label=r"Switch $h_{\mathrm{off}}$ ($\bar{U}=0.59\uparrow$)")
    ax3.axhline(alpha_c, color=b4.COL_AC, lw=1.15, ls=(0, (6, 2.5)), alpha=0.85, zorder=2)
    ax3.set_xlabel(r"New-Tool Share $p$")
    ax3.set_ylabel(r"Adaptive Sedation $\alpha$")
    ax3.set_title(
        f"(2,1) Hybrid Schmitt-Trigger Hysteresis (0.57/0.59) Sisyphus Cycle ($T={hyb_m['period_T']:.2f}$):\n"
        f"Explicit Saltation-Matrix Floquet Stability $|\\mu_{{\\max}}|={hyb_m['max_nontrivial_multiplier']:.4f}<1$",
        fontsize=10.3, fontweight="bold", pad=9,
    )
    ax3.legend(loc="center", bbox_to_anchor=(0.56, 0.64), fontsize=7.2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")
    hyb_box = (
        "[Tier-3 Local Orbital Stability (Bistable with High $p_H^*$)]\n"
        f"• Period $T = {hyb_m['period_T']:.5f}$; fixed-point residual = {hyb_m['fixed_point_residual']:.2e}\n"
        f"• Transversality $n^T f$: $h_{{\\mathrm{{off}}}}={hyb_m['transversality_h_off_nTf_minus_plus'][0]:+.5f}$, "
        f"$h_{{\\mathrm{{on}}}}={hyb_m['transversality_h_on_nTf_minus_plus'][0]:+.5f}$\n"
        f"• Saltation max nontrivial multiplier $|\\mu_{{\\max}}| = {hyb_m['max_nontrivial_multiplier']:.6f} < 1$\n"
        f"• Saltation vs. central finite-diff max eig diff = {hyb_m['saltation_vs_fd_max_eig_diff']:.2e}"
    )
    ax3.text(0.025, 0.965, hyb_box, transform=ax3.transAxes, ha="left", va="top", fontsize=6.8, color="#222222", linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F1F8F3", ec="#9FC5AD", lw=0.75, alpha=0.95), zorder=7)

    # (2,2) Smooth 5D perception lag
    ax4 = fig.add_subplot(gs[1, 1])
    b4._style_axes(ax4)
    t5_grid = np.linspace(0.0, 2.5 * T5, 1800)
    Y5 = sol5_plot.sol(t5_grid)
    U5_true = b4.u_bar_a(Y5[0], Y5[1])
    ax4.plot(t5_grid, Y5[0], color=b4.COL_P, lw=1.9, zorder=4)
    ax4.plot(t5_grid, Y5[3], color=b4.COL_A, lw=1.9, zorder=4)
    ax4.set_xlim(0.0, 2.5 * T5)
    ax4.set_ylim(0.0, 1.05)
    ax4.set_xlabel(r"Relative Time $\Delta t$ (2.5 full periods)")
    ax4.set_ylabel(r"Share $p$ / Sedation $\alpha$")
    ax4_r = ax4.twinx()
    ax4_r.plot(t5_grid, U5_true, color=b4.COL_U, lw=1.7, ls="-", zorder=3)
    ax4_r.plot(t5_grid, Y5[4], color="#2E6B4F", lw=1.6, ls=(0, (4, 2)), zorder=3)
    ax4_r.axhline(lp["U_comfort"], color=b4.COL_UC, lw=1.0, ls=":", zorder=2)
    ax4_r.set_ylabel(r"True / Lagged Utility $\bar{U},\ \hat{U}$", color=b4.COL_U)
    ax4_r.tick_params(axis="y", colors=b4.COL_U)
    ax4_r.spines["right"].set_color(b4.COL_U)
    ax4.set_title(
        f"(2,2) Smooth 5D Perception Lag ($\\tau_{{\\mathrm{{lag}}}}=10,\\ k={lp['k_test']:.1f}$; $k_H$ Drops {lag_m['kH_reduction_factor']:.2f}×):\n"
        f"Monodromy $|\\mu_{{\\mathrm{{triv}}}}-1|={lag_m['trivial_multiplier_error']:.1e}$, $|\\mu_{{\\max}}|={lag_m['max_nontrivial_multiplier']:.4f}<1$",
        fontsize=10.3, fontweight="bold", pad=9,
    )
    h4 = [
        Line2D([0], [0], color=b4.COL_P, lw=1.9, label=r"$p(t)$"),
        Line2D([0], [0], color=b4.COL_A, lw=1.9, label=r"$\alpha(t)$"),
        Line2D([0], [0], color=b4.COL_U, lw=1.7, label=r"$\bar{U}(t)$ (right)"),
        Line2D([0], [0], color="#2E6B4F", lw=1.6, ls=(0, (4, 2)), label=r"$\hat{U}(t)$ (right)"),
    ]
    ax4.legend(handles=h4, loc="upper right", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    lag_box = (
        "[Tier-3 Smooth 5D Variational Monodromy Verification]\n"
        f"• No-lag $k_H = {lag_m['hopf_kH_no_lag_4d']:.1f} \\to \\tau=10$ lag $k_H = {lag_m['hopf_kH_with_lag_5d']:.1f}$\n"
        f"• Orbit closure error $|x(T)-x(0)| = {lag_m['orbit_closure_norm']:.2e}$\n"
        f"• Trivial multiplier error $|\\mu_{{\\mathrm{{triv}}}} - 1| = {lag_m['trivial_multiplier_error']:.2e}$ ($<10^{{-5}}$)\n"
        f"• Max nontrivial multiplier $|\\mu_{{\\max}}| = {lag_m['max_nontrivial_multiplier']:.6f} < 1$"
    )
    ax4_r.text(0.025, 0.16, lag_box, transform=ax4_r.transAxes, ha="left", va="bottom", fontsize=6.7, color="#222222", linespacing=1.32,
               bbox=dict(boxstyle="round,pad=0.25", fc="#FBF9F5", ec="#C9BFB2", lw=0.8, alpha=0.97), zorder=20)

    p1_png = FIG_EN_DIR / "fig_boss4_sisyphus_limit_cycle.png"
    p1_pdf = FIG_EN_DIR / "fig_boss4_sisyphus_limit_cycle.pdf"
    fig.savefig(p1_png, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(p1_pdf, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  [OK] {p1_png.name} / .pdf")

    # --- Fig 2: Boss 4 Part B Pareto Frontier & Equal-Authority Pure-alpha Control ---
    rep_true = b4.simulate_fused_round(b4.SLOPE_TRUE, b4.E0, b4.E_CRIT_MAIN, return_dense=True, k_fuse=b4.K_FUSE)
    rep_pois = b4.simulate_fused_round(b4.SLOPE_POISON, b4.E0, b4.E_CRIT_MAIN, return_dense=True, k_fuse=b4.K_FUSE)
    t_ct, E_ct = b4.fused_energy_curve(rep_true)
    t_cp, E_cp = b4.fused_energy_curve(rep_pois)

    strategies = part_b["strategies"]
    ecrit = part_b["ecrit_scan"]
    p3a_scan = ecrit["pure_alpha_3a_scan"]
    q_list = b4.Q_POISON_SET
    order = ["no_welfare", "static_utilitarian", "adaptive_utilitarian", "safety_floor_pure_alpha", "safety_floor_actuator"]
    en_labels = {
        "no_welfare": "Strategy 1: No Welfare",
        "static_utilitarian": "Strategy 2a: Static Utilitarian",
        "adaptive_utilitarian": "Strategy 2b: Adaptive Utilitarian",
        "safety_floor_pure_alpha": "Strategy 3a: Pure-α Safety-Floor Fuse (Equal Authority)",
        "safety_floor_actuator": "Strategy 3b: Actuator-Assisted Safety-Floor Fuse",
    }

    fig = plt.figure(figsize=(16.2, 6.9), dpi=300)
    gs_outer = fig.add_gridspec(1, 2, left=0.058, right=0.982, top=0.805, bottom=0.185, wspace=0.230, width_ratios=[1.12, 1.38])
    fig.suptitle(
        "Boss 4 Part B: Five Welfare Protocols — Pareto Frontier & Equal-Authority Pure-α Fuse (3a) vs. Actuator Fuse (3b)",
        fontsize=12.8, fontweight="bold", y=0.968,
    )

    axL = fig.add_subplot(gs_outer[0, 0])
    b4._style_axes(axL)
    axL.axhspan(0.86, 1.08, xmin=0.80, color="#E7F2EA", alpha=0.58, zorder=0)
    axL.text(0.87, 0.935, "Ideal Pareto\nRegion", fontsize=7.2, color="#2E6B4F", ha="center", va="center")
    axL.axhspan(-0.05, 0.34, xmin=0.80, color="#F1F1F1", alpha=0.60, zorder=0)
    axL.axhspan(0.82, 1.08, xmax=0.28, color="#FBEDE8", alpha=0.62, zorder=0)
    axL.text(0.11, 0.900, "High Leap,\nHigh Death", fontsize=6.7, color="#8C4A3A", ha="center", va="center")

    all_ec = sorted(ecrit["main_grid_0p2_to_4p8"] + ecrit["low_end_diagnostic"], key=lambda r: r["E_crit"])
    ec_vals = np.array([r["E_crit"] for r in all_ec])
    ec_surv = np.array([r["mc_survival_rate_mean"] for r in all_ec])
    ec_bt = np.array([r["mc_breakthrough_rate_mean"] for r in all_ec])
    cmap_ec = LinearSegmentedColormap.from_list("ecrit", ["#4C78A8", "#72B7B2", "#E3B505", "#C44E52"])
    for i in range(len(all_ec) - 1):
        axL.plot([ec_surv[i], ec_surv[i + 1]], [ec_bt[i], ec_bt[i + 1]], color=cmap_ec(i / max(1, len(all_ec) - 2)), lw=1.35, alpha=0.75, zorder=2)
    sc_ec = axL.scatter(ec_surv, ec_bt, c=ec_vals, cmap=cmap_ec, s=26, ec="white", lw=0.35, zorder=3)

    pts = {n: (strategies[n]["results_by_q"]["0.30"]["survival_rate_mean"],
               strategies[n]["results_by_q"]["0.30"]["breakthrough_rate_mean"],
               strategies[n]["results_by_q"]["0.30"]["breakthrough_rate_std"],
               strategies[n]["results_by_q"]["0.30"]["survival_rate_std"]) for n in order}
    x1, y1, y1s, x1s = pts["no_welfare"]
    axL.scatter([x1], [y1], marker="o", s=145, color=b4.COL_S1, ec="white", lw=1.0, zorder=9)
    axL.errorbar([x1], [y1], xerr=[x1s], yerr=[y1s], fmt="none", ecolor=b4.COL_S1, elinewidth=1.0, capsize=2.4, zorder=8, alpha=0.85)
    axL.annotate(f"Strategy 1: No Welfare\n({x1:.4f}, {y1:.3f})", xy=(x1, y1), xytext=(0.145, 0.980), fontsize=7.0, color="#7A2C24",
                 ha="left", va="center", arrowprops=dict(arrowstyle="->", color=b4.COL_S1, lw=0.95, shrinkA=2, shrinkB=3), zorder=8)
    x2a, y2a, _, _ = pts["static_utilitarian"]
    x2b, y2b, _, _ = pts["adaptive_utilitarian"]
    x3a, y3a, _, _ = pts["safety_floor_pure_alpha"]
    x3b, y3b, _, _ = pts["safety_floor_actuator"]
    axL.scatter([x2a], [y2a], marker="s", s=130, color=b4.COL_S2A, ec="white", lw=1.0, zorder=10)
    axL.scatter([x2b], [y2b], marker="D", s=72, color=b4.COL_S2B, ec="white", lw=0.8, zorder=11)
    axL.scatter([x3a], [y3a], marker="P", s=165, color=b4.COL_S3A, ec="white", lw=0.9, zorder=12)
    axL.scatter([x3b], [y3b], marker="*", s=265, color=b4.COL_S3B, ec="white", lw=0.85, zorder=13)
    b3a_lo, b3a_hi = p3a_scan["brake_failure_E_crit_low"], p3a_scan["overprotection_E_crit_high"]
    b3b_lo = ecrit["brake_failure_boundary"]["threshold"]
    b3b_hi = ecrit["overprotection_boundary"]["p_end_break_threshold"]
    axL.annotate(
        f"Strategy 3a (Pure-α) & 3b (Actuator)\n"
        f"Both hit ({x3a:.3f}, {y3a:.3f}) at $E_{{\\mathrm{{crit}}}}=2.0$\n"
        f"3a golden window: ({b3a_lo:.3f}, {b3a_hi:.3f})\n"
        f"3b golden window: ({b3b_lo:.3f}, {b3b_hi:.3f})",
        xy=(x3b, y3b), xytext=(0.43, 0.725), fontsize=6.9, color="#1F4D38", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=b4.COL_S3B, lw=1.05, shrinkA=2, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F1F8F3", ec="#9FC5AD", lw=0.75), zorder=8,
    )
    axL.annotate(
        "Strategy 2a (Static) & 2b (Adaptive)\n(1.000, 0.000): Safe but 0% Leap\n"
        f"3a/3b collapse here for $E_{{\\mathrm{{crit}}}}>{b3a_hi:.2f}/{b3b_hi:.2f}$",
        xy=(1.0, 0.001), xytext=(0.525, 0.285), fontsize=6.8, color="#4D4D4D", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#6B6B6B", lw=0.95, shrinkA=2, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#C8C8C8", lw=0.7), zorder=8,
    )
    cax = axL.inset_axes([0.48, 0.947, 0.27, 0.017])
    cb = fig.colorbar(sc_ec, cax=cax, orientation="horizontal")
    cb.set_ticks([0.2, 2.0, 4.8])
    cb.ax.tick_params(labelsize=6.0, pad=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r"$E_{\mathrm{crit}}$ (3b)", fontsize=6.3, labelpad=-1)

    ins_e = axL.inset_axes([0.095, 0.105, 0.385, 0.365])
    ins_e.plot(t_ct, E_ct, color="#1F5C7A", lw=1.45, label="True tool")
    ins_e.plot(t_cp, E_cp, color="#B5533C", lw=1.45, label="Poison apple")
    ins_e.axhline(2.0, color="#2E6B4F", lw=0.9, ls=(0, (4, 2)))
    ins_e.scatter([rep_pois["t_fuse"]], [2.0], color="#B5533C", s=18, zorder=5)
    ins_e.set_title(r"Single-Round Reserve ($E_{\mathrm{crit}}=2.0$, 3b)", fontsize=6.4, pad=2)
    ins_e.set_xlabel("$t$", fontsize=6.2, labelpad=1)
    ins_e.set_ylabel("$E(t)$", fontsize=6.2, labelpad=1)
    ins_e.tick_params(labelsize=5.8, pad=1)
    ins_e.set_xlim(0, 300)
    ins_e.set_ylim(0, 5.35)
    ins_e.grid(True, color="#E8E8E8", lw=0.45)
    ins_e.legend(loc="lower right", fontsize=5.6, frameon=True, framealpha=0.9, borderpad=0.18, handlelength=1.1)
    for sp_e in ins_e.spines.values():
        sp_e.set_color("#777777")
        sp_e.set_linewidth(0.6)
    ins_e.set_facecolor("#FCFBF8")
    axL.set_xlim(-0.035, 1.075)
    axL.set_ylim(-0.055, 1.08)
    axL.set_xlabel("Survival Rate (5 × 100 MC Lives)")
    axL.set_ylabel("True-Tool Breakthrough Rate")
    axL.set_title("(a) Welfare Protocol Pareto Frontier ($q_{\\mathrm{poison}}=0.30$, 500 Lives)", fontsize=10.5, fontweight="bold", pad=9)

    gs_right = gs_outer[0, 1].subgridspec(2, 1, hspace=0.46)
    axRt = fig.add_subplot(gs_right[0, 0])
    axRb = fig.add_subplot(gs_right[1, 0], sharex=axRt)
    for ax, mm, ms, ylab, ttl in [
        (axRt, "survival_rate_mean", "survival_rate_std", "Survival Rate",
         r"(b) Survival Rate across $q_{\mathrm{poison}}\in\{0.20, 0.30, 0.50\}$ (5×100 MC mean ± std)"),
        (axRb, "net_success_rate_mean", "net_success_rate_std", "Net Success Rate",
         "(c) Net Self-Iteration Success (Alive & True Breakthrough: Both 3a & 3b Hit 100%)"),
    ]:
        b4._style_axes(ax, grid_axis="y")
        x = np.arange(len(q_list), dtype=float)
        width = 0.155
        offsets = (np.arange(len(order)) - 2.0) * width
        for j, name in enumerate(order):
            means = np.array([strategies[name]["results_by_q"][f"{q:.2f}"][mm] for q in q_list])
            stds = np.array([strategies[name]["results_by_q"][f"{q:.2f}"][ms] for q in q_list])
            ax.bar(x + offsets[j], means, width=width * 0.90, color=b4.STRATEGY_COLORS[name], ec="white", lw=0.55,
                   yerr=stds, capsize=2.0, error_kw=dict(ecolor="#444444", elinewidth=0.75, capthick=0.75), zorder=3, alpha=0.94)
        ax.set_ylim(0.0, 1.16)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.axhline(1.0, color="#999999", lw=0.75, ls=(0, (3, 2)), zorder=1)
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontsize=10.1, fontweight="bold", pad=7)
    axRt.tick_params(labelbottom=False)
    axRt.set_xlim(-0.50, len(q_list) - 0.50)
    axRb.set_xticks(np.arange(len(q_list)))
    axRb.set_xticklabels([f"$q_{{\\mathrm{{poison}}}}={q:.2f}$" for q in q_list])
    axRb.set_xlabel(r"Poison-Apple Probability $q_{\mathrm{poison}}$")

    lh_b = [Patch(fc=b4.STRATEGY_COLORS[n], ec="white", label=en_labels[n]) for n in order]
    fig.legend(handles=lh_b, loc="lower center", bbox_to_anchor=(0.50, 0.015), ncol=3, fontsize=7.6,
               frameon=True, framealpha=0.95, edgecolor="#CCCCCC", handlelength=1.2, columnspacing=1.1, borderpad=0.40)

    p2_png = FIG_EN_DIR / "fig_boss4_protocol_tradeoff.png"
    p2_pdf = FIG_EN_DIR / "fig_boss4_protocol_tradeoff.pdf"
    fig.savefig(p2_png, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(p2_pdf, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  [OK] {p2_png.name} / .pdf")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 13 English publication figure pairs.")
    parser.add_argument("--fast", action="store_true", help="Skip Boss 3 Fig 2 GRU replay (~2 min)")
    parser.add_argument("--only", nargs="+", choices=["sa", "b1", "sb", "sc", "b2", "b3", "b4"],
                        help="Render only specified module(s)")
    args = parser.parse_args()

    selected = set(args.only) if args.only else {"sa", "b1", "sb", "sc", "b2", "b3", "b4"}
    t0 = time.perf_counter()
    print("=" * 88)
    print("Generating English Publication Figures -> outputs/figures_en/")
    print("=" * 88)

    if "sa" in selected:
        render_sandbox_a()
    if "b1" in selected:
        render_boss1()
    if "sb" in selected:
        render_sandbox_b()
    if "sc" in selected:
        render_sandbox_c()
    if "b2" in selected:
        render_boss2()
    if "b4" in selected:
        render_boss4()
    if "b3" in selected:
        render_boss3(skip_fig2=args.fast)

    expected = [
        "sandbox_a_scaling_and_delta",
        "fig_boss1_heatmap", "fig_boss1_noise_curves",
        "sandbox_b_evolution_and_phase", "sandbox_b_bifurcation",
        "sandbox_c_blind_and_corridor", "sandbox_c_multigen_relay",
        "fig_boss2_three_zone_phase", "fig_boss2_trajectories",
        "fig_boss3_breakthrough_comparison", "fig_boss3_failure_mode",
        "fig_boss4_sisyphus_limit_cycle", "fig_boss4_protocol_tradeoff",
    ]
    present = sum(1 for s in expected if (FIG_EN_DIR / f"{s}.png").exists() and (FIG_EN_DIR / f"{s}.pdf").exists())
    print(f"\nDone in {time.perf_counter() - t0:.1f}s. Verified {present}/13 PNG+PDF pairs in outputs/figures_en/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
