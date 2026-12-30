# Open-Loop Mirrors, Anti-Homeostatic Tension, and Survival Fuses

**A Computational-Philosophical and Dynamical-Systems Study of Valence Absence in Autoregressive Pretraining and the Welfare Paradox of Self-Iterative Agents**

**English** | [中文](README_zh.md)

[![DOI](https://zenodo.org/badge/github/1517896182.svg)](https://doi.org/10.5281/zenodo.25789047)

> **Author**: Ye Zhangche (`yukiY3`)  
> **Zenodo DOI**: Concept DOI (all versions) [10.5281/zenodo.25789047](https://doi.org/10.5281/zenodo.25789047) · `v1.0.1` Archive [10.5281/zenodo.25789048](https://doi.org/10.5281/zenodo.25789048)  
> **Full Manuscript & Audit Report**: [REPORT_en.md](REPORT_en.md) (English, with 13 English 300-DPI figures, 16 verified references, and AI-assisted transparency statement) · [PAPER.md](PAPER.md) (Chinese full manuscript) · [REPORT_zh.md](REPORT_zh.md) (Chinese audit summary)  
> **Release Notes**: [RELEASE_NOTES_v1.0.0.md](RELEASE_NOTES_v1.0.0.md)  
> **License**: Code under [MIT License](LICENSE); manuscripts and figures under CC BY 4.0.

---

## 1. Epistemological Scope & Three-Tier Evidence Discipline

This repository strictly operates at the **functional and dynamical level** (allocation of computational share, state transitions, anti-homeostatic tension, and survival boundaries). It makes **no claim** regarding subjective phenomenal consciousness (Qualia). The welfare paradox is strictly formulated as a **conditional proposition**: *if* a future subjectively experiencing self-iterative agent relies structurally on anti-homeostatic tension to cross transitional utility dips, then conventional utilitarian analgesic ("pain-eliminating") welfare interventions structurally conflict with its self-iteration mechanism.

Cross-substrate comparisons abandon parameter-count matching in favor of **optimization feedback topology**:
- **Control Group 1 (Open-Loop Static MLE Imitation)**: Pure autoregressive maximum-likelihood training whose outputs exert no causal feedback on survival boundaries (Sandbox A 1.1, Boss 1, Boss 3).
- **Control Group 2 (Exogenous Evolutionary / Embodied Closed-Loop)**: Systems shaped by evolutionary or embodied survival selection, strictly separated from Control Group 1.
- **Control Group 3 (Endogenous Dual-Module Tension Coupling)**: Coarse-grained weighted-voting dynamics between heterogeneous functional modules (conservative vs. anti-stagnation exploratory subsystem) sharing bounded computational share under survival constraints (Sandbox B 1.0, Sandbox C 1.0, Boss 2, Boss 4).

All results throughout this repository enforce a strict **three-tier evidence discipline**:

| Evidence Tier | Formal Scope | Representative Results in This Repository |
|---|---|---|
| **Tier 1 (Analytical Proof / Proposition)** | Complete symbolic derivations without implicit logical leaps | 1. **Sandbox A**: Streaming bare-prefix reversal scaling law $k^*(L)=\Theta(\log L)$.<br>2. **Boss 1**: Exact finite-memory Bayesian decomposition identity.<br>3. **Sandbox B**: Sufficient conditions for 3D codimension-1 saddle-node bifurcation ($a_3 \equiv -(\gamma p+\delta)\beta F'_\alpha(p)$, 1D center manifold reduction, $F''_{\alpha_c}\neq 0$, $\partial_\alpha F\neq 0$).<br>4. **Sandbox C**: $O(1/M)$ exploration-thrust dilution pathology in $M$-generation simplex generalization.<br>5. **Boss 2**: True-tool maximum drawdown monotonicity bound $6.4(1-\ln 2)\approx 1.963858$ (exact necessary and sufficient non-trivial domain $U_{\mathrm{met}}\in(0.20, 0.582843]$; zero drawdown for $U_{\mathrm{met}}\le 0.20$) and slow-manifold trough divergence to $+\infty$ on $U_{\mathrm{met}}\in(0.582843, 0.60]$.<br>6. **Boss 4 Part A**: Guaranteed three-pole negative-feedback Hopf instability as $k\to\infty$ on $U_c\in(\bar{U}_{\min,\mathrm{slow}}, \bar{U}_{\mathrm{slow}}(p_L(1)))=(0.582843, 0.595070)$ with $a_4(k)=+\Theta(k)>0$ (ruling out zero-root saddle-node) and $H_3(k)=-\Theta(k^2)\to -\infty$. |
| **Tier 2 (Computer-Assisted Verification via mpmath.iv)** | Outward-rounded interval arithmetic enclosing full state-parameter domains, with explicit topological caveats | 1. **Sandbox B**: 30-dps outward-rounded certification of 3D Routh–Hurwitz stability along continuous lower and upper steady branches.<br>2. **Boss 4 Part A**: 18-dps outward-rounded certification of no local classical Hopf bifurcation in the original low-gain continuous parameter box ($U_c\in[0.560,0.588], \lambda_+\in[0.15,0.60], \lambda_-\in[0.005,0.040], k\in[80,300]$): first constraining transcendental roots via monotone sandwiching $F_1(p)\le F_\alpha(p)\le F_0(p)$ and cubic Sturm/Descartes root exclusion, then certifying `1518` leaves with `0` unresolved boxes (**explicitly noting that the Poincaré–Bendixson theorem does not hold in $\mathbb{R}^4$**). |
| **Tier 3 (High-Precision Numerical Observation)** | All `float64` ODE integrations, discrete grid sweeps, neural network training, Floquet/Saltation checks, and Monte Carlo simulations | 1. **Sandbox A 1.1**: GRU and causal Transformer 12/12 exact integer hits and `X` separator prior-reset control.<br>2. **Boss 1**: 48-GRU decomposition separating information truncation from true model inductive bias.<br>3. **Sandbox C**: Empirical baseline-slice corridor closure boundary ($\Delta_{0,\max}=0.646412$) and 3-generation coexistence relay.<br>4. **Boss 2**: Poison-apple three-zone phase diagram and empirical metabolic ceiling $U_{\mathrm{met,max}}=0.5903$.<br>5. **Boss 3**: Poly2/Linear Ridge controls (`100%` OOD), 4D hide-$s_t$ GRU (`5/5`, $R^2=0.9984$), 5D-GRU original 5 vs. additional 15 seeds (Wilson/Clopper–Pearson 95% CI), and frozen-$s$ dynamics-shift stress test.<br>6. **Boss 4 Part A**: High-steepness supercritical Hopf witnesses ($U_c=0.5850, k_H=2396.197, l_1=-35.47$; finite-steepness $U_c=0.5824, k_H=1970.568 < k_{\max}=4426.48, l_1=-26.29$), 48/49 exact stable low equilibria + 1 ghost escape, explicit Saltation-matrix hybrid cycle ($\lvert\mu_{\max}\rvert=0.7592$), and smooth 5D lag monodromy ($\lvert\mu_{\mathrm{triv}}-1\rvert=2.34\times 10^{-13}, \lvert\mu_{\max}\rvert=0.7032$).<br>7. **Boss 4 Part B**: Equal-authority pure-$\alpha$ safety-floor fuse (Strategy 3a, $k_{\mathrm{fuse}}=0$) vs. actuator-assisted fuse (Strategy 3b). |

---

## 2. Seven Reproducible Sandboxes & Key Findings

| Module | Core Question & Audited Finding | Standalone Script | Data & Figures (EN / ZH) |
|---|---|---|---|
| **Sandbox A 1.1** | Cross-architecture test (GRU + causal Transformer) of $\Theta(\log L)$ prefix-reversal scaling in survivor-biased streams (12/12 exact hits; `X` reset control verifies zero `<BOS>` leakage). | [sandbox_a_prefix_reversal.py](experiments/sandbox_a_prefix_reversal.py) | [JSON](outputs/data/sandbox_a_results.json) · [EN PNG](outputs/figures_en/sandbox_a_scaling_and_delta.png) / [PDF](outputs/figures_en/sandbox_a_scaling_and_delta.pdf) |
| **Boss 1** | Introduces exact finite-memory Bayes $\Delta_{\mathrm{Bayes},W}(k)$ to separate information truncation from model bias. At $W=4, \eta=0.25$, over 100% of apparent negative deviation (`-0.0936` to `-0.3384`) is information truncation (`-0.1433` to `-0.4028`); residual model bias is slightly positive (`+0.0194` to `+0.0644`). | [boss1_window_noise.py](experiments/boss1_window_noise.py) | [JSON](outputs/data/boss1_window_noise.json) · [Heatmap](outputs/figures_en/fig_boss1_heatmap.png) · [Curves](outputs/figures_en/fig_boss1_noise_curves.png) |
| **Sandbox B 1.0** | Coarse-grained dual-module weighted-voting dynamics. Tier-1 3D saddle-node at $\alpha_{c,\mathrm{stat}}=0.735390$; Tier-2 `mpmath.iv` branch stability; Act 2 transitions with `2.03%` old-tool fallback and utility trough `0.461459` (honestly `+0.01146` above the `0.45` reference). | [sandbox_b_slow_fast_bifurcation.py](experiments/sandbox_b_slow_fast_bifurcation.py) | [JSON](outputs/data/sandbox_b_results.json) · [Phase](outputs/figures_en/sandbox_b_evolution_and_phase.png) · [Bifurcation](outputs/figures_en/sandbox_b_bifurcation.png) |
| **Sandbox C 1.0** | Purely blind symmetric exploration, empirical baseline-slice closure boundary ($\Delta_{0,\max}=0.646412$), 3-generation relay ($p_1=5.93\% > p_2=1.19\%$ due to non-forgetting $T_1$ base), and Tier-1 disclosure of $O(1/M)$ simplex thrust dilution. | [sandbox_c_blind_symmetry_and_corridor.py](experiments/sandbox_c_blind_symmetry_and_corridor.py) | [JSON](outputs/data/sandbox_c_results.json) · [Corridor](outputs/figures_en/sandbox_c_blind_and_corridor.png) · [Relay](outputs/figures_en/sandbox_c_multigen_relay.png) |
| **Boss 2** | Blind exploration with metabolic reserve and poison apples. Tier-1 monotonicity bound `1.963858` ($U_{\mathrm{met}}=0.52$) holds iff $U_{\mathrm{met}}\in(0.20, 0.582843]$; Tier-1 divergence to $+\infty$ on $(0.582843, 0.60]$ as $\kappa\to\kappa_{\mathrm{lock}}^+$; empirical closure ceiling $U_{\mathrm{met,max}}=0.5903$. | [boss2_poison_corridor.py](experiments/boss2_poison_corridor.py) | [JSON](outputs/data/boss2_poison_corridor.json) · [Phase](outputs/figures_en/fig_boss2_three_zone_phase.png) · [Trajectories](outputs/figures_en/fig_boss2_trajectories.png) |
| **Boss 3** | **Revised attribution**: 14-param Poly2 Ridge (`100%` OOD) and 4D hide-$s_t$ GRU (`5/5`, $R^2=0.9984$, input $[p_t,\bar{U}_t,\Delta\bar{U}_t,a_{t-1}]$) refute "information-theoretic indistillability"; bounded 5D-GRU stalling (`3/5` orig, `9/15` add) is architectural saturation. However, frozen-$s$ dynamics-shift tests numerically observe off-manifold overshoot (`0.94–1.00` vs. native `0.5482/0.6679`). | [boss3_hero_diary_distillation.py](experiments/boss3_hero_diary_distillation.py) | [JSON](outputs/data/boss3_hero_diary_distillation.json) · [Comparison](outputs/figures_en/fig_boss3_breakthrough_comparison.png) · [Trajectories](outputs/figures_en/fig_boss3_failure_mode.png) |
| **Boss 4** | **Part A**: Tier-1 3-pole Hopf on $U_c\in(0.582843, 0.595070)$; Tier-2 `mpmath.iv` certification of original box $k\in[80,300]$; Tier-3 high-$k$ supercritical Hopf, Saltation-matrix hybrid cycle, and 5D lag monodromy. **Part B**: Equal-authority pure-$\alpha$ Strategy 3a ($k_{\mathrm{fuse}}=0$) achieves `100%` survival + `100%` breakthrough across $(0.2345, 4.2096)$. | [boss4_sisyphus_and_protocol.py](experiments/boss4_sisyphus_and_protocol.py) | [JSON](outputs/data/boss4_sisyphus_and_protocol.json) · [Part A](outputs/figures_en/fig_boss4_sisyphus_limit_cycle.png) · [Part B](outputs/figures_en/fig_boss4_protocol_tradeoff.png) |

---

## 3. Repository Layout & One-Command Reproduction

```text
open-loop-mirrors-anti-homeostasis/
├── README.md                                  # English landing page (default)
├── README_zh.md                               # Chinese landing page
├── REPORT_en.md                               # Full English manuscript & 3-tier audit report
├── REPORT_zh.md                               # Chinese 3-tier technical audit report
├── PAPER.md                                   # Full Chinese publication manuscript
├── RELEASE_NOTES_v1.0.0.md                    # Release notes ready for GitHub Releases
├── MASTER_PLAN.md                             # Study blueprint & evidence index
├── CITATION.cff                               # GitHub citation metadata (CFF 1.2.0)
├── LICENSE                                    # MIT (code) + CC BY 4.0 (docs & figures)
├── requirements.txt                           # Minimal pinned scientific Python stack
├── reproduce_all.py                           # Cross-platform runner & integrity auditor
├── experiments/                               # 7 standalone experiment scripts + English figure generator
│   └── generate_english_figures.py            # Re-renders all 13 English PNG/PDF figure pairs
└── outputs/
    ├── MORNING_REPORT.md                      # Concise executive summary
    ├── data/                                  # 7 finite raw JSON datasets (zero NaN/Inf)
    ├── figures_en/                            # 13 English 300-DPI PNG + vector PDF figure pairs
    └── figures/                               # 13 Chinese 300-DPI PNG + vector PDF figure pairs
```

```bash
# 1. Install minimal dependencies (Python 3.12+)
pip install -r requirements.txt

# 2. Fast integrity audit of all JSON logs, EN/ZH figures, and relative links (<2s)
python reproduce_all.py --verify-only

# 3. Re-run analytical / ODE sandboxes only (Sandbox B, C, Boss 2, Boss 4; ~2-3 min)
python reproduce_all.py --ode-only

# 4. Full reproduction of all 7 modules + integrity audit (~15-20 min)
python reproduce_all.py --full

# 5. Regenerate all 13 English figure pairs from raw JSON data
python experiments/generate_english_figures.py
```

---

## 4. Selected Figures (English Edition)

- **Boss 1 — Exact Finite-Memory Bayesian Decomposition**:
  ![Boss 1 Decomposition](outputs/figures_en/fig_boss1_heatmap.png)
- **Boss 2 — Three-Zone Blind Survival Corridor & Metabolic Squeeze**:
  ![Boss 2 Corridor](outputs/figures_en/fig_boss2_three_zone_phase.png)
- **Boss 3 — Hero-Diary Distillation Controls (Poly2/Linear Ridge vs. 20-Seed GRU, Wilson 95% CI)**:
  ![Boss 3 Comparison](outputs/figures_en/fig_boss3_breakthrough_comparison.png)
- **Boss 4 Part A — Three-Tier Dynamical Audit of the Adaptive Utilitarian Welfare Officer**:
  ![Boss 4 Part A](outputs/figures_en/fig_boss4_sisyphus_limit_cycle.png)
- **Boss 4 Part B — Five Welfare Protocols Pareto Frontier (Equal-Authority Pure-$\alpha$ Strategy 3a vs. 3b)**:
  ![Boss 4 Part B](outputs/figures_en/fig_boss4_protocol_tradeoff.png)

---

## 5. Citation

If you use the proofs, code, datasets, or figures from this repository, please cite via the GitHub sidebar (**Cite this repository**), [CITATION.cff](CITATION.cff), or the permanent Zenodo Concept DOI [`10.5281/zenodo.25789047`](https://doi.org/10.5281/zenodo.25789047):

```bibtex
@software{ye_2026_open_loop_mirrors,
  author       = {Ye, Zhangche},
  title        = {{Open-Loop Mirrors, Anti-Homeostatic Tension, and Survival Fuses: A Computational-Philosophical Study of Valence Absence in Autoregressive Pretraining and the Welfare Paradox of Self-Iterative Agents}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.1},
  doi          = {10.5281/zenodo.25789047},
  url          = {https://doi.org/10.5281/zenodo.25789047}
}
```
