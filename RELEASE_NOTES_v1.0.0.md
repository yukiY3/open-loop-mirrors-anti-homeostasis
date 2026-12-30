# Release v1.0.0 — Final Audited Bilingual Edition & Reproducibility Package

**Title**: *Open-Loop Mirrors, Anti-Homeostatic Tension, and Survival Fuses: A Computational-Philosophical Study of Valence Absence in Autoregressive Pretraining and the Welfare Paradox of Self-Iterative Agents*  
**Author**: Ye Zhangche (`yukiY3`) · **Date**: `2026-12-30` · **License**: MIT (code) / CC BY 4.0 (manuscript & figures)

---

## Three Core Contributions

1. **Open-Loop Autoregressive Pretraining as a Reversible Statistical Mirror (Sandbox A 1.1 & Boss 1)**
   - In non-singular, emotion-free dual-geometric survivor-biased token streams, we establish a **Tier 1 (Analytical Proof / Proposition)** logarithmic prefix-reversal scaling law $k^*(L)=\Theta(\log L)$ and numerically observe 12/12 exact integer threshold hits across both GRU and causal Transformer architectures (**Tier 3**).
   - Introducing an exact finite-memory Bayesian baseline $\Delta_{\mathrm{Bayes},W}(k)$ decomposes total neural deviation into **information-theoretic truncation error** plus **true model inductive bias / out-of-window drift**, showing that over 100% of the apparent conservative shift at $W=4, \eta=0.25$ stems from information truncation rather than intrinsic survival inertia.

2. **Coarse-Grained Dual-Module Anti-Homeostatic Dynamics, Exact Drawdown Bounds & Distillation Audit (Sandbox B, C, Boss 2 & Boss 3)**
   - Without abandoning the legacy fallback tool, dual-module weighted voting yields a **Tier 1** 3D codimension-1 saddle-node bifurcation at $\alpha_c\approx 0.735390$ (with **Tier 2** 30-dps `mpmath.iv` stability certification along continuous branches) and transitions dominance while retaining `2.03%` legacy fallback share.
   - Under restored representational blindness with poison-apple traps (Boss 2), we derive **Tier 1** necessary and sufficient conditions ($U_{\mathrm{met}}\in(0.20, 0.582843]$) for the closed-form drawdown upper bound $6.4(1-\ln 2)\approx 1.963858$ ($U_{\mathrm{met}}=0.52$), while exposing slow-manifold divergence to $+\infty$ on $(0.582843, 0.60]$ and $O(1/M)$ thrust dilution in $M$-generation simplex extensions (Sandbox C).
   - **Adversarial self-correction in Boss 3**: A 14-parameter Poly2 Ridge baseline (`100%` OOD) and a 4D hide-$s_t$ GRU (`5/5`, $R^2=0.9984$, inputs $[p_t,\bar{U}_t,\Delta\bar{U}_t,a_{t-1}]$) refute an earlier "information-theoretic indistillability" claim, revealing that bounded 5D-GRU stalling (`3/5` original seeds, `9/15` additional seeds) is architectural activation saturation; meanwhile, frozen-$s$ dynamics-shift tests numerically observe severe off-manifold overshoot (`0.94–1.00` vs. native `0.5482/0.6679`).

3. **Three-Pole Hopf Instability of Adaptive Utilitarian Welfare Officers & Equal-Authority Pure-$\alpha$ Safety-Floor Fuses (Boss 4)**
   - **Part A** retracts an earlier no-cycle claim: **Tier 1** establishes guaranteed three-pole negative-feedback Hopf instability as $k\to\infty$ on $U_c\in(0.582843, 0.595070)$ with $a_4(k)=+\Theta(k)>0$ and $H_3(k)=-\Theta(k^2)\to -\infty$; **Tier 2** (`mpmath.iv`, 18 dps) certifies no local classical Hopf bifurcation inside the original low-gain box $k\in[80,300]$ (`1518` leaves, `0` unresolved, with explicit $\mathbb{R}^4$ Poincaré–Bendixson caveat); **Tier 3** verifies supercritical Hopf witnesses ($U_c=0.5850, l_1=-35.47$; finite-steepness $U_c=0.5824, k_H=1970.568 < k_{\max}=4426.48, l_1=-26.29$), hybrid Schmitt-trigger Saltation stability ($\lvert\mu_{\max}\rvert=0.7592$), and smooth 5D perception-lag monodromy ($\lvert\mu_{\mathrm{triv}}-1\rvert=2.34\times 10^{-13}, \lvert\mu_{\max}\rvert=0.7032$).
   - **Part B** removes actuator asymmetry by introducing **Strategy 3a (Equal-Authority Pure-$\alpha$ Safety-Floor Fuse, $k_{\mathrm{fuse}}=0$)**, numerically observing `100%` survival and `100%` true-tool breakthrough across golden window $(0.234451, 4.209563)$ using the exact same $\alpha\in[0,1]$ channel as utilitarian baselines.

---

## Three-Tier Evidence Grading Summary

| Module | Tier 1 (Analytical Proof / Proposition) | Tier 2 (Computer-Assisted Verification via mpmath.iv) | Tier 3 (High-Precision Numerical Observation) |
|---|---|---|---|
| **Sandbox A 1.1** | Logarithmic scaling $k^*(L)=\Theta(\log L)$ | — | GRU & Transformer 12/12 hits; `X` prior-reset control |
| **Boss 1** | Exact finite-memory Bayesian decomposition identity | — | 48-GRU truncation vs. inductive-bias separation |
| **Sandbox B 1.0** | 3D saddle-node sufficient conditions ($a_3\equiv -(\gamma p+\delta)\beta F'_\alpha$) | 30-dps continuous branch 3D Routh–Hurwitz certification | Act 2 trough `0.461459`; 18-step dynamic bisection `0.735379` |
| **Sandbox C 1.0** | $O(1/M)$ simplex thrust-dilution pathology | — | Empirical closure boundary `0.646412`; 3-gen relay |
| **Boss 2** | Drawdown bound `1.963858` iff $U_{\mathrm{met}}\in(0.20,0.582843]$; high-$U_{\mathrm{met}}$ divergence | — | 3-zone phase diagram; empirical ceiling $U_{\mathrm{met,max}}=0.5903$ |
| **Boss 3** | Algebraic identifiability of $U_{\mathrm{new}}(s_t)$ from $(p_t,\bar{U}_t)$ | — | Poly2/Linear Ridge (`100%`), 4D GRU (`5/5`), 5+15 seed Wilson/CP CIs, frozen-$s$ shift |
| **Boss 4** | 3-pole Hopf on $U_c\in(0.582843, 0.595070)$ with $a_4=+\Theta(k)>0$ | 18-dps low-gain box ($k\in[80,300]$, `1518` leaves, `0` unresolved; $\mathbb{R}^4$ caveat) | High-$k$ supercritical Hopf, 48/49 equilibria + 1 ghost escape, Saltation & 5D monodromy, pure-$\alpha$ Strategy 3a Pareto |

---

## One-Command Reproduction

```bash
pip install -r requirements.txt
python reproduce_all.py --verify-only          # Verify JSON, EN/ZH figures & docs (<2s)
python reproduce_all.py --ode-only             # Re-run analytical/ODE modules (~2-3 min)
python reproduce_all.py --full                 # Re-run all 7 modules + integrity audit (~15-20 min)
python experiments/generate_english_figures.py # Re-render all 13 English PNG/PDF figure pairs
```

**Full Reports**: [REPORT_en.md](REPORT_en.md) (English) · [PAPER.md](PAPER.md) (Chinese full manuscript) · [REPORT_zh.md](REPORT_zh.md) (Chinese audit summary)
