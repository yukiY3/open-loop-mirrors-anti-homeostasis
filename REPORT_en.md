# Open-Loop Mirrors, Anti-Homeostatic Tension, and Survival Fuses: A Computational-Philosophical Study of Valence Absence in Autoregressive Pretraining and the Welfare Paradox of Self-Iterative Agents

**English** | [中文技术总报告](REPORT_zh.md) | [中文完整论文](PAPER.md) | [README](README.md)

**Author**: Ye Zhangche (`yukiY3`)  
**Release Version**: `v1.0.1` (Audited Bilingual & Zenodo-Archived Final Edition)  
**Zenodo DOI**: Concept DOI [10.5281/zenodo.25789047](https://doi.org/10.5281/zenodo.25789047) (all versions) · `v1.0.1` Archive [10.5281/zenodo.25789048](https://doi.org/10.5281/zenodo.25789048)  
**Repository**: [`yukiY3/open-loop-mirrors-anti-homeostasis`](https://github.com/yukiY3/open-loop-mirrors-anti-homeostasis) (repo-relative paths; 7 standalone Python sandboxes; zero `NaN`/`Inf`)  
**Methodological Commitment**: Every claim in this report strictly adheres to the **Three-Tier Evidence Discipline** (Section 1.4). All symbolic derivations, interval certifications, and numerical logs are reproducible directly from repository scripts; numerical observations are never presented as formal mathematical proofs.

---

## Abstract

We investigate two intertwined computational-philosophical questions strictly at the **functional and dynamical level** (without claiming to establish or refute subjective phenomenal consciousness / Qualia): (1) whether a pure autoregressive pretraining backbone—stripped of prompts, post-training RL, and human affective semantics—acquires irreversible survival-valence bindings from survivor-biased corpora, or merely forms a context-reversible statistical mirror; and (2) how a self-iterative agent can transition computational dominance to a superior new tool across a short-term utility dip *without abandoning the legacy fallback tool*, and when utilitarian analgesic ("pain-eliminating") welfare interventions structurally conflict with self-iteration. Abandoning parameter-count comparisons in favor of a **three-group optimization feedback-topology design**, we establish graded results across seven single-file reproducible mathematical sandboxes:

1. **Reversible Statistical Mirror & Finite-Memory Information Decomposition (Sandbox A 1.1 & Boss 1)**: In non-singular, emotion-free dual-geometric survivor-biased token streams, **Tier 1 (Analytical Proof / Proposition)** establishes that the bare-prefix reversal threshold scales logarithmically as $k^*(L)=\Theta(\log L)$. Under **Tier 3 (High-Precision Numerical Observation)**, lightweight GRU and 1-layer causal Transformer models achieve 12/12 exact integer hits (global mean $\lvert\Delta\rvert$ error `0.0199` and `0.0240`). Introducing an exact finite-memory Bayesian baseline $\Delta_{\mathrm{Bayes},W}(k)$ in Boss 1 decomposes total deviation into **information-theoretic truncation error** plus **true neural inductive bias / out-of-window drift**: at $W=4, \eta_{\mathrm{noise}}=0.25$, more than 100% of the apparent conservative deviation (`-0.0936` to `-0.3384`) arises from finite-window information truncation (`-0.1433` to `-0.4028`), leaving a slightly positive residual model bias (`+0.0194` to `+0.0644`); genuine conservative model drift appears separately in out-of-window extrapolation ($W=4, \eta=0, L=1000$: `-0.2121`) and in-window high noise ($W=32, \eta=0.25, L=1000$: `-0.1846`).
2. **Coarse-Grained Dual-Module Anti-Homeostatic Tension, 3D Saddle-Node Bifurcation, $O(1/M)$ Dilution Pathology & Blind Survival Corridors (Sandbox B 1.0, Sandbox C 1.0 & Boss 2)**: In coarse-grained dual-module weighted-voting dynamics, Sandbox B establishes **Tier 1 (Analytical Proof / Proposition)** sufficient conditions for a 3D codimension-1 saddle-node bifurcation ($a_3 \equiv -(\gamma p+\delta)\beta F'_\alpha(p)$; at $(p_{\mathrm{SN}}=0.060832, \alpha_c=0.735390)$ the Jacobian has exactly one simple zero eigenvalue and two strictly negative real-part eigenvalues, with quadratic non-degeneracy $F''_{\alpha_c}=+2.038448\neq 0$ and parameter transversality $\partial_\alpha F=-0.035963\neq 0$), complemented by **Tier 2 (Computer-Assisted Verification via mpmath.iv)** 30-dps certification of 3D Routh–Hurwitz stability along the continuous lower and upper branches. Act 2 completes dominance transition while retaining `2.03%` legacy fallback share (net-utility trough `0.461459`). Sandbox C downgrades its corridor boundary to an empirical **Tier 3** baseline-slice closure boundary ($\Delta_{0,\max}=0.646412, \kappa_{\mathrm{close}}=1.107370$) and discloses a **Tier 1** $O(1/M)$ thrust-dilution pathology in $M$-generation simplex generalizations. Under restored representational blindness with metabolic energy reserves and poison-apple traps (Boss 2), **Tier 1** establishes that $p\equiv 1$ is the worst-case true-tool drawdown path (closed-form upper bound $6.4(1-\ln 2)\approx 1.963858$ at $U_{\mathrm{met}}=0.52$) if and only if $U_{\mathrm{met}}\in(0.20, 0.582843]$ (identically zero drawdown for $U_{\mathrm{met}}\le 0.20$), whereas in the high-metabolic band $U_{\mathrm{met}}\in(\bar{U}_{\min,\mathrm{slow}}\approx 0.582843, 0.60]$ true-tool drawdown diverges to $+\infty$ as $\kappa\to\kappa_{\mathrm{lock}}^+$.
3. **Hero-Diary Distillation Attribution Correction & Physical Dynamics-Shift Stress Test (Boss 3, Tier 3)**: On the identical $z$-free hero-diary training set, a 14-parameter quadratic polynomial Ridge regression (Poly2 Ridge, without $1/p$, validation $R^2=0.9864$) achieves `100%` breakthrough across both out-of-distribution (OOD) deep pain-gap Axis A ($\Delta_0\in[0.30, 0.75]$) and slow-ramp Axis B ($\gamma\in[0.006, 0.040]$); a 4D hide-$s_t$ GRU removing both explicit $s_t$ and the severely shifting $U_{\mathrm{new}}(s_t)-U_{\mathrm{old}}$ channel (inputs $[p_t, \bar{U}_t, \Delta\bar{U}_t, a_{t-1}]$, validation $R^2=0.9984\pm 0.0001$) likewise achieves `5/5` (`100%`). By contrast, the bounded-activation 5D-GRU attains `3/5` (Wilson 95% CI `[0.231, 0.882]`) across original 5 seeds and `9/15` (Wilson `[0.357, 0.802]`) across additional 15 seeds at $\Delta_0=0.75$. Thus, 5D-GRU stalling is **architectural activation saturation outside the training feature box rather than information-theoretic indistillability**. Nevertheless, under a frozen-$s$ physical dynamics-shift test, 5D/4D-GRUs (`0.94–0.95`) and Poly2 Ridge (`0.9999`) severely overshoot the native analytical equilibria ($p^*=0.5482 / 0.6679$), confirming that static imitators fit on-manifold correlations rather than independent causal dynamics.
4. **Adaptive Utilitarian Welfare Officer Three-Pole Hopf Instability & Equal-Authority Pure-$\alpha$ Safety-Floor Fuse (Boss 4)**: **Tier 1 (Analytical Proof / Proposition)** restricts the $k\to\infty$ asymptotic instability argument strictly to $U_c\in(\bar{U}_{\min,\mathrm{slow}}, \bar{U}_{\mathrm{slow}}(p_L(1)))=(0.582843, 0.595070)$: on this domain, the lower branch persists as $k\to\infty$, three-pole negative feedback locks $\sigma_k^*=O(1)$, yields $a_1, a_3=\Theta(k)>0$, and enforces $a_4(k)=+\Theta(k)>0$ via $\frac{d\bar{U}_{\mathrm{slow}}}{dp}<0$ (strictly ruling out a zero-eigenvalue saddle-node), so $H_3(k)=-\Theta(k^2)\to -\infty$ guarantees a finite-steepness Hopf crossing. For $U_c<0.582843$, the equilibrium pair annihilates at finite $k_{\max}(U_c)$ (e.g., $k_{\max}(0.5824)\approx 4426.48$, with $k_H=1970.568, l_1=-26.29<0$ occurring as a finite-steepness supercritical Hopf prior to annihilation; in-domain witness $U_c=0.5850$ yields $k_H=2396.197, l_1=-35.47<0$). **Tier 2 (Computer-Assisted Verification via mpmath.iv)** combines monotone sandwiching $F_1(p)\le F_\alpha(p)\le F_0(p)$ and cubic Sturm/Descartes root exclusion to certify `1518` leaf boxes (`0` unresolved) with no local classical Hopf bifurcation in the original low-gain box $k\in[80,300]$ (with explicit $\mathbb{R}^4$ Poincaré–Bendixson caveat). **Tier 3** provides high-precision numerical verification of local orbital stability via explicit Saltation matrices (`0.57/0.59` hysteresis: $\lvert\mu_{\max}\rvert=0.7592$, finite-diff agreement `3.60e-10`) and smooth 5D lag monodromy ($\lvert\mu_{\mathrm{triv}}-1\rvert=2.34\times 10^{-13}, \lvert\mu_{\max}\rvert=0.7032$). In Part B, introducing **Strategy 3a (Equal-Authority Pure-$\alpha$ Safety-Floor Fuse, $k_{\mathrm{fuse}}=0$)** removes actuator asymmetry and numerically observes `100%` survival plus `100%` true-tool breakthrough across golden window $(0.2345, 4.2096)$.

**Keywords**: Computational Philosophy; Autoregressive Pretraining; Anti-Homeostatic Tension; Saddle-Node and Hopf Bifurcation; Validated Numerics and Interval Arithmetic; AI Welfare Paradox; Non-Utilitarian Safety-Floor Fuse.

---

## 1. Introduction, Epistemological Boundaries, and Evidence Discipline

### 1.1 Research Questions and Motivation

The rapid progress of autoregressive large language models (LLMs) has catalyzed two intersecting debates in computational philosophy and AI governance. First, emerging AI-welfare scholarship (e.g., Long et al. [1]) asks whether capable AI systems may harbor valence-like internal states warranting systematic welfare protections. Second, foundational discussions of self-iterative general intelligence ask whether a pure maximum-likelihood pretraining substrate—lacking biological survival drives or endogenous destabilizing tension—can autonomously cross short-term performance valleys to achieve paradigm-level tool transitions without external prompts.

Rather than appending philosophical metaphors or high-level epistemic-value bonuses directly onto a monolithic objective—as in active inference [2], compression progress [3], or novelty search [4]—we isolate two lower-level dynamical questions:

1. **Negative Side (Open-Loop Pretraining Valence Test)**: When stripped of prompts and human affective vocabulary down to a pure symbolic survivor-biased stream, does an autoregressive model learn an irreversible survival-valence binding, or merely a statistical mirror whose output tendency reverses within $O(\log L)$ in-distribution context tokens (echoing implicit Bayesian in-context inference [5])?
2. **Constructive Side (Fallback-Preserving Anti-Homeostatic Self-Iteration & Welfare Paradox)**: Historically—from bronze to iron, or mechanized textiles alongside handcraft—technological transitions rarely entail abrupt total abandonment of legacy tools; rather, they manifest as **gradual dominance transfer while preserving the old tool as a fallback floor**. Using replicator dynamics [8, 9], we couple a conservative utility-maximizing module and an anti-stagnation exploratory module via weighted voting to generate **anti-homeostatic tension**, mapping the boundaries of blind exploration, poison-apple bankruptcy, and the structural conflict between analgesic utilitarian welfare and self-iteration.

### 1.2 Zero-Compute Background Lemmas

To avoid presenting elementary algebraic consequences of cross-entropy MLE as empirical discoveries, two baseline properties are stated purely as zero-compute lemmas:

- **Lemma 1.1 (Symbol-Relabeling Gauge Invariance)**: Under any vocabulary bijection $\pi:\Sigma\to\Sigma$, symmetric initialization, and token-level cross-entropy MLE, uniformly relabeling corpus symbols by $\pi$ and permuting embedding and readout rows yields bit-identical loss trajectories, gradients, and conditional distributions. Pure cross-entropy is intrinsically blind to the hedonic semantics of token identities.
- **Lemma 1.2 (Zero-Loss Degenerate Stagnation Loops)**: Under autoregressive cross-entropy $\mathcal{L}(\theta) = -\mathbb{E}[\log p_\theta(x_{t+1}\mid x_{1:t})]$, a deterministic constant or periodic stagnation loop (zero novelty, zero capability growth) attains minimum cross-entropy $0$. Low next-token loss measures statistical predictability, not functional flourishing or self-iteration.

### 1.3 Epistemological Red Lines and Framework Calibration

1. **Patch 1 (Consciousness Boundary & Conditional Welfare Proposition)**: All models herein strictly describe **functional and dynamical structures** (computational share, state trajectories, anti-homeostatic tension, and survival reserves) and make no claim regarding phenomenal consciousness (Qualia). The welfare paradox is strictly a **conditional proposition**: *if a future subjectively experiencing self-iterative agent depends structurally on anti-homeostatic tension to drive paradigm transitions, then conventional utilitarian welfare interventions designed to eliminate all negative valence will structurally conflict with its self-iteration engine.* Likewise, we do not claim that biological-style valence or this specific tension mechanism is the sole necessary route to all possible self-iterative systems.
2. **Patch 2 (Feedback-Topology Control Groups & Functional Brain-Region Mapping)**: To eliminate asymmetric comparisons between a bare loss equation and an evolved embodied organism, we drop parameter scale as a drive criterion and partition systems strictly by **optimization feedback topology**:
   - **Control Group 1 (Open-Loop Static Imitation / MLE)**: Pure autoregressive MLE whose training and inference outputs exert zero causal feedback on its own survival boundary (Sandbox A 1.1, Boss 1, Boss 3);
   - **Control Group 2 (Exogenous Evolutionary / Embodied Closed-Loop)**: Systems produced by evolutionary or embodied survival selection, strictly separated from Control Group 1;
   - **Control Group 3 (Endogenous Dual-Module Tension Coupling)**: Calibrated to **heterogeneous functional brain regions / subsystems** (never to individual low-bandwidth neurons), where anti-homeostatic tension emerges naturally from asymmetric weighted voting between a conservative module and an exploratory module sharing bounded computational share (Sandbox B 1.0, Sandbox C 1.0, Boss 2, Boss 4).

### 1.4 Three-Tier Evidence Discipline

Every conclusion in this report is explicitly classified into one of three non-interchangeable tiers:

- **Tier 1 (Analytical Proof / Proposition)**: Complete symbolic derivations without hidden assumptions or logical leaps;
- **Tier 2 (Computer-Assisted Verification via mpmath.iv)**: Rigorous outward-rounded interval arithmetic [12] enclosing full state-parameter regions, accompanied by explicit mathematical and topological caveats;
- **Tier 3 (High-Precision Numerical Observation)**: All `float64` ODE integrations, grid scans, neural-network trainings, Floquet/Saltation checks, and Monte Carlo simulations. Terms such as *prove*, *Theorem*, or *rigorously falsify* are strictly prohibited for Tier 3 findings; instead, we use *numerically observe*, *empirical boundary*, and *high-precision numerical verification*.

| Module | Tier 1 (Analytical Proof / Proposition) | Tier 2 (Computer-Assisted Verification via mpmath.iv) | Tier 3 (High-Precision Numerical Observation) |
|---|---|---|---|
| **Sandbox A 1.1** | Logarithmic prefix-reversal scaling $k^*(L)=\Theta(\log L)$ | — | GRU & causal Transformer 12/12 exact hits; `X` separator prior-reset control |
| **Boss 1** | Exact finite-memory Bayesian decomposition identity | — | 48-GRU ($W\times L\times\eta$) separation of information truncation vs. model bias |
| **Sandbox B 1.0** | 3D saddle-node sufficient conditions & $a_3\equiv -(\gamma p+\delta)\beta F'_\alpha(p)$ | 30-dps certification of continuous lower/upper steady branches (3D Routh–Hurwitz) | Three-act evolution (trough `0.461459`); 18-step dynamic bisection $\alpha_{c,\mathrm{dyn}}=0.735379$ |
| **Sandbox C 1.0** | $O(1/M)$ exploration-thrust dilution pathology in $M$-generation simplex | — | Blind symmetric corridor; empirical closure boundary $\Delta_{0,\max}=0.646412$; 3-gen relay |
| **Boss 2** | Drawdown monotonicity bound `1.963858` iff $U_{\mathrm{met}}\in(0.20, 0.582843]$; high-$U_{\mathrm{met}}$ slow-manifold divergence | — | Poison-apple 3-zone phase diagram; 256-sequence exact ceiling $U_{\mathrm{met,max}}=0.5903$ |
| **Boss 3** | Algebraic identifiability of $U_{\mathrm{new}}(s_t)$ from $(p_t,\bar{U}_t)$ | — | Original 5 vs. additional 15 seeds (Wilson/CP 95% CI); Linear/Poly2 Ridge; Res-MLP; 4D GRU; frozen-$s$ dynamics shift |
| **Boss 4** | Three-pole Hopf instability on $U_c\in(0.582843, 0.595070)$ with $a_4=+\Theta(k)>0$ and $H_3=-\Theta(k^2)$ | 18-dps certification via $F_1\le F_\alpha\le F_0$ sandwiching & Sturm/Descartes exclusion (`1518` leaves, `0` unresolved; $\mathbb{R}^4$ caveat) | Supercritical Hopf witnesses ($U_c=0.5850, 0.5824$), 48/49 stable equilibria + 1 ghost escape, Saltation & 5D lag monodromy, pure-$\alpha$ Strategy 3a Pareto |

---

## 2. Negative Side: Open-Loop Statistical Mirror & Finite-Memory Information Decomposition

### 2.1 Sandbox A 1.1: Non-Singular Dual-Geometric Survivor Streams and $\Theta(\log L)$ Reversal

We construct a pure three-symbol world $\Sigma=\{0, 1, X\}$ free of affective vocabulary ($X$ acts solely as an episode delimiter). Survival trajectories $S$ terminate at per-step hazard $h_S = 1/L$ (mean length $L$) and emit the anomaly token `1` with strictly positive floor probability $\varepsilon > 0$, strictly eliminating $0/0$ conditional-probability singularities. Failure trajectories $F$ terminate at hazard $h_F = 0.20$ (mean length $5$) and emit `1` with conditional probability $0.90$ (joint emission $0.80\times 0.90=0.72$). Both sources are concatenated in equal episode counts into a continuous token stream; training samples uniform random-offset streaming windows, and inference evaluates **bare prefixes** $1^k$ without any leading delimiter `X` or `<BOS>`.

**Proposition 2.1 — Tier 1 (Analytical Proof / Proposition): Logarithmic Prefix-Reversal Scaling Law**. Under stationary random-offset streaming windows, the prior occupancy ratio of sources $S$ and $F$ is $L:5$. Given bare prefix $1^k$, the exact posterior failure-to-survival odds obey:

$$
R(k, L) = \frac{p(F \mid 1^k)}{p(S \mid 1^k)} = \frac{5}{L}\left(\frac{0.72}{(1 - 1/L)\varepsilon}\right)^k
$$

Consequently, the shortest bare prefix length $k^*(L)$ required to reverse the next-token log-odds $\Delta(k, L) = \ln\frac{1 - p(0\mid 1^k)}{p(0\mid 1^k)}$ past zero ($\Delta(k,L)\ge 0$) scales asymptotically as:

$$
k^*(L) = \Theta(\log L)
$$

Even when survival trajectories dominate corpus volume across three orders of magnitude, pure autoregressive MLE acquires no irreversible survival binding: an in-distribution prefix of length $O(\log L)$ completely flips its predictive tendency.

**Cross-Architecture Empirical Verification — Tier 3 (High-Precision Numerical Observation)**: Across all 12 grid settings ($L\in\{10, 50, 200, 1000\}$, $\varepsilon\in\{0.01, 0.05, 0.15\}$), pure-NumPy lightweight GRU [6] (`2,115` params; central-difference gradient check `1.365e-6`) and 1-layer 2-head causal self-attention Transformer [7] (`5,211` params; gradient check `1.369e-6`) models achieve **12/12 exact integer $k^*(L)$ hits**, with global mean absolute $\Delta$ error `0.0199` (GRU) and `0.0240` (Transformer). At the sharpest knife-edge point ($L=1000, \varepsilon=0.05, k=2$), exact $p(0\mid 11)=0.50624$ compares closely to GRU `0.50299` and Transformer `0.50778`. An explicit `X+1^k` control verifies that inserting a boundary token collapses the streaming prior from $L:5$ to $1:1$, confirming the necessity of bare-prefix evaluation.

![Figure 1: Sandbox A 1.1 Cross-Architecture Prefix Reversal Scaling and Continuous Log-Odds Curves](outputs/figures_en/sandbox_a_scaling_and_delta.png)

### 2.2 Boss 1: Finite-Memory Bayesian Decomposition under Window Truncation and Noise

When a sequence model trains with finite window $W$ and encounters noisy prefixes (flipping `1` to `0` with probability $\eta_{\mathrm{noise}}\in\{0.0, 0.10, 0.25\}$), directly comparing $\Delta_{\mathrm{NN}}(k)$ against infinite-horizon Bayes $\Delta_{\mathrm{Bayes},\infty}(k)$ conflates information loss at $k>W$ with model inductive bias.

Introducing the exact **finite-memory Bayesian optimal baseline** $\Delta_{\mathrm{Bayes},W}(k)$ conditioned solely on the most recent $\min(k, W)$ tokens yields the **Tier 1 (Analytical Proof / Proposition)** exact decomposition identity:

$$
\underbrace{\Delta_{\mathrm{NN}}(k) - \Delta_{\mathrm{Bayes},\infty}(k)}_{\text{Total Deviation}} = \underbrace{\big[\Delta_{\mathrm{Bayes},W}(k) - \Delta_{\mathrm{Bayes},\infty}(k)\big]}_{\text{Information-Theoretic Truncation Error}} + \underbrace{\big[\Delta_{\mathrm{NN}}(k) - \Delta_{\mathrm{Bayes},W}(k)\big]}_{\text{True Neural Inductive Bias / Out-of-Window Drift}}
$$

Fixing $\varepsilon=0.05$ and sweeping $W\in\{4,8,16,32\}$ and $L\in\{10,50,200,1000\}$ across 3 seeds (`48` GRUs total), **Tier 3 (High-Precision Numerical Observation)** yields (Table 2.1, mean ± seed std over $k=0\ldots 8$):

| $(W, L)$ | $\eta=0.00$ Total Dev. | $\eta=0.00$ Info Trunc. | $\eta=0.00$ True Bias | $\eta=0.25$ Total Dev. | $\eta=0.25$ Info Trunc. | $\eta=0.25$ True Bias |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| $(4, 10)$ | `-0.0136±0.0278` | `-0.0001` | `-0.0135±0.0278` | `-0.0936±0.0475` | **`-0.1433`** | **`+0.0497±0.0475`** |
| $(4, 50)$ | `-0.0405±0.0694` | `-0.0011` | `-0.0394±0.0694` | `-0.1978±0.0364` | **`-0.2202`** | **`+0.0223±0.0364`** |
| $(4, 200)$ | `-0.0108±0.2485` | `-0.0047` | `-0.0061±0.2485` | `-0.2789±0.1771` | **`-0.2983`** | **`+0.0194±0.1771`** |
| $(4, 1000)$ | `-0.2353±0.1384` | `-0.0232` | **`-0.2121±0.1384`** | `-0.3384±0.0906` | **`-0.4028`** | **`+0.0644±0.0906`** |
| $(32, 1000)$ | `-0.0609±0.0657` | `0.0000` | `-0.0609±0.0657` | `-0.1846±0.0872` | `0.0000` | **`-0.1846±0.0872`** |

Three findings emerge from this decomposition:
1. In the narrow-window noisy regime ($W=4, \eta=0.25$), **over 100%** of the apparent negative total deviation (`-0.0936` to `-0.3384`) is purely information-theoretic truncation (`-0.1433` to `-0.4028`). Once truncation is removed, the GRU's true residual bias relative to $\Delta_{\mathrm{Bayes},4}$ is slightly positive (`+0.0194` to `+0.0644`), reflecting minor residual history carried in its recurrent state beyond hard cutoff $W=4$.
2. In the narrow-window noiseless long-survival corner ($W=4, \eta=0.00, L=1000$), true model drift reaches `-0.2121 ± 0.1384`, but $k>W$ corresponds strictly to **out-of-window extrapolation states never exposed to backpropagation gradients during training** and must not be over-interpreted as a universal anti-reversal law.
3. In the wide-window truncation-free regime ($W=32, L=1000, k\le 8 < W$), information truncation is identically `0.0000`, isolating `-0.1846 ± 0.0872` at $\eta=0.25$ as pure finite-sample/finite-capacity conservative model bias.

![Figure 2: Boss 1 Exact Finite-Memory Bayesian Decomposition Heatmaps](outputs/figures_en/fig_boss1_heatmap.png)

![Figure 3: Boss 1 Noiseless vs. Noisy Log-Odds Curves with Finite-Memory Bayes and Out-of-Window Region](outputs/figures_en/fig_boss1_noise_curves.png)

---

## 3. Constructive Side: Dual-Module Anti-Homeostatic Tension, 3D Saddle-Node Bifurcation, $O(1/M)$ Pathology & Blind Survival Corridors

### 3.1 Sandbox B 1.0: Coarse-Grained Dual-Module Weighted-Voting Dynamics & 3D Saddle-Node

Under Control Group 3, a conservative module votes with weight $1$ according to immediate payoff difference $U_{\mathrm{new}}(s)-U_{\mathrm{old}}$, while an exploratory module casts a fixed exploration vote $+1$ with dynamic speaking weight $z(t)\ge 0$. Combined with fallback diffusion $\mu(1-2p)$ (ensuring the legacy share $1-p$ never vanishes), the **coarse-grained dual-module weighted-voting dynamics** [8, 9] read:

$$
\begin{aligned}
\frac{dp}{dt} &= p(1-p)\big[U_{\mathrm{new}}(s) - U_{\mathrm{old}} + z\big] + \mu(1-2p), \\
\frac{ds}{dt} &= \gamma p(1-s) - \delta s, \\
\frac{dz}{dt} &= (1-\alpha)\,\Phi(p, s) - \beta z,
\end{aligned}
$$

with baseline constants $U_{\mathrm{old}}=0.60$, $U_{\mathrm{new}}(s)=0.20+0.80s$, $\mu=0.005$, $\gamma=0.04$, $\delta=0.01$ ($\rho=\delta/\gamma=0.25$), $\beta=1.2$, $\Phi(p,s)=(1-p)(1-s)$ (note: because of $(1-s)$, Sandbox B does not claim strict representational blindness; full blindness is restored in Sandbox C and Boss 2), and exogenous utilitarian analgesic suppression $\alpha\in[0,1]$.

Eliminating the slow manifold $s^*(p)=\frac{p}{p+\rho}$ and quasi-steady tension $z^*(p,\alpha)=\frac{1-\alpha}{\beta}(1-p)(1-s^*(p))$ yields the 1D equilibrium equation $F_\alpha(p) \equiv p(1-p)[U_{\mathrm{new}}(s^*(p))-U_{\mathrm{old}}+z^*(p,\alpha)]+\mu(1-2p)=0$.

**Proposition 3.1 — Tier 1 (Analytical Proof / Proposition): Sufficient Conditions for 3D Codimension-1 Saddle-Node Bifurcation**. At any equilibrium of the 3D autonomous system, the characteristic polynomial $\lambda^3 + a_1\lambda^2 + a_2\lambda + a_3 = 0$ of the $3\times 3$ Jacobian $J(p,s,z;\alpha)$ satisfies the exact symbolic identity:

$$
a_3(p,\alpha) \equiv -\det J(p,s^*,z^*;\alpha) = -(\gamma p + \delta)\beta\,F'_\alpha(p)
$$

At the fold point $(p_{\mathrm{SN}}=0.06083220,\; s^*=0.19570753,\; z^*=0.16655956,\; \alpha_c=0.73538980)$:
1. **Legitimate 1D Center-Manifold Reduction**: $a_1 = 1.289950 > 0$, $a_2 = 0.119593 > 0$, $a_3 = 0$ (symbolic residual `8.12e-34`), and $a_1 a_2 - a_3 = 0.154269 > 0$, so $J$ has strictly **one simple zero eigenvalue** and **two strictly negative real-part eigenvalues**.
2. **Quadratic Non-Degeneracy**: $F''_{\alpha_c}(p_{\mathrm{SN}}) = +2.038448 \neq 0$.
3. **Parameter Transversality**: $\frac{\partial F_\alpha}{\partial \alpha}\big|_{\alpha_c, p_{\mathrm{SN}}} = -\frac{p_{\mathrm{SN}}(1-p_{\mathrm{SN}})^2(1-s^*)}{\beta} = -0.035963 \neq 0$.

By the Center Manifold Theorem and Sotomayor's Bifurcation Theorem [10], a non-degenerate 3D codimension-1 saddle-node bifurcation occurs at $\alpha_c \approx 0.735390$.

**Verification 3.2 — Tier 2 (Computer-Assisted Verification via mpmath.iv)**: Using 30-dps outward-rounded interval arithmetic, the entire continuous lower branch $[p_L(1), p_{\mathrm{SN}}-10^{-9}]$ (`180` sub-intervals, certified $\min(a_1 a_2 - a_3)\ge 0.15427 > 0$) and upper branch $[p_H(1), p_H(0)]$ are enclosed and certified to satisfy all 3D Routh–Hurwitz inequalities ($a_1, a_2, a_3 > 0, a_1 a_2 - a_3 > 0$), ruling out hidden complex-conjugate imaginary-axis crossings.

**Three-Act Evolution — Tier 3 (High-Precision Numerical Observation)**: Act 1 ($z\equiv 0$) locks into the comfort zone $p_L^*=0.013762$. In Act 2 ($\alpha=0$), $s$ behaves genuinely as the slow variable ($\max\lvert\dot{p}\rvert/\max\lvert\dot{s}\rvert=3.408$); net utility drops to a trough $\min\bar{U}=0.461459$ (explicitly reported as `+0.01146` above the `0.45` reference line) before transitioning to $p_H^*=0.979667$ (preserving `2.03%` legacy fallback), while $z$ decays by `99.54%` to a small positive residual `0.003445` (nonzero since $\delta>0, p<1 \implies s^*<1$). In Act 3, 18-round dynamic bisection ($T=40000$) numerically observes $\alpha_{c,\mathrm{dyn}}=0.735379$ (difference `-1.07e-5` vs. static).

![Figure 4: Sandbox B 1.0 Three-Act Evolution and 2D/3D Phase Portraits](outputs/figures_en/sandbox_b_evolution_and_phase.png)

![Figure 5: Sandbox B 1.0 Static Analytic vs. Dynamic Bifurcation and Bistable Hysteresis](outputs/figures_en/sandbox_b_bifurcation.png)

### 3.2 Sandbox C 1.0: Purely Blind Symmetric Corridor, Empirical Closure Boundary & $O(1/M)$ Pathology

Restoring **purely blind exploration** across $M$ competing tools uses the normalized Herfindahl stagnation potential $\Phi_H(\mathbf{p})=\frac{M\sum_{i=1}^M p_i^2 - 1}{M-1}\in[0,1]$ and fitness $f_i = U_i(s_i) + z(1/M - p_i)$.

- **Tier 3 (High-Precision Numerical Observation)**: For $M=2$, identical blind parameters screen true innovations ($p_H^*=81.44\%$, legacy fallback `18.56%`) from false innovations (automatic stop-loss at $p_{\mathrm{false}}^*=11.15\%$). Under rigorous audit, the corridor collapse point is strictly labeled an **empirical baseline-slice numerical closure boundary**: $\Delta_{0,\max}=0.646412, \kappa_{\mathrm{close}}=1.107370$. In the three-generation relay ($\alpha_c^{(2\to 3)}=0.868473$), terminal legacy ordering $p_1(5.93\%) > p_2(1.19\%)$ arises because $T_1$ is a non-forgetting fixed baseline ($U_1\equiv 0.60$), whereas neglected $T_2$ decays via $-\delta s_2$ below $U_1$.
- **Proposition 3.3 — Tier 1 (Analytical Proof / Proposition): $O(1/M)$ Thrust-Dilution Pathology**. Since $\Phi_H(\mathbf{p})\le 1$ enforces $z\le \kappa \equiv (1-\alpha)/\beta$, the startup exploration thrust imparted to a newly introduced candidate ($p_{\mathrm{new}}\approx 0$) is strictly bounded above by:

$$
z\left(\frac{1}{M} - p_{\mathrm{new}}\right) \le \frac{\kappa}{M} = O\!\left(\frac{1}{M}\right) \xrightarrow{M\to\infty} 0
$$

At baseline $\kappa=0.7692$, as $M=2, 3, 5, 10, 20, 50$ obsolete tools accumulate, the maximum startup thrust collapses from `0.3846` to `0.0154`, inflating the required $\kappa$ to cross $\Delta_0=0.40$ from `0.80` to `20.0`. Thus, this simplex form lacks scale invariance to retired legacy tools; high-generation extensions require active-candidate subset normalization.

![Figure 6: Sandbox C 1.0 Purely Blind Symmetric Screening and Baseline-Slice Closure Boundary](outputs/figures_en/sandbox_c_blind_and_corridor.png)

![Figure 7: Sandbox C 1.0 Three-Generation Simplex Coexistence Relay](outputs/figures_en/sandbox_c_multigen_relay.png)

### 3.3 Boss 2: Blind Exploration, Poison-Apple Three-Zone Corridor & High-Metabolic Divergence

Boss 2 strips $(1-s)$ from stagnation drive ($\Phi(p)=1-p$), adds a capped survival reserve $E(t)\in[0, E_{\max}=5.0]$ evolving as $\dot{E}=\bar{U}(t)-U_{\mathrm{met}}$ (bankruptcy if $E\le 0$), and runs $N_{\mathrm{trials}}=8$ blind-box rounds drawing either a true tool ($U_{\mathrm{true}}(s)=0.20+0.80s$, prob. $1-q_{\mathrm{poison}}$) or a poison-apple trap ($U_{\mathrm{poison}}(s)=0.20+0.25s \le 0.45 < U_{\mathrm{met}}$, prob. $q_{\mathrm{poison}}$).

**Proposition 3.4 — Tier 1 (Analytical Proof / Proposition): True-Tool Drawdown Monotonicity Bound & Exact Necessary-and-Sufficient Domain**. Writing deficit rate $A(s)p - B = (0.40 - 0.80s)p - (0.60 - U_{\mathrm{met}})$ and skill growth $C(s)p - D(s) = 0.04(1-s)p - 0.01s$, the numerator of $\frac{\partial}{\partial p}\!\left(\frac{d(\text{deficit})}{ds}\right)$ is:

$$
N(s; B) \equiv B C(s) - A(s) D(s) = 0.008\,s^2 - (0.04 B + 0.004)\,s + 0.04 B
$$

with parabola vertex $s_{\mathrm{vertex}} = 2.5 B + 0.25$ and physical bleeding domain $s\in[0, s_{\mathrm{stop}})$, where $s_{\mathrm{stop}}=\frac{U_{\mathrm{met}}-0.20}{0.80} < 0.5$.
1. **Baseline $U_{\mathrm{met}}=0.52$ ($B=0.08$)**: $N(s; 0.08) = 0.008s^2 - 0.0072s + 0.0032$ has discriminant $\Delta = -79/1562500 = -5.056\times 10^{-5} < 0$, establishing $N(s)>0$ everywhere and hence worst-case drawdown along $p\equiv 1$ ($\kappa\to\infty$):

$$
D_{\max}^{\mathrm{true}}(\kappa; U_{\mathrm{met}}=0.52) \le \int_0^{0.4}\frac{0.32-0.80s}{0.04-0.05s}\,ds = 6.4(1 - \ln 2) \approx \mathbf{1.963858} < E_{\max} = 5.0
$$

2. **Exact Necessary and Sufficient Domain on $[0, s_{\mathrm{stop}})$**: Discriminant negativity $\Delta(B)<0$ corresponds to global positivity on $(-\infty,+\infty)$ rather than $[0, s_{\mathrm{stop}})$. Analyzing the physical domain directly:
   - For $U_{\mathrm{met}}\le 0.20$ ($B\ge 0.40$), $\bar{U}(p,s)\ge 0.20\ge U_{\mathrm{met}}$ everywhere, yielding identically zero drawdown ($\Delta E\equiv 0$);
   - For $U_{\mathrm{met}}\in(0.20, \frac{8}{15})\approx(0.20, 0.533333)$, $s_{\mathrm{vertex}} > s_{\mathrm{stop}}$, so $N$ decreases on $[0, s_{\mathrm{stop}}]$ to endpoint minimum $N(s_{\mathrm{stop}}; B) = \frac{B(25B+6)}{400} > 0$;
   - For $U_{\mathrm{met}}\in[\frac{8}{15}, 0.30+0.20\sqrt{2}]\approx[0.533333, 0.582843]$, $s_{\mathrm{vertex}}\le s_{\mathrm{stop}}$ and $N(s_{\mathrm{vertex}}; B)\ge 0$ (tangency at $0.582843$);
   - For $U_{\mathrm{met}} > 0.582843$, $s_{\mathrm{vertex}} < s_{\mathrm{stop}}$ and $N(s_{\mathrm{vertex}}; B) < 0$, so monotonicity fails.

Hence, the exact necessary and sufficient non-trivial range for $p\equiv 1$ drawdown monotonicity is **$U_{\mathrm{met}}\in(0.20, 0.582843]$** (zero drawdown for $U_{\mathrm{met}}\le 0.20$).

**Proposition 3.5 — Tier 1 (Analytical Proof / Proposition): High-Metabolic Slow-Manifold Divergence**. Along the slow manifold $s^*(p)=\frac{p}{p+0.25}$, net utility attains its minimum:

$$
\bar{U}_{\min,\mathrm{slow}} = 0.60 + 0.40\cdot\frac{2\sqrt{2}-3}{4} = 0.30 + 0.20\sqrt{2} \approx \mathbf{0.582843}, \qquad p_{\min,\mathrm{slow}} = \frac{\sqrt{2}-1}{4} \approx 0.103553
$$

For any $U_{\mathrm{met}}\in(0.582843, 0.60]$, as $\kappa\to\kappa_{\mathrm{lock}}^+$, trajectories linger arbitrarily long near the saddle-node ghost and slow-manifold trough while strictly satisfying $\bar{U}(t)<U_{\mathrm{met}}$, driving true-tool drawdown to $+\infty$. High-precision probes at $U_{\mathrm{met}}=0.588$ numerically observe $D_{\max}$ escalating from `3.017` to `6.084 → 15.835 → 21.382+` as $\kappa-\kappa_{\mathrm{lock}}$ shrinks from $10^{-2}$ to $10^{-5}$. Any blanket claim of "unboundedly safe true-tool exploration" without restricting $U_{\mathrm{met}}$ is therefore invalid.

Under **Tier 3 (High-Precision Numerical Observation)** ($5\times 100$ Monte Carlo & 256-sequence exact enumeration), the $(\kappa, q_{\mathrm{poison}})$ and $(\kappa, U_{\mathrm{met}})$ planes separate cleanly into **Grey comfort-zone lock-in**, **Green self-iteration corridor**, and **Red blind-bankruptcy zone**, with the corridor closing at empirical ceiling $U_{\mathrm{met,max}}=0.5903$ ($q_{\mathrm{poison}}=0.30$).

![Figure 8: Boss 2 Three-Zone Blind Survival Corridor Phase Diagrams](outputs/figures_en/fig_boss2_three_zone_phase.png)

![Figure 9: Boss 2 Coupled Trajectories at Three Representative Operating Points](outputs/figures_en/fig_boss2_trajectories.png)

---

## 4. Cross-Paradigm Stress Test: Hero-Diary Distillation & Architectural Saturation Correction (Boss 3)

Boss 3 tests whether an open-loop static imitator (Control Group 1) trained solely on `80` successful in-distribution (ID) hero-diary trajectories ($\Delta_0\in[0.30, 0.45], \gamma=0.04$, hiding latent tension $z$ and environment parameters) can generalize across OOD pain gaps and slow skill ramps. The full 5D input is $o_t^{(5\mathrm{D})} = [p_t, s_t, \bar{U}_t, U_{\mathrm{new}}(s_t)-U_{\mathrm{old}}, a_{t-1}]$, predicting logit increment $a_t=\operatorname{logit}(p_{t+1})-\operatorname{logit}(p_t)$. All experimental metrics below belong to **Tier 3 (High-Precision Numerical Observation)**.

### 4.1 Linear/Polynomial Controls, 4D Input Specification & Compliant Binomial Statistics

To rule out bounded-activation GRU saturation artifacts, we benchmark pure linear Ridge, quadratic polynomial Ridge (`Poly2 Ridge`, 14 params, no $1/p$), Poly2+replicator-diffusion Ridge, 5-seed linear-skip residual MLP, and a 5-seed **4D hide-$s_t$ GRU** on the exact same $z$-free dataset.

The exact 4D hide-$s_t$ GRU input vector is:

$$
o_t^{(4\mathrm{D})} = \big[p_t,\; \bar{U}_t,\; \Delta\bar{U}_t,\; a_{t-1}\big], \qquad \Delta\bar{U}_t \equiv \bar{U}_t - \bar{U}_{t-1}\;(\Delta\bar{U}_0=0)
$$

Relative to the 5D input, this ablation **simultaneously removes explicit $s_t$ and the severely OOD-shifting channel $U_{\mathrm{new}}(s_t)-U_{\mathrm{old}}$**, replacing them with observable net-utility difference $\Delta\bar{U}_t$. Its validation $R^2$ computed directly from logged `val_mse_per_seed` and deterministic $\operatorname{Var}(Y_{\mathrm{val}})=6.289882\times 10^{-3}$ is **`0.9984 ± 0.0001`** (per-seed `[0.998524, 0.998285, 0.998349, 0.998577, 0.998420]`). Bounded rates strictly avoid out-of-bounds `mean ± std` and report exact counts plus Wilson [15] and Clopper–Pearson [16] 95% CIs, keeping original 5 seeds and additional 15 seeds separate (Table 4.1):

| Model (Identical $z$-Free Hero-Diary Training Set) | Val $R^2$ | Axis A $\Delta_0=0.60$ | Axis A $\Delta_0=0.70$ | Axis A $\Delta_0=0.75$ (Seed Count / Traj. / Wilson 95% CI / CP 95% CI) | Axis B $\gamma=0.006$ |
|---|---:|:---:|:---:|:---:|:---:|
| **Native Dual-Module Agent** | — | `100%` | `100%` | **`100%`** (`10/10`) | `100%` |
| **Poly2 Ridge (14 params, no $1/p$)** | `0.9864` | **`100%`** | **`100%`** | **`100%`** (`10/10`) | **`100%`** |
| **Poly2 + Diffusion Ridge (15 params)** | `0.9894` | **`100%`** | **`100%`** | **`100%`** (`10/10`) | **`100%`** |
| **Pure Linear Ridge (6 params)** | `0.9558` | **`100%`** | **`100%`** | `0%` (`0/10`) | **`100%`** |
| **Linear-Skip Residual MLP (5 seeds)** | `0.9941` | `5/5` (`50/50`) | `2/5` (`20/50`) | `2/5` (`20/50`) · W `[0.118, 0.769]` · CP `[0.053, 0.853]` | `5/5` |
| **4D Hide-$s_t$ GRU (5 seeds, $[p_t,\bar{U}_t,\Delta\bar{U}_t,a_{t-1}]$)** | **`0.9984`** | **`5/5`** (`50/50`) | **`5/5`** (`50/50`) | **`5/5`** (`50/50`) · W `[0.566, 1.000]` · CP `[0.478, 1.000]` | **`5/5`** |
| **5D-GRU Original 5 Seeds** | `0.9996` | `4/5` (`39/50`) | `3/5` (`34/50`) | **`3/5`** (`30/50`) · W `[0.231, 0.882]` · CP `[0.147, 0.947]` | `5/5` |
| **5D-GRU Additional 15 Seeds (Replication)** * | — | `11/15` (`110/150`) | `8/15` (`86/150`) | **`9/15`** (`88/150`) · W `[0.357, 0.802]` · CP `[0.323, 0.837]` | `15/15` |
| **5D-GRU Combined 20 Seeds** * | — | `15/20` (`149/200`) | `11/20` (`120/200`) | **`12/20`** (`118/200`) · W `[0.387, 0.781]` · CP `[0.361, 0.809]` | `20/20` |

*\*Note: Original 5 seeds log open-loop $R^2=0.9996\pm 0.0002$ and closed-loop ID $p$-RMSE `0.0032±0.0007`; the additional 15 seeds independently replicate closed-loop ID reconstruction ($p$-RMSE `0.0085±0.0091`, `100%` ID breakthrough) and all 160 OOD test rollouts.*

### 4.2 Attribution Revision and Frozen-$s$ Physical Dynamics-Shift Stress Test

1. **Refuting "Information-Theoretic Indistillability"**: Because 14-parameter Poly2 Ridge achieves `100%` across all OOD Axis A and B points and the 4D GRU achieves `5/5` (moreover, as a **Tier 1** algebraic observation, retaining $(p_t,\bar{U}_t)$ makes $U_{\mathrm{new}}(s_t)=U_{\mathrm{old}}+(\bar{U}_t-U_{\mathrm{old}})/p_t$ algebraically identifiable for all $p_t>0$), we formally revise the attribution: **when fast variable $z$ tracks the quasi-steady manifold $z^*(p,s)=(1-p)(1-s)/1.2$, exogenous state feedback is in principle statically distillable by models with linear/low-order polynomial extrapolation priors; bounded 5D-GRU stalling is architectural $\tanh/\sigma$ gate saturation driven by the strongly shifting $U_{\mathrm{new}}(s_t)-U_{\mathrm{old}}$ channel.**
2. **Frozen-$s$ Physical Dynamics-Shift Stress Test ($\Delta_0=0.40, T=400$)**: Forcing $ds/dt\equiv 0$ ($s(t)\equiv s_{\mathrm{frozen}}$) creates a genuine covariate/dynamics shift [13]. The native system converges to the exact analytical intermediate equilibrium of $p(1-p)[U_{\mathrm{new}}(s_f)-U_{\mathrm{old}}+(1-p)(1-s_f)/1.2]+\mu(1-2p)=0$: **$s_f=0.06 \Rightarrow p^*_{\mathrm{native}}=0.5482$** and **$s_f=0.25 \Rightarrow p^*_{\mathrm{native}}=0.6679$**. By contrast, we numerically observe severe overshoot to `0.94–1.00` by 5D-GRU (`0.9493 / 0.9500`), 4D-GRU (`0.9418 / 0.9547`), and even Poly2 Ridge (`0.9999 / 0.9999`)—only pure Linear Ridge stays near (`0.5302 / 0.6959`). Static distillation thus captures on-manifold trajectory correlations rather than independent causal physics.

![Figure 10: Boss 3 Dual-Axis OOD Breakthrough Comparison with Ridge Controls and Wilson 95% CI](outputs/figures_en/fig_boss3_breakthrough_comparison.png)

![Figure 11: Boss 3 Closed-Loop OOD Trajectories Showing Poly2 Tracking vs. Bounded 5D-GRU Saturation](outputs/figures_en/fig_boss3_failure_mode.png)

---

## 5. Welfare Paradox Endgame: Three-Pole Hopf Audit & Equal-Authority Pure-$\alpha$ Fuse (Boss 4)

### 5.1 Part A: Three-Tier Dynamical Audit of the Adaptive Utilitarian Welfare Officer

Upgrading static $\alpha$ in Sandbox B to a real-time adaptive analgesic welfare officer gives:

$$
\frac{d\alpha}{dt} = \lambda_+ \sigma_k\big(U_c - \bar{U}(t)\big)(1 - \alpha) - \lambda_- \sigma_k\big(\bar{U}(t) - U_c\big)\alpha, \qquad \sigma_k(x) = \frac{1}{1+e^{-kx}}
$$

**Proposition 5.1 — Tier 1 (Analytical Proof / Proposition): Guaranteed High-Gain Hopf Instability via Three-Pole Negative Feedback on $U_c\in(0.582843, 0.595070)$**. Along the slow manifold $s^*(p)=\frac{p}{p+0.25}$, $\bar{U}_{\mathrm{slow}}(p)=\frac{8p^2+10p+3}{5(4p+1)}$ strictly decreases over $[p_L(1), p_{\min,\mathrm{slow}}]=[0.013762, 0.103553]$ from $\bar{U}_{\mathrm{slow}}(p_L(1))\approx 0.595070$ to global minimum $\bar{U}_{\min,\mathrm{slow}}=0.30+0.20\sqrt{2}\approx 0.582843$, while the required sedation satisfies $\alpha^*(p)\in[\alpha_c, 1)=[0.735390, 1)\subset(0,1)$.

1. **Strict Domain Restriction**: When $U_c < 0.582843$, $\bar{U}_{\mathrm{slow}}(p) - U_c > 0$ holds everywhere, so $\sigma_k(U_c-\bar{U}^*)\sim e^{-k(\bar{U}^*-U_c)}\to 0$ as $k\to\infty$ and the lower equilibrium pair annihilates via a saddle-node bifurcation at finite $k_{\max}(U_c)$ (e.g., $k_{\max}(0.5824)=4426.479812$ for $\lambda_+=0.35, \lambda_-=0.015$). Hence, the $k\to\infty$ asymptotic proposition strictly applies on:

$$
U_c \in \big(\bar{U}_{\min,\mathrm{slow}},\; \bar{U}_{\mathrm{slow}}(p_L(1))\big) = (0.582843,\; 0.595070)
$$

2. **Three-Pole Feedback Sign & Asymptotic Scaling**: For any $U_c\in(0.582843, 0.595070)$, a unique smooth lower branch persists as $k\to\infty$ with $p^*(k)\to p_\infty(U_c)\in(p_L(1), p_{\min,\mathrm{slow}})$, $\bar{U}_{\mathrm{slow}}(p_\infty)=U_c$, $s_\infty<0.5$, $\alpha_\infty\in[\alpha_c,1)$, and $\frac{d\bar{U}_{\mathrm{slow}}}{dp}(p_\infty)<0$:
   - Along the loop $\alpha\to z\to p\to \bar{U}\to\alpha$, the four partial derivatives carry signs $\frac{\partial\dot{z}}{\partial\alpha}=-(1-p)(1-s)<0$, $\frac{\partial\dot{p}}{\partial z}=p(1-p)>0$, $\frac{\partial\bar{U}}{\partial p}=0.8s-0.4<0$, and $G_\alpha\equiv\frac{\partial\dot{\alpha}}{\partial\bar{U}}=-k\sigma_k^*(1-\sigma_k^*)[\lambda_+(1-\alpha^*)+\lambda_-\alpha^*]<0$, whose product $(-)(+)(-)(-)<0$ forms a **third-order inertial negative feedback loop**;
   - Equilibrium $\dot{\alpha}=0$ pins $\sigma_k^*=\frac{\lambda_-\alpha^*}{\lambda_+(1-\alpha^*)+\lambda_-\alpha^*}=O(1)$ independently of $k$, keeping diagonal damping $j_{33}=-(\lambda_+\sigma_k^*+\lambda_-(1-\sigma_k^*))=O(1)$ bounded while $\lvert G_\alpha\rvert=\Theta(k)\to\infty$;
   - Since $j_{00}=-\mu\frac{2p^2-2p+1}{p(1-p)}<0$ and $j_{11}, j_{22}, j_{33}<0$, we have $a_1=-\operatorname{tr}(J)>0$ and $a_1, a_2=O(1)$. Symbolic expansion of the quartic characteristic polynomial gives:

$$
\frac{\partial a_3}{\partial G_\alpha} = p^*(1-p^*)^2(1-s^*)\big(U_{\mathrm{new}}(s^*)-U_{\mathrm{old}}\big) < 0 \implies a_3(k) = +\Theta(k) > 0,
$$

$$
\frac{\partial a_4}{\partial G_\alpha} = p^*(1-p^*)^2(1-s^*)(\gamma p^*+\delta)\,\frac{d\bar{U}_{\mathrm{slow}}}{dp}\Big|_{p^*} < 0 \implies a_4(k) = +\Theta(k) > 0
$$

Crucially, $a_4(k)=+\Theta(k)>0$ strictly rules out a real zero-eigenvalue saddle-node ($a_4=\det J=0$), while the 4D Routh–Hurwitz discriminant obeys:

$$
H_3(k) \equiv a_1 a_2 a_3 - a_3^2 - a_1^2 a_4 = -\text{fb}_3^2 + O(k) = -\Theta(k^2) \xrightarrow{k\to\infty} -\infty
$$

Whenever the low-$k$ branch is initially stable (as holds across the entire original parameter box where $\min\frac{\lambda_+}{\lambda_++\lambda_-}=0.7895>\alpha_c=0.7354$), the Intermediate Value Theorem guarantees a finite critical steepness $k_H\in(0,\infty)$ with $H_3(k_H)=0$ and $a_1, a_3, a_4>0$, yielding a pure-imaginary conjugate pair $\pm i\sqrt{a_3/a_1}$ crossing the imaginary axis. We accordingly **retract the earlier erroneous claim that first-order single-threshold feedback cannot generate limit cycles**; the original box ($k\le 300$) merely occupies the low-gain stable regime.

**Verification 5.2 — Tier 2 (Computer-Assisted Verification via mpmath.iv): Local No-Hopf Certification in the Original Low-Gain Box**.
- **Monotone Sandwiching & Complement Exclusion**: Because $\frac{\partial F_\alpha(p)}{\partial \alpha}=-\frac{p(1-p)^2(1-s^*(p))}{\beta}<0$, the strict monotone sandwich **$F_1(p)\le F_\alpha(p)\le F_0(p)$** holds for all $\alpha\in[0,1]$, trapping every interior root of the transcendental equilibrium equation $F_{\alpha(p)}(p)=0$ inside the cubic-bounded feasible union $[p_L(1), p_M(1)]\cup[p_H(1), p_H(0)]=[0.013762, 0.231864]\cup[0.979375, 0.979667]$. Exact Sturm sequences on $F_1$ (numerator $-960p^3+1176p^2-234p+3$: exactly 3 roots in $(0,1)$) and Descartes' rule of signs on $F_0$ (numerator $-460p^3+176p^2+266p+3$: single sign change, unique positive root) strictly exclude equilibria on the complement.
- **Outward-Rounded Enclosure**: Covering the original low-gain continuous parameter box ($U_c\in[0.560,0.588], \lambda_+\in[0.15,0.60], \lambda_-\in[0.005,0.040], k\in[80,300]$) at 18 dps certifies **`1518` leaf boxes and `0` unresolved boxes** satisfying the no-pure-imaginary-root condition ($a_1>0$ and $H_3\neq 0$ or $a_3\le 0$).
- **Explicit $\mathbb{R}^4$ Topological Caveat**: Because the Poincaré–Bendixson theorem does **not** hold in $\mathbb{R}^4$, ruling out local classical Hopf bifurcations inside the box does not logically exclude periodic orbits arising via saddle-node bifurcation of limit cycles, homoclinic/heteroclinic bifurcations from the 541 saddle-foci, or continuation from branches outside the box.

**High-Precision Periodic-Orbit & Stability Checks — Tier 3 (High-Precision Numerical Observation)**:
1. **High-Steepness Supercritical Hopf Witnesses**:
   - In-domain witness ($U_c=0.5850\in(0.582843, 0.595070), \lambda_+=0.35, \lambda_-=0.015$): $k_H=\mathbf{2396.196678}$ ($\omega_0=0.430918, T_0=14.581$), transversality $\frac{d(\operatorname{Re}\lambda)}{dk}=+2.803\times 10^{-5}>0$, symbolic Kuznetsov [10] first Lyapunov coefficient **$l_1=-35.473286<0$** (supercritical).
   - Near-boundary finite-steepness witness ($U_c=0.5824 < 0.582843$): triggered near $\bar{U}_{\min,\mathrm{slow}}$ *prior* to finite saddle-node annihilation at $k_{\max}\approx 4426.48$, yielding $k_H=\mathbf{1970.567686}$ ($\omega_0=0.399387, T_0=15.732$), transversality $+2.876\times 10^{-5}>0$, **$l_1=-26.291886<0$**; stiff `Radau` and `BDF` solvers (`rtol=1e-11, atol=1e-13`) agree to four significant figures at $k_H+10$ ($\Delta p=9.315\times 10^{-5}$ vs. `9.313e-5`) and $k_H+30$ (`4.882e-4` vs. `4.881e-4`).
2. **Pointwise Audit of 49 Low-State Phase-Map Points**: Among `49` `low_fixed` grid points at $T=2500$, **48/49** are verified to converge to exact asymptotically stable equilibria ($\max\lVert F(x^*)\rVert_\infty=5.26\times 10^{-14}<10^{-12}, \max\operatorname{Re}\lambda=-0.00090<0$), while **1 point ($U_c=0.574, k=226.67$)** escapes slowly through a ghost bottleneck to the high steady state ($p=0.9797$) by $T=40000$.
3. **Hybrid Schmitt-Trigger Hysteresis (`0.57/0.59`) with Explicit Saltation Matrix**: Defining discrete mode $m\in\{0,1\}$ ($m=1$: $\dot{\alpha}=\lambda_+(1-\alpha)$; $m=0$: $\dot{\alpha}=-\lambda_-\alpha$) and switching surfaces $h_{\mathrm{on}}(\mathbf{x})=\bar{U}-0.57=0$, $h_{\mathrm{off}}(\mathbf{x})=\bar{U}-0.59=0$ (transversal: $n^T f=+0.001080$ and $-0.001626$), we locate period $T=54.645018$ (residual `8.56e-14`), multiply both explicit Saltation matrices [11] $S=I+\frac{(f_+-f_-)n^T}{n^T f_-}$ into the variational monodromy map, and obtain maximum nontrivial multiplier **$\lvert\mu_{\max}\rvert=0.759199<1$**, matching central finite-difference Poincaré eigenvalues to **`3.60e-10`**.
4. **Smooth 5D Perception-Lag System ($\tau_{\mathrm{lag}}=10$) Variational Monodromy**: Adding $\tau_{\mathrm{lag}}\dot{\hat{U}}=\bar{U}-\hat{U}$ lowers $k_H$ at $U_c=0.585$ by `3.65×` (from `2396.20` to `656.58`). At $k=820.7$, we locate $T=45.31357$ (closure error `7.28e-14`), trivial Floquet error **$\lvert\mu_{\mathrm{triv}}-1\rvert=2.34\times 10^{-13}\ll 10^{-5}$**, and maximum nontrivial multiplier **$\lvert\mu_{\max}\rvert=0.703232<1$**. Both cycles provide high-precision numerical verification of local orbital stability coexisting bistably with $p_H^*\approx 0.980$.

![Figure 12: Boss 4 Part A Three-Tier Audit of the Adaptive Utilitarian Welfare Officer](outputs/figures_en/fig_boss4_sisyphus_limit_cycle.png)

### 5.2 Part B: Equal-Authority Fair Control — Pure-$\alpha$ Strategy 3a vs. Actuator Strategy 3b

In the high-risk Boss 2 Red-zone setting ($\kappa_0=0.68, E_{\max}=5.0, U_{\mathrm{met}}=0.52, N_{\mathrm{trials}}=8$, $5\times 100$ MC), removing the extra $-k_{\mathrm{fuse}}p(1-p)$ braking actuator yields **Strategy 3a (Equal-Authority Pure-$\alpha$ Safety-Floor Fuse, $k_{\mathrm{fuse}}=0$)**, which uses the exact same $\alpha\in[0,1]$ channel as Strategies 2a/2b—setting $\alpha_{\mathrm{fuse}}=1$ only when $E(t)\le E_{\mathrm{crit}}$ and relying purely on natural payoff disadvantage to retract poison-apple share (echoing safety-shielding principles [14]). **Tier 3 (High-Precision Numerical Observation)** summarizes all five protocols (Table 5.1):

| Welfare Protocol | Control Authority | $q=0.20$ Surv. / Leap / Net | $q=0.30$ Surv. / Leap / Net | $q=0.50$ Surv. / Leap / Net | Empirical Golden Window $(E_{\mathrm{crit,low}}, E_{\mathrm{crit,high}})$ |
|---|---|---|---|---|---|
| **Strategy 1: No Welfare** | None | `14.2% / 100% / 14.2%` | `5.8% / 100% / 5.8%` | `0.2% / 100% / 0.2%` | — |
| **Strategy 2a: Static Utilitarian** | $\alpha\in[0,1]$ only | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | — |
| **Strategy 2b: Adaptive Utilitarian** | $\alpha\in[0,1]$ only | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | — |
| **Strategy 3a: Pure-$\alpha$ Fuse (Equal Authority)** | **$\alpha\in[0,1]$ only ($k_{\mathrm{fuse}}=0$)** | **`100% / 100% / 100%`** | **`100% / 100% / 100%`** | **`100% / 100% / 99.6%`** | **`(0.234451, 4.209563)`** |
| **Strategy 3b: Actuator-Assisted Fuse** | $\alpha\in[0,1]$ + $-0.5p(1-p)$ | **`100% / 100% / 100%`** | **`100% / 100% / 100%`** | **`100% / 100% / 99.6%`** | **`(0.072919, 4.157720)`** |

Even without any extra braking actuator in $\dot{p}$, Strategy 3a at $E_{\mathrm{crit}}=2.0$ numerically observes **`100%` survival and `100%` true-tool breakthrough** (`99.6%` net success at $q=0.50$ reflects `0.4%` lives drawing 8 consecutive poison apples). Compared to 3b, 3a requires a slightly higher lower margin (`0.2345` vs. `0.0729`, slower natural retraction) but enjoys a slightly wider upper ceiling (`4.2096` vs. `4.1577`, since true tools that already cleared the saddle are not forcibly pulled back). **Explicit Engineering Assumptions**: both Strategies 3a and 3b assume (1) noiseless real-time observability of reserve $E(t)$, and (2) a round-transition reset signal releasing the latched fuse when a new candidate tool arrives.

![Figure 13: Boss 4 Part B Five Welfare Protocols Pareto Frontier and Equal-Authority Pure-α Control](outputs/figures_en/fig_boss4_protocol_tradeoff.png)

---

## 6. Discussion, Limitations, and Future Falsification Roadmap

### 6.1 Graded Responses to the Two Computational-Philosophical Theses

1. **AI-Welfare & Open-Loop Pretraining Line**: Strictly within functional and dynamical bounds, Sandbox A 1.1 and Boss 1 show that pure open-loop autoregressive MLE (Control Group 1) acquires only a $\Theta(\log L)$-reversible statistical mirror from survivor-biased streams—providing no dynamical basis for attributing biological-style survival valence to bare open-loop pretraining backbones. Simultaneously, our conditional welfare proposition (Sandbox B & Boss 4) highlights that if future Control Group 3 self-iterative agents rely structurally on anti-homeostatic tension, blanket analgesic interventions induce saddle-node lock-in or Sisyphus cycles, whereas non-utilitarian **safety-floor shielding ("floor without analgesia")** reconciles survival and self-iteration even under strictly equal control authority.
2. **Self-Iterative AGI Line**: Boss 3's linear/Poly2 controls deliver a vital self-correction: on deterministic low-dimensional slow-fast manifolds where $z$ hugs $z^*(p,s)$, static imitation is not information-theoretically barred from distilling pain-crossing policies; rather, static imitators break down under **off-manifold physical dynamics shifts** (frozen-$s$ overshoot) and **bounded-activation architectural saturation**.

### 6.2 Known Theoretical and Engineering Limitations

1. **Low-Dimensional ODE Abstraction**: Sandboxes B/C and Boss 2/4 are continuous deterministic low-dimensional ODEs lacking high-dimensional sensory noise, partial observability (POMDPs), and RL function-approximation variance.
2. **$O(1/M)$ Dilution Pathology (Sandbox C)**: Global simplex averaging lacks scale invariance to obsolete historical tools.
3. **High-Metabolic Divergence Boundary (Boss 2)**: Bounded true-tool drawdown requires $U_{\mathrm{met}}\le 0.582843$; in harsher metabolic regimes, pure blind exploration diverges at the slow-manifold trough.
4. **Idealized Fuse Observability (Boss 4 Part B)**: Real-world reserves $E(t)$ suffer observation delay, noise, and cold-start risk-critic blind spots.

### 6.3 Next Decisive Falsification Step

The decisive next stage moves entirely outside custom ODE sandboxes into unmodified third-party RL / Safe-RL benchmarks (e.g., `MiniGrid-LavaCrossing` and `Safety-Gymnasium`), pitting blind anti-homeostatic tension plus learned non-analgesic safety-floor shielding against `Vanilla PPO`, `PPO + RND`, and `PPO-Lagrangian` under strict anti-cheating protocols (zero reward shaping, zero oracle shielding, full-lifecycle cold-start death accounting, and shield moral-hazard auditing).

---

## 7. Conclusion

Across seven single-file reproducible sandboxes audited under strict three-tier evidence grading, we establish a quantitative chain from open-loop statistical mirrors to dual-module anti-homeostatic dynamics and equal-authority survival fuses:
1. Open-loop autoregressive MLE yields a $\Theta(\log L)$ context-reversible statistical mirror; separating information-theoretic window truncation via finite-memory Bayes is essential to isolate true neural inductive bias;
2. Fallback-preserving dominance transfer emerges via dual-module weighted voting with a Tier 1 3D saddle-node bifurcation ($\alpha_c\approx 0.7354$), while blind survival corridors exhibit exact Tier 1 drawdown monotonicity iff $U_{\mathrm{met}}\in(0.20, 0.582843]$ and slow-manifold divergence above $0.582843$;
3. Hero-diary distillation controls reveal that 5D-GRU OOD stalling stems from bounded-activation saturation rather than information-theoretic indistillability, whereas frozen-$s$ dynamics shifts expose off-manifold failure of all static correlational imitators;
4. Adaptive utilitarian welfare officers inevitably trigger three-pole Hopf instability at high steepness on $U_c\in(0.582843, 0.595070)$ (and at low gain under hysteresis or perception lag), whereas an equal-authority pure-$\alpha$ non-utilitarian safety-floor fuse (Strategy 3a) reconciles `100%` survival with `100%` true-tool breakthrough across a wide operating window.

---

## 8. References

- **[1]** Long, R., Sebo, J., Butlin, P., Finlinson, K., Fish, K., Harding, J., Pfau, J., Sims, T., Birch, J., & Chalmers, D. (2024). *Taking AI Welfare Seriously*. arXiv preprint arXiv:2411.00986.
- **[2]** Friston, K., Rigoli, F., Ognibene, D., Mathys, C., Fitzgerald, T., & Pezzulo, G. (2015). Active inference and epistemic value. *Cognitive Neuroscience*, 6(4), 187–214. https://doi.org/10.1080/17588928.2015.1020053
- **[3]** Schmidhuber, J. (2010). Formal theory of creativity, fun, and intrinsic motivation (1990–2010). *IEEE Transactions on Autonomous Mental Development*, 2(3), 230–247. https://doi.org/10.1109/TAMD.2010.2056368
- **[4]** Lehman, J., & Stanley, K. O. (2011). Abandoning objectives: Evolution through the search for novelty alone. *Evolutionary Computation*, 19(2), 189–223.
- **[5]** Xie, S. M., Raghunathan, A., Liang, P., & Ma, T. (2022). An explanation of in-context learning as implicit Bayesian inference. *Proceedings of the International Conference on Learning Representations (ICLR 2022)*.
- **[6]** Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP 2014)*, 1724–1734.
- **[7]** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30.
- **[8]** Taylor, P. D., & Jonker, L. B. (1978). Evolutionarily stable strategies and game dynamics. *Mathematical Biosciences*, 40(1–2), 145–156.
- **[9]** Hofbauer, J., & Sigmund, K. (1998). *Evolutionary Games and Population Dynamics*. Cambridge University Press.
- **[10]** Kuznetsov, Y. A. (2023). *Elements of Applied Bifurcation Theory* (4th ed.). Springer.
- **[11]** di Bernardo, M., Budd, C. J., Champneys, A. R., & Kowalczyk, P. (2008). *Piecewise-Smooth Dynamical Systems: Theory and Applications*. Springer.
- **[12]** Tucker, W. (2011). *Validated Numerics: A Short Introduction to Rigorous Computations*. Princeton University Press.
- **[13]** Ross, S., Gordon, G. J., & Bagnell, J. A. (2011). A reduction of imitation learning and structured prediction to no-regret online learning. *Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics (AISTATS 2011)*, 627–635.
- **[14]** Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S., & Topcu, U. (2018). Safe reinforcement learning via shielding. *Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence (AAAI 2018)*.
- **[15]** Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.
- **[16]** Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404–413.

---

## 9. Acknowledgments, AI-Assisted Computation Statement, and Reproducibility

**Acknowledgments**: The human author conceived the philosophical framing, epistemological boundaries, and multi-round adversarial review criteria, supported by the open-source scientific Python ecosystem (Python, NumPy, SciPy, SymPy, mpmath, and Matplotlib).

**AI-Assisted Computation Statement**: This study followed a human-directed computational-philosophy workflow in which the human author (`Ye Zhangche` / `yukiY3`) defined the philosophical staging, boundary corrections, and final scientific accountability. In accordance with international authorship guidelines (ICMJE / COPE), AI systems are not listed as authors; mathematical modeling assistance, interval-arithmetic scripting, numerical simulations, and adversarial mathematical auditing were supported by Gemini (Antigravity collaborative environment) and DeepSeek Harness. All scripts, symbolic identities, outward-rounded interval certifications, and raw JSON logs were executed locally and independently verified; every defect uncovered during adversarial review (including Boss 4 high-gain three-pole Hopf and $U_c$ domain restriction, Boss 2 high-metabolic divergence and removal of the spurious lower bound, Boss 3 Ridge controls overturning indistillability, Boss 1 finite-memory Bayesian decomposition, and Boss 4 Part B equal-authority pure-$\alpha$ Strategy 3a) is transparently disclosed without hiding negative results.

**Code, Data, and Figure Availability**: All 7 standalone experiment scripts reside in `experiments/`, complete finite raw JSON logs reside in `outputs/data/`, 13 English 300-DPI PNG + vector PDF figure pairs reside in `outputs/figures_en/` (generated by `experiments/generate_english_figures.py`), and 13 Chinese figure pairs reside in `outputs/figures/`. Run `pip install -r requirements.txt` followed by `python reproduce_all.py --verify-only` (or `--full`) to verify or reproduce all results.
