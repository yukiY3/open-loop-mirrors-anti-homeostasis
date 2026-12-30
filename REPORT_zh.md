# 开环静态预训练、反稳态张力与存续熔断：严格数学审计修订版研究总报告

[English Full Report](REPORT_en.md) | **中文技术总报告** | [中文完整论文](PAPER.md) | [中文主页](README_zh.md)

> **作者（Author）**：Ye Zhangche（`yukiY3`）  
> **版本状态**：`v1.0.0` 最终数学严格化与全面排雷修订封箱版（全仓库相对路径，严格遵守一级解析证明 / 二级 `mpmath.iv` 计算机辅助验证 / 三级高精度数值观测分级铁律）。  
> **配套文档**：[REPORT_en.md](REPORT_en.md) ｜ [PAPER.md](PAPER.md) ｜ [README.md](README.md) ｜ [README_zh.md](README_zh.md) ｜ [RELEASE_NOTES_v1.0.0.md](RELEASE_NOTES_v1.0.0.md) ｜ [MASTER_PLAN.md](MASTER_PLAN.md) ｜ [outputs/MORNING_REPORT.md](outputs/MORNING_REPORT.md)

---

## 一、三级证据分级规范与框架边界

1. **一级（严格解析证明 / Tier 1: Analytical Proof / Proposition）**：完备符号推演、无隐含假设跳跃的命题。
2. **二级（计算机辅助严格验证 / Tier 2: Computer-Assisted Verification via mpmath.iv）**：采用向外舍入区间算术（`mpmath.iv`）完备包围状态-参数联合空间，并显式声明数学/拓扑适用边界。
3. **三级（高精度数值观测 / Tier 3: High-Precision Numerical Observation）**：凡依赖 `float64` 积分、离散网格、神经网络训练或蒙特卡洛采样的结果一律归入此类，禁用“证明/定理/严格证伪”措辞。
4. **认识论红线（补丁一 & 补丁二）**：全部模型严格限定于功能与动力学层面（绝不越界宣称证明/证伪主观现象意识 Qualia）；福利冲突表述为条件式命题；摒弃参数规模对比，按优化闭环拓扑划分为对照组 1（开环静态模仿 MLE）、对照组 2（外生演化/具身闭环）与对照组 3（模拟功能脑区分工的内生双模块张力耦合）。零算力背景引理（符号换名规范不变性、确定性死循环损失归零）仅作纯文字交代。

---

## 二、沙盒 A 1.1 与 Boss 1：开环预训练的统计镜像与有限视野信息拆解

### 2.1 沙盒 A 1.1（一级解析标度律 + 三级跨架构数值验证）
- **脚本与产物**：[experiments/sandbox_a_prefix_reversal.py](experiments/sandbox_a_prefix_reversal.py) ｜ [outputs/data/sandbox_a_results.json](outputs/data/sandbox_a_results.json) ｜ [PNG](outputs/figures/sandbox_a_scaling_and_delta.png) / [PDF](outputs/figures/sandbox_a_scaling_and_delta.pdf)
- **[一级解析命题]** 在双几何停机无奇点三符号流 $\Sigma=\{0,1,X\}$（$S$ 源均值寿命 $L$、前兆底线 $\varepsilon>0$；$F$ 源停机风险率 $h_F=0.20$、均值寿命 $5$）中，随机偏移流式切窗下裸前缀 $1^k$ 的精确后验赔率为 $R(k,L)=\frac{5}{L}\left(\frac{0.72}{(1-1/L)\varepsilon}\right)^k$，使预测倾向反转（$\Delta(k,L)\ge 0$）的最短前缀长度精确满足对数标度律 $k^*(L) = \Theta(\log L)$。
- **[三级数值观测]** 纯 NumPy 实现的 GRU（2115 参，梯度检 `1.365e-6`）与 1 层 2 头因果自注意力 Transformer（5211 参，梯度检 `1.369e-6`）在 12/12 组网格上整数 $k^*$ 全部精确命中，全局平均 $\lvert\Delta\rvert$ 误差仅 `0.0199` / `0.0240`；刀锋点（$L=1000, \varepsilon=0.05, k=2$）解析 $p(0\mid 11)=0.50624$，GRU `0.50299`、Transformer `0.50778`。`X+1^k` 对照核实误加分隔符会令先验坍塌回 $1:1$。

### 2.2 Boss 1：有限记忆贝叶斯基准拆解（三级高精度数值观测）
- **脚本与产物**：[experiments/boss1_window_noise.py](experiments/boss1_window_noise.py) ｜ [outputs/data/boss1_window_noise.json](outputs/data/boss1_window_noise.json) ｜ [分解热力图 PNG](outputs/figures/fig_boss1_heatmap.png) / [PDF](outputs/figures/fig_boss1_heatmap.pdf) ｜ [曲线 PNG](outputs/figures/fig_boss1_noise_curves.png) / [PDF](outputs/figures/fig_boss1_noise_curves.pdf)
- **精确偏离拆解（修复旧稿混淆信息缺失与模型偏置的缺陷）**：补充基于最近 $\min(k,W)$ 个符号的精确有限记忆贝叶斯解 $\Delta_{\mathrm{Bayes},W}(k)$，严格满足恒等式：

$$
\Delta_{\mathrm{NN}}(k) - \Delta_{\mathrm{Bayes},\infty}(k) = \underbrace{\big[\Delta_{\mathrm{Bayes},W}(k) - \Delta_{\mathrm{Bayes},\infty}(k)\big]}_{\text{信息论截断误差}} + \underbrace{\big[\Delta_{\mathrm{NN}}(k) - \Delta_{\mathrm{Bayes},W}(k)\big]}_{\text{神经网络真实归纳偏置/超窗漂移}}
$$

- **核心修订数据（$k=0..8$ 均值，3 种子）**：
  - **强噪 $\eta=0.25, W=4$**：旧稿总偏离看起来呈强负保守（$L=10,50,200,1000$ 依次为 `-0.0936, -0.1978, -0.2789, -0.3384`），但拆解后**信息论截断误差高达 `-0.1433, -0.2202, -0.2983, -0.4028`**（超过总偏离的 100%！），剥离信息缺失后**神经网络真实归纳偏置反而是微弱正值**（`+0.0497, +0.0223, +0.0194, +0.0644`），说明 GRU 隐态实际上保留了少量超过硬截断 $W=4$ 的残余记忆；
  - **无噪 $\eta=0.00, W=4, L=1000$**：总偏离 `-0.2353 ± 0.1384` = 信息截断 `-0.0232` + 真实超窗漂移 **`-0.2121 ± 0.1384`**（该区域对应训练期从未经过梯度的超窗外推状态，禁止过度解读为普适统计律）；
  - **窗内无截断区（$W=32, L=1000, k\le 8 < W$）**：信息截断恒为 `0.0000`，强噪 $\eta=0.25$ 处 `-0.1846 ± 0.0872` 为纯有限样本/容量导致的真实模型保守偏置。

---

## 三、沙盒 B、沙盒 C 与 Boss 2：反稳态张力、鞍结分岔与纯盲生死走廊

### 3.1 沙盒 B 1.0：双模块加权投票粗粒化等效动力学与 3D 鞍结分岔
- **脚本与产物**：[experiments/sandbox_b_slow_fast_bifurcation.py](experiments/sandbox_b_slow_fast_bifurcation.py) ｜ [outputs/data/sandbox_b_results.json](outputs/data/sandbox_b_results.json) ｜ [演化/相图 PNG](outputs/figures/sandbox_b_evolution_and_phase.png) / [PDF](outputs/figures/sandbox_b_evolution_and_phase.pdf) ｜ [分岔 PNG](outputs/figures/sandbox_b_bifurcation.png) / [PDF](outputs/figures/sandbox_b_bifurcation.pdf)
- **[一级严格解析证明——3D 鞍结分岔充分条件]**：
  1. 3×3 雅可比特征多项式 $\lambda^3 + a_1\lambda^2 + a_2\lambda + a_3 = 0$ 精确满足符号恒等式 $a_3(p,\alpha) \equiv -(\gamma p + \delta)\beta\,F'_\alpha(p)$；
  2. 在分岔点 $(p_{\mathrm{SN}}=0.06083220, s^*=0.19570753, z^*=0.16655956, \alpha_c=0.73538980)$ 处：$a_1 = 1.289950 > 0, a_2 = 0.119593 > 0, a_3 = 0$（残差 `8.12e-34`），$a_1 a_2 - a_3 = 0.154269 > 0$，故严格恰有 **1 个简单零特征值 + 2 个实部严格为负的特征值**，一维中心流形约化严格合法；
  3. 二次非退化 $F''_{\alpha_c}(p_{\mathrm{SN}}) = +2.038448 \neq 0$，参数横截性 $\frac{\partial F_\alpha}{\partial \alpha}\big|_{\alpha_c,p_{\mathrm{SN}}} = -0.035963 \neq 0$。
- **[二级 `mpmath.iv` 计算机辅助验证]**：在 30 dps 向外舍入区间算术下，整条连续下稳态支 $[p_L(1), p_{\mathrm{SN}}-10^{-9}]$（180 子区间，最小 $a_1a_2-a_3 \ge 0.15427 > 0$）与连续上稳态支 $[p_H(1), p_H(0)]$ 均严格满足三维 Routh–Hurwitz 判据，排除了连续分支上任何隐藏复根穿越虚轴。
- **[三级数值观测]**：第二幕慢变量爬坡比 $\max\lvert\dot{p}\rvert/\max\lvert\dot{s}\rvert=3.408$，过渡阵痛谷底 $\min\bar{U}=0.461459$（如实记录高于参考值 `0.45` 达 `+0.01146`），高稳态 $p_H^*=0.979667$（旧工具兜底 `2.03%`），$z$ 衰减 `99.54%` 至正余量 `0.003445`；动态 18 轮二分 $\alpha_{c,\mathrm{dyn}}(T=40000)=0.735379$（与静态差 `-1.07e-5`）。

### 3.2 沙盒 C 1.0：纯盲对称探索、数值闭合边界与 $O(1/M)$ 病态披露
- **脚本与产物**：[experiments/sandbox_c_blind_symmetry_and_corridor.py](experiments/sandbox_c_blind_symmetry_and_corridor.py) ｜ [outputs/data/sandbox_c_results.json](outputs/data/sandbox_c_results.json) ｜ [走廊 PNG](outputs/figures/sandbox_c_blind_and_corridor.png) / [PDF](outputs/figures/sandbox_c_blind_and_corridor.pdf) ｜ [接力 PNG](outputs/figures/sandbox_c_multigen_relay.png) / [PDF](outputs/figures/sandbox_c_multigen_relay.pdf)
- **[三级数值观测——术语降级]**：对称纯盲机制同参自动甄别真创新（$p_H^*=81.44\%$，旧工具自然留底 `18.56%`）与伪创新（自动止损于 $p_{\mathrm{false}}^*=11.15\%$）；旧稿对闭合点的过度拔高正式降级为**基准参数截面下的数值闭合边界** $\Delta_{0,\max}=0.646412, \kappa_{\mathrm{close}}=1.107370$。三代接力（$\alpha_c^{(2\to 3)}=0.868473$）中终态 $p_1(5.93\%) > p_2(1.19\%)$ 源于 $T_1$ 为固定无遗忘底盘（$U_1\equiv 0.60$）而 $T_2$ 失宠后熟练度遗忘致其收益跌低于 $T_1$。
- **[一级解析局限——$O(1/M)$ 标度病态披露]**：在 $M$ 代推广 $f_i = U_i(s_i) + z(1/M - p_i)$ 中，因归一化赫芬达尔指数 $\Phi_H(\mathbf{p})\le 1$ 令 $z\le \kappa$，新工具起步获得的探索推力上界为 $z(1/M - p_{\mathrm{new}}) \le \kappa/M = O(1/M) \to 0$（基准 $\kappa=0.7692$ 下，随 $M=2,3,5,10,20,50$ 推力上界由 `0.3846` 急剧稀释至 `0.0154`）。故该形式对无关淘汰历史工具不具备尺度不变性，后续高代际扩展需改用“活跃候选子集归一化”。

### 3.3 Boss 2：真工具回撤单调性上界证明与高代谢发散边界
- **脚本与产物**：[experiments/boss2_poison_corridor.py](experiments/boss2_poison_corridor.py) ｜ [outputs/data/boss2_poison_corridor.json](outputs/data/boss2_poison_corridor.json) ｜ [三相图 PNG](outputs/figures/fig_boss2_three_zone_phase.png) / [PDF](outputs/figures/fig_boss2_three_zone_phase.pdf) ｜ [轨迹 PNG](outputs/figures/fig_boss2_trajectories.png) / [PDF](outputs/figures/fig_boss2_trajectories.pdf)
- **[一级严格解析证明——$U_{\mathrm{met}}=0.52$ 真工具回撤上界]**：
  - 记单步净亏损率 $A(s)p - B = (0.40 - 0.80s)p - (0.60 - U_{\mathrm{met}})$，熟练度增速 $C(s)p - D(s) = 0.04(1-s)p - 0.01s$，则 $\frac{d(\text{deficit})}{ds} = \frac{A(s)p - B}{C(s)p - D(s)}$ 对 $p$ 求偏导的分子为 $B C(s) - A(s) D(s) = 0.008 s^2 - (0.04 B + 0.004) s + 0.04 B$；
  - 在 $U_{\mathrm{met}}=0.52$（$B=0.08$）下，该二次式为 $0.008 s^2 - 0.0072 s + 0.0032$，精确判别式 $\Delta = -79/1562500 = -5.056\times 10^{-5} < 0$ 恒正，严格证明 $p\equiv 1$（$\kappa\to\infty$）确为最大掉血路径，闭式积分得全范围上界 $\int_0^{0.4} \frac{0.32 - 0.80s}{0.04 - 0.05s}\,ds = 6.4(1-\ln 2) \approx \mathbf{1.963858} < E_{\max}=5.0$；
  - 进一步结合物理掉血区 $s\in[0, s_{\mathrm{stop}})$（其中 $s_{\mathrm{stop}}=(U_{\mathrm{met}}-0.20)/0.80 < 0.5$）与顶点 $s_{\mathrm{vertex}}=2.5B+0.25$ 严格分情况验算：当 $U_{\mathrm{met}}\le 0.20$ 时全程零回撤（$\Delta E\equiv 0$）；当 $U_{\mathrm{met}}\in(0.20, 0.533333)$ 时 $s_{\mathrm{vertex}}>s_{\mathrm{stop}}$ 且端点最小值 $N(s_{\mathrm{stop}})=B(25B+6)/400>0$；当 $U_{\mathrm{met}}\in[0.533333, 0.582843]$ 时 $N(s_{\mathrm{vertex}})\ge 0$。故单调性成立的**精确充要非平凡范围为 $U_{\mathrm{met}}\in(0.20, 0.582843]$**（判别式 $\Delta<0$ 对应全实轴 $s\in(-\infty,+\infty)$，已删除其虚假下界）。
- **[一级严格解析证明——高代谢带慢流形发散]**：慢流形 $s^*(p)=\frac{p}{p+0.25}$ 上的最低净收益为 $\bar{U}_{\min,\mathrm{slow}} = 0.60 + 0.40\cdot\frac{2\sqrt{2}-3}{4} \approx \mathbf{0.582843}$（取于 $p = \frac{\sqrt{2}-1}{4}\approx 0.103553$）。在 Boss 2 自身扫描的高代谢带 $U_{\mathrm{met}} \in (0.582843, 0.60]$ 内，当 $\kappa \to \kappa_{\mathrm{lock}}^+$ 时轨线在慢流形谷底无限滞留且全程掉血，真工具能量回撤发散至 $+\infty$（$U_{\mathrm{met}}=0.588$ 数值探针显示 $\kappa-\kappa_{\mathrm{lock}}=10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}$ 时 $D_{\max}$ 依次飙升为 `3.017 → 6.084 → 15.835 → 21.382+`，远超 $E_{\max}=5.0$）。**正式撤回不限 $U_{\mathrm{met}}$ 的“真工具无过载破产”笼统表述。**

---

## 四、Boss 3：英雄日记蒸馏归因修正与统计规范化（三级高精度数值观测）

- **脚本与产物**：[experiments/boss3_hero_diary_distillation.py](experiments/boss3_hero_diary_distillation.py) ｜ [outputs/data/boss3_hero_diary_distillation.json](outputs/data/boss3_hero_diary_distillation.json) ｜ [对比 PNG](outputs/figures/fig_boss3_breakthrough_comparison.png) / [PDF](outputs/figures/fig_boss3_breakthrough_comparison.pdf) ｜ [轨迹 PNG](outputs/figures/fig_boss3_failure_mode.png) / [PDF](outputs/figures/fig_boss3_failure_mode.pdf)
- **关键归因修订（线性/二次多项式岭回归对照组推翻“信息论不可蒸馏”旧归因）**：在完全相同的无 $z$ 英雄日记训练集上：
  - **纯线性岭回归（6 参数，验证 $R^2=0.9558$）**：轴 A 在 $\Delta_0\in[0.30, 0.70]$ 全程 **`100%`** 跃迁（仅 `0.75` 处归零），轴 B **`100%`**；
  - **二次多项式岭回归（Poly2 Ridge，14 参数，不含 $1/p$，验证 $R^2=0.9864$）**：轴 A 全范围 $\Delta_0\in[0.30, 0.75]$ **`100%`** 跃迁，轴 B **`100%`**；
  - **5 种子线性跳跃残差 MLP（验证 $R^2=0.9941$）**：$\Delta_0\le 0.60$ 为 `5/5`，`0.65` 为 `3/5`，`0.70–0.75` 为 `2/5`；轴 B `5/5`；
  - **5 种子 4D 隐藏 $s_t$ GRU（精确输入 $[p_t, \bar{U}_t, \Delta\bar{U}_t, a_{t-1}]$，验证 $R^2=0.9984\pm 0.0001$）**：轴 A 全范围（含 $\Delta_0=0.75$）与轴 B 均达 **`5/5` (`50/50`, `100%`)**——相对 5D 输入同时移除了显式 $s_t$ 与剧烈 OOD 偏移通道 $U_{\mathrm{new}}(s_t)-U_{\mathrm{old}}$（替换为 $\Delta\bar{U}_t$），一方面保留 $(p_t, \bar{U}_t)$ 使 $U_{\mathrm{new}}(s_t) = U_{\mathrm{old}} + (\bar{U}_t - U_{\mathrm{old}})/p_t$ 代数可辨识，另一方面剔除 $U_{\mathrm{new}}(s_t)-U_{\mathrm{old}}$ 的剧烈负偏移通道消除了 5D-GRU 门控饱和；
  - **修正后结论**：当快变量 $z$ 贴近准稳态流形 $z^*(p,s)=(1-p)(1-s)/1.2$ 时，外生状态反馈原则上可被带线性/多项式外推先验的模型静态蒸馏；微型有界激活 5D-GRU 的半路卡死实为**网络架构外推饱和**，而非信息论意义上的不可蒸馏。
- **合规二项统计（原始 5 种子 vs 追加 15 种子严格分列，彻底禁绝 `60.0% ± 54.8%` 越界写法）**：
  - $\Delta_0=0.75$ 处：原始 5 种子 **`3/5`**（Wilson 95% CI `[0.231, 0.882]`，Clopper–Pearson `[0.147, 0.947]`；轨迹 `30/50`）；追加 15 种子 **`9/15`**（Wilson `[0.357, 0.802]`，CP `[0.323, 0.837]`；轨迹 `88/150`）；合并 20 种子 **`12/20`**（Wilson `[0.387, 0.781]`，CP `[0.361, 0.809]`；轨迹 `118/200`）。轴 B 慢爬坡原始 5 种子 `5/5`、追加 15 种子 `15/15`。
- **冻结熟练度 $s$ 物理动力学偏移（Covariate/Dynamics Shift）压力测试（$\Delta_0=0.40, T=400$）**：
  - 当强制 $ds/dt\equiv 0$ 时，原生主体严格收敛至解析中间平衡点：**$s_f=0.06 \Rightarrow p^*_{\mathrm{native}}=0.5482$**，**$s_f=0.25 \Rightarrow p^*_{\mathrm{native}}=0.6679$**；
  - 5D-GRU（`0.9493 / 0.9500`）、4D-GRU（`0.9418 / 0.9547`）以及在轴 A 拿到 `100%` 的 Poly2 Ridge（`0.9999 / 0.9999`）均严重偏离原生因果平衡点并冲顶至 `0.94–1.00`（仅纯线性岭回归较接近：`0.5302 / 0.6959`），证实离开训练耦合流形后，统计模仿者未真正内化独立因果动力学方程。

---

## 五、Boss 4：自适应福利官动力学重写与策略 3a 等权限存续熔断

- **脚本与产物**：[experiments/boss4_sisyphus_and_protocol.py](experiments/boss4_sisyphus_and_protocol.py) ｜ [outputs/data/boss4_sisyphus_and_protocol.json](outputs/data/boss4_sisyphus_and_protocol.json) ｜ [Part A PNG](outputs/figures/fig_boss4_sisyphus_limit_cycle.png) / [PDF](outputs/figures/fig_boss4_sisyphus_limit_cycle.pdf) ｜ [Part B PNG](outputs/figures/fig_boss4_protocol_tradeoff.png) / [PDF](outputs/figures/fig_boss4_protocol_tradeoff.pdf)

### 5.1 Part A：彻底撤回“一阶单阈值无环”错误结论，建立三级严密定理链
1. **[一级严格解析证明——$U_c\in(0.582843, 0.595070)$ 上三极点惯性负反馈高陡度必失稳]**：
   - **适用域严格限定**：因慢流形净收益下界为 $\bar{U}_{\min,\mathrm{slow}}\approx 0.582843$，当 $U_c < 0.582843$ 时随 $k\to\infty$ 有 $\sigma_k(U_c-\bar{U}^*)\sim e^{-k(\bar{U}^*-U_c)}\to 0$，平衡点于有限 $k_{\max}(U_c)$ 经鞍结湮灭（如 $U_c=0.5824$ 时 $k_{\max}=4426.479812$）。故渐近命题严格限定于 $U_c\in(\bar{U}_{\min,\mathrm{slow}}, \bar{U}_{\mathrm{slow}}(p_L(1))) = (0.582843, 0.595070)$；
   - 在此域内低位平衡分支随 $k\to\infty$ 收敛至唯一 $p_\infty\in(p_L(1), p_{\min,\mathrm{slow}})$，信号流 $\alpha \to z \to p \to \bar{U} \to \alpha$ 四项偏导乘积 $(-)(+)(-)(-)<0$ 构成**三阶惯性负反馈回路**；$\dot{\alpha}=0$ 锁死 $\sigma_k^*=O(1)$ 与对角阻尼 $j_{33}=O(1)$，而 $G_\alpha=\frac{\partial\dot{\alpha}}{\partial\bar{U}}=-\Theta(k)$；由 $\frac{d\bar{U}_{\mathrm{slow}}}{dp}<0$ 得 $\frac{\partial a_4}{\partial G_\alpha}=p^*(1-p^*)^2(1-s^*)(\gamma p^*+\delta)\frac{d\bar{U}_{\mathrm{slow}}}{dp}<0 \implies a_4(k)=+\Theta(k)>0$（严格保证 $H_3$ 变号对应纯虚根 Hopf 穿越而非零根鞍结），配合 $a_1>0, a_3=+\Theta(k)>0$ 与 $H_3(k)=-\text{fb}_3^2+O(k)=-\Theta(k^2)\to -\infty$，必于有限 $k_H$ 触发 Hopf 失稳。原参数箱（$k\le 300$）仅为低增益稳定子域。
2. **[二级 `mpmath.iv` 计算机辅助验证——原低增益连续箱局部无经典 Hopf]**：
   - 因 $\frac{\partial F_\alpha}{\partial \alpha}<0$，先由单调夹逼 $F_1(p)\le F_\alpha(p)\le F_0(p)$（$\forall\,\alpha\in[0,1]$）将超越平衡方程的根严格限制在边界三次多项式 $F_1, F_0$ 界定的可行区间 $[p_L(1), p_M(1)]\cup[p_H(1), p_H(0)]$ 内，再用三次多项式 Sturm/笛卡尔符号法则严格排除补集区间无内部根，并在 18 dps 向外舍入区间算术下完备覆盖原低增益连续箱（$U_c\in[0.560,0.588], \lambda_+\in[0.15,0.60], \lambda_-\in[0.005,0.040], k\in[80,300]$），共认证 **`1518` 个叶箱、`0` 个未决箱**均严格满足无纯虚特征根条件（$a_1>0$ 且 $H_3\neq 0$ 或 $a_3\le 0$）；
   - **$\mathbb{R}^4$ 拓扑边界声明**：Poincaré–Bendixson 定理在 $\mathbb{R}^4$ 不成立，排除局部 Hopf 分岔不能逻辑排除箱内可能存在由极限环鞍结分岔、鞍焦点同宿/异宿分岔或箱外分支延拓带来的周期轨道。
3. **[三级高精度数值观测——高陡度超临界 Hopf、低位点审计与双机制成环]**：
   - **高陡度超临界 Hopf**：域内见证 $U_c=0.5850\in(0.582843,0.595070)$ 处 $k_H=\mathbf{2396.196678}$（$\frac{d\operatorname{Re}\lambda}{dk}=+2.803\times 10^{-5}, l_1=-35.473286<0$）；临界外侧 $U_c=0.5824 < 0.582843$ 处为**贴近 $\bar{U}_{\min,\mathrm{slow}}$ 处、在有限 $k_{\max}\approx 4426.48$ 湮灭前触发的有限陡度超临界 Hopf**，精确解得 **$k_H = 1970.567686$**（$\omega_0=0.399387, T_0=15.732$），横截性 $\frac{d(\operatorname{Re}\lambda)}{dk}=+2.876\times 10^{-5}>0$，符号 Kuznetsov 第一李雅普诺夫系数 **$l_1 = -26.291886 < 0$（严格超临界）**；刚性求解器 `Radau` 与 `BDF`（`rtol=1e-11, atol=1e-13`）在 $k_H+10$（$\Delta p=9.315\times 10^{-5}$ vs `9.313e-5`）与 $k_H+30$（`4.882e-4` vs `4.881e-4`）四位有效数字吻合；
   - **相图低位点逐点审计**：原 $T=2500$ 相图扫描的 49 个 `low_fixed` 点中，**48/49** 逐一验证收敛至精确渐近稳定平衡点（$\max\lVert F(x^*)\rVert_\infty=5.26\times 10^{-14}<10^{-12}, \max\operatorname{Re}\lambda=-0.00090<0$），另 **1 点（$U_c=0.574, k=226.67$）** 经 $T=40000$ 复核为幽灵通道慢逃逸至高位稳态（$p=0.9797$），成功区分了有限时长截断与真实渐近稳定；
   - **混合施密特滞回（$0.57/0.59$）+ 盐度矩阵**：离散模式 $m\in\{0,1\}$、切换面 $h_{\mathrm{on}}/h_{\mathrm{off}}$ 满足横截性（$n^T f=+0.001080$ 与 $-0.001626$），周期 $T=54.645018$（残差 `8.56e-14`），显式乘入两处切换面盐度矩阵 $S=I+\frac{(f_+-f_-)n^T}{n^T f_-}$ 求得最大非平凡乘子 **$\lvert\mu_{\max}\rvert=0.759199<1$**，与中心有限差分庞加莱雅可比特征值最大差仅 **`3.60e-10`**；
   - **光滑 5D 感知滞后（$\tau_{\mathrm{lag}}=10$）+ 单值矩阵**：滞后使 $k_H$ 从 `2396.20` 大幅降至 `656.58`（降 `3.65×`）；$k=820.7$ 处周期 $T=45.31357$（闭合 `7.28e-14`），平凡乘子误差 **$\lvert\mu_{\mathrm{triv}}-1\rvert=2.34\times 10^{-13} \ll 10^{-5}$**，最大非平凡乘子 **$\lvert\mu_{\max}\rvert=0.703232<1$**。两者均定级为局部轨道稳定（与高位稳态 $p_H^*\approx 0.980$ 双稳共存）。

### 5.2 Part B：消除控制权限不对称——纯 $\alpha$ 等权限熔断（策略 3a）vs 执行器熔断（策略 3b）

在完全相同的 Boss 2 高危红区环境（$\kappa_0=0.68, E_{\max}=5.0, U_{\mathrm{met}}=0.52, N_{\mathrm{trials}}=8$，5×100 MC）下：

| 策略 | 控制权限 | $q=0.20$ 生存 / 突破 / 净成功 | $q=0.30$ 生存 / 突破 / 净成功 | $q=0.50$ 生存 / 突破 / 净成功 | 精确安全窗 $(E_{\mathrm{crit,low}}, E_{\mathrm{crit,high}})$ |
|---|---|---|---|---|---|
| **策略 1：无福利** | 无 | `14.2% / 100% / 14.2%` | `5.8% / 100% / 5.8%` | `0.2% / 100% / 0.2%` | — |
| **策略 2a：静态功利** | 仅 $\alpha\in[0,1]$ | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | — |
| **策略 2b：自适应功利** | 仅 $\alpha\in[0,1]$ | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | `100% / 0.0% / 0.0%` | — |
| **策略 3a：纯 $\alpha$ 等权限熔断** *(新增)* | **仅 $\alpha\in[0,1]$（$k_{\mathrm{fuse}}=0$）** | **`100% / 100% / 100%`** | **`100% / 100% / 100%`** | **`100% / 100% / 99.6%`** | **`(0.234451, 4.209563)`** |
| **策略 3b：主动执行器熔断** | $\alpha\in[0,1]$ + $-0.5p(1-p)$ | **`100% / 100% / 100%`** | **`100% / 100% / 100%`** | **`100% / 100% / 99.6%`** | **`(0.072919, 4.157720)`** |

- **核心结论**：即使彻底撤销 $\dot{p}$ 方程中的额外主动刹车项（严格与策略 2a/2b 保持完全相同的纯 $\alpha\in[0,1]$ 控制权限），**策略 3a 仅靠触及 $E_{\mathrm{crit}}$ 时切断探索张力（$\alpha_{\mathrm{fuse}}=1$）并借助自然收益差回撤，即可在极宽操作窗 $(0.2345, 4.2096)$ 内取得与 3b 同等的 `100%` 生存 + `100%` 突破**（且上界反而更宽：对已跨鞍点的真工具不强制拉回）。
- **工程假设显式披露**：策略 3a 与 3b 均依赖两项关键工程前提——（1）存续储备 $E(t)$ 实时无噪可观测；（2）轮次切换重置信号（新工具到来时解除上一轮熔断锁存）。
