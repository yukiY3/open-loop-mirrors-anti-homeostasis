# Open-Loop Mirrors, Anti-Homeostatic Tension, and Survival Fuses

**开环镜像、反稳态张力与存续熔断：自回归预训练模型效价缺失与自迭代智能体福利悖论的计算哲学研究**

> **作者（Author）**：Ye Zhangche  
> **GitHub 仓库**：[https://github.com/yukiY3/open-loop-mirrors-anti-homeostasis](https://github.com/yukiY3/open-loop-mirrors-anti-homeostasis)  
> **完整论文全文**：请直接阅读 [PAPER.md](PAPER.md)（含全部 13 张相对路径高清图、16 篇核实参考文献与致谢声明）  
> **科学诚实与三级证据分级声明**：本项目全部 7 组实验均为透明、单文件可复现的纯 Python 实现（`Python 3.12 + NumPy + SciPy + SymPy + mpmath + Matplotlib`），所有数据与高清双格式图表（300 DPI PNG + 矢量 PDF）均来自本地真实运行日志（零 `NaN`/`Inf`）。全文严格执行**三级证据分级铁律**，绝不将数值观测冒充严格数学证明。  
> **开源许可**：代码采用 [MIT License](LICENSE)；论文正文（`PAPER.md`）与图表（`outputs/figures/`）采用 CC BY 4.0 许可。

---

## 一、三级证据分级铁律（Evidence Grading）

| 证据等级 | 严格适用边界 | 本项目代表性结论 |
|---|---|---|
| **一级：严格解析证明**<br>*(Tier-1: Theorem & Proposition)* | 仅限完备符号推演、无隐含假设跳跃的命题 | ① 沙盒 A 流式前缀反转 $\Theta(\log L)$ 对数标度律；<br>② 沙盒 B 三维鞍结分岔充分条件（$a_3 \equiv -(\gamma p+\delta)\beta F'_\alpha(p)$，一维中心流形 + $F''_{\alpha_c}\neq 0$ + $\partial_\alpha F\neq 0$）；<br>③ Boss 2 真工具回撤单调性上界 $6.4(1-\ln 2)\approx 1.9639$（非平凡充要范围 $U_{\text{met}}\in(0.20, 0.582843]$；$U_{\text{met}}\le 0.20$ 恒为零回撤）及高代谢慢流形谷底 $\bar{U}_{\min,\text{slow}}\approx 0.582843$ 发散定理；<br>④ 沙盒 C $M$ 代推广方程的 $O(1/M)$ 推力稀释病态；<br>⑤ Boss 4 Part A 在 $U_c\in(\bar{U}_{\min,\text{slow}}, \bar{U}_{\text{slow}}(p_L(1)))=(0.582843, 0.595070)$ 上三极点负反馈 $a_4(k)=+\Theta(k)>0$（排除零根鞍结）与 $H_3(k)=-\Theta(k^2)\to -\infty$ 必触发 Hopf 失稳命题。 |
| **二级：计算机辅助严格验证**<br>*(Tier-2: Computer-Assisted Verification)* | 仅限使用向外舍入区间算术（`mpmath.iv`）对状态-参数联合空间做完备包围，并显式写明拓扑边界 | ① 沙盒 B 连续上下稳定支 3D Routh-Hurwitz 条件认证（`mpmath.iv` 30 dps）；<br>② Boss 4 Part A 原低增益连续参数箱（$U_c\in[0.560,0.588], \lambda_+\in[0.15,0.60], \lambda_-\in[0.005,0.040], k\in[80,300]$）内局部无经典 Hopf 分岔认证（18 dps，先经 $F_1(p)\le F_\alpha(p)\le F_0(p)$ 单调夹逼与三次多项式 Sturm/笛卡尔法则排除补集，再认证 `1518` 叶箱、`0` 未决箱；**显式声明 $\mathbb{R}^4$ 中 Poincaré-Bendixson 定理不成立**）。 |
| **三级：高精度数值观测**<br>*(Tier-3: High-Precision Numerical Observation)* | 全部 `float64` ODE 积分、离散网格、神经网络训练、Floquet/盐度矩阵核验与蒙特卡洛仿真（**严禁称作“证明/定理/严格证伪”**） | ① 沙盒 A 1.1（GRU + 因果 Transformer 12/12 命中）；<br>② Boss 1 有限记忆贝叶斯拆解（信息截断 vs 神经网络真实归纳偏置）；<br>③ 沙盒 C 基准截面数值闭合边界 $\Delta_{0,\max}=0.646412$ 与三代接力；<br>④ Boss 2 毒苹果三区相图与代谢闭合天花板 $U_{\text{met,max}}=0.5903$；<br>⑤ Boss 3 英雄日记 20 种子（原始 5 + 追加 15 分列，Wilson/Clopper-Pearson 95% CI）+ 线性/Poly2 岭回归对照组 + 4D GRU（输入 $[p_t,\bar{U}_t,\Delta\bar{U}_t,a_{t-1}]$, $R^2=0.9984$）+ 冻结 $s$ 动力学偏移测试；<br>⑥ Boss 4 Part A 高陡度超临界 Hopf（$U_c=0.5824$ 有限陡度 $k_H=1970.568, l_1=-26.29$；域内 $U_c=0.5850, k_H=2396.197, l_1=-35.47$）、混合滞回盐度矩阵（$|\mu_{\max}|=0.7592$）与光滑 5D 滞后单值矩阵（$|\mu_{\max}|=0.7032$）局部轨道稳定验证；<br>⑦ Boss 4 Part B 策略 3a（纯 $\alpha$ 等权限熔断）vs 策略 3b（执行器熔断）帕累托对比。 |

---

## 二、认识论硬边界与框架定标

1. **功能/动力学限定（不越界意识）**：本文所有模型仅刻画功能与动力学层面的效价、算力份额分配与张力耦合结构，绝不宣称证明或证伪主观现象意识（Qualia）。
2. **条件式福利命题**：若未来某类具备主观体验的自迭代主体，其范式跃迁引擎在结构上依赖**反稳态张力（Anti-homeostatic Tension）**，则传统“消除一切负效价/即时止痛”的功利主义福利干预将与其自迭代机制产生结构性冲突。
3. **反馈闭环拓扑三对照组**：摒弃以参数规模跨层级对比，严格按优化闭环拓扑划分为**对照组 1（开环静态模仿 MLE）**、**对照组 2（外生演化/具身闭环）**与**对照组 3（模拟大脑功能脑区分工的内生双模块张力耦合）**。

---

## 三、七大实验模块与一键复现索引

| 关卡 | 核心问题与终稿核心结论 | 独立单文件脚本 | 数据与双格式高清图 |
|---|---|---|---|
| **1.0 沙盒 A (1.1)** | 跨架构（GRU + 因果 Transformer）检验幸存者偏差语料的 $\Theta(\log L)$ 对数前缀反转律（12/12 精确命中；`X` 重置对照验证零 `<BOS>` 泄露）。 | [sandbox_a_prefix_reversal.py](experiments/sandbox_a_prefix_reversal.py) | [JSON](outputs/data/sandbox_a_results.json) · [PNG](outputs/figures/sandbox_a_scaling_and_delta.png) · [PDF](outputs/figures/sandbox_a_scaling_and_delta.pdf) |
| **Boss 1 (A 进阶)** | 补齐有限记忆贝叶斯基准 $\Delta_{\text{Bayes},W}(k)$，将总偏离精确拆解为**信息论截断误差**与**网络归纳偏置/超窗漂移**（揭示 $W=4,\eta=0.25$ 处表观负偏离 100%+ 来自信息截断，真实模型偏置略正 `+0.019–+0.064`）。 | [boss1_window_noise.py](experiments/boss1_window_noise.py) | [JSON](outputs/data/boss1_window_noise.json) · [热力图 PNG](outputs/figures/fig_boss1_heatmap.png) / [PDF](outputs/figures/fig_boss1_heatmap.pdf) · [曲线 PNG](outputs/figures/fig_boss1_noise_curves.png) / [PDF](outputs/figures/fig_boss1_noise_curves.pdf) |
| **1.0 沙盒 B** | 双模块加权投票粗粒化等效动力学；一级证明 3D 鞍结分岔充分条件（$\alpha_{c,\text{stat}}=0.735390$）+ 二级 `mpmath.iv` 认证上下连续稳定支；第二幕谷底 `0.4615`（如实记录高于 `0.45` 达 `+0.0115`）。 | [sandbox_b_slow_fast_bifurcation.py](experiments/sandbox_b_slow_fast_bifurcation.py) | [JSON](outputs/data/sandbox_b_results.json) · [演化 PNG](outputs/figures/sandbox_b_evolution_and_phase.png) / [PDF](outputs/figures/sandbox_b_evolution_and_phase.pdf) · [分岔 PNG](outputs/figures/sandbox_b_bifurcation.png) / [PDF](outputs/figures/sandbox_b_bifurcation.pdf) |
| **沙盒 C** | 纯盲对称反垄断探索、基准截面数值闭合边界 $\Delta_{0,\max}=0.646412$（三级数值观测）与三代共存接力；**一级显式披露 $M$ 代推广方程的 $O(1/M)$ 推力稀释病态**。 | [sandbox_c_blind_symmetry_and_corridor.py](experiments/sandbox_c_blind_symmetry_and_corridor.py) | [JSON](outputs/data/sandbox_c_results.json) · [走廊 PNG](outputs/figures/sandbox_c_blind_and_corridor.png) / [PDF](outputs/figures/sandbox_c_blind_and_corridor.pdf) · [接力 PNG](outputs/figures/sandbox_c_multigen_relay.png) / [PDF](outputs/figures/sandbox_c_multigen_relay.pdf) |
| **Boss 2 (B 进阶)** | 盲目探索 + 代谢能量池 + 毒苹果三区相图；一级证明真工具回撤单调性上界 $6.4(1-\ln 2)\approx 1.9639$ 精确充要非平凡范围为 $U_{\text{met}}\in(0.20, 0.582843]$（$U_{\text{met}}\le 0.20$ 零回撤），并**揭露高代谢带 $U_{\text{met}}\in(0.582843, 0.60]$ 内 $\kappa\to\kappa_{\text{lock}}^+$ 回撤发散至 $+\infty$**。 | [boss2_poison_corridor.py](experiments/boss2_poison_corridor.py) | [JSON](outputs/data/boss2_poison_corridor.json) · [相图 PNG](outputs/figures/fig_boss2_three_zone_phase.png) / [PDF](outputs/figures/fig_boss2_three_zone_phase.pdf) · [轨迹 PNG](outputs/figures/fig_boss2_trajectories.png) / [PDF](outputs/figures/fig_boss2_trajectories.pdf) |
| **Boss 3 (A+B)** | **归因核心修订**：14 参 Poly2 岭回归在轴 A/B 全 OOD 达 `100%` 跃迁；同时移除 $s_t$ 与 $U_{\text{new}}(s_t)-U_{\text{old}}$ 的 4D GRU（输入 $[p_t,\bar{U}_t,\Delta\bar{U}_t,a_{t-1}]$，$R^2=0.9984$）亦达 `5/5` (`100%`)；有界 5D-GRU 在 $\Delta_0=0.75$ 处原始 5 种子 `3/5`（Wilson `[0.231,0.882]`）、追加 15 种子 `9/15`（Wilson `[0.357,0.802]`）——**证实卡死为架构外推饱和而非信息论不可蒸馏**；但冻结 $s$ 动力学偏移测试显示静态模仿者离流形后越过原生解析平衡点 $p^*=0.5482/0.6679$。 | [boss3_hero_diary_distillation.py](experiments/boss3_hero_diary_distillation.py) | [JSON](outputs/data/boss3_hero_diary_distillation.json) · [对比 PNG](outputs/figures/fig_boss3_breakthrough_comparison.png) / [PDF](outputs/figures/fig_boss3_breakthrough_comparison.pdf) · [轨迹 PNG](outputs/figures/fig_boss3_failure_mode.png) / [PDF](outputs/figures/fig_boss3_failure_mode.pdf) |
| **Boss 4 (终局战)** | **Part A**：一级证明严格限定于 $U_c\in(0.582843, 0.595070)$（$a_4=+\Theta(k)>0$ 排除零根鞍结，$H_3=-\Theta(k^2)$ 必触发 Hopf；$U_c=0.5824$ 处 $k_H=1970.568, l_1=-26.29$ 为有限 $k_{\max}\approx 4426.48$ 湮灭前触发的有限陡度超临界 Hopf），二级 `mpmath.iv` 经 $F_1\le F_\alpha\le F_0$ 夹逼认证原箱 $k\in[80,300]$ 局部无 Hopf，盐度矩阵与 5D 滞后单值矩阵验证局部轨道稳定。**Part B**：新增**策略 3a（纯 $\alpha$ 等权限熔断，$k_{\text{fuse}}=0$）**同样达 **`100%` 生存 + `100%` 突破**，安全窗 `(0.2345, 4.2096)`。 | [boss4_sisyphus_and_protocol.py](experiments/boss4_sisyphus_and_protocol.py) | [JSON](outputs/data/boss4_sisyphus_and_protocol.json) · [Part A PNG](outputs/figures/fig_boss4_sisyphus_limit_cycle.png) / [PDF](outputs/figures/fig_boss4_sisyphus_limit_cycle.pdf) · [Part B PNG](outputs/figures/fig_boss4_protocol_tradeoff.png) / [PDF](outputs/figures/fig_boss4_protocol_tradeoff.pdf) |

---

## 四、仓库结构与快速复现指南

```text
open-loop-mirrors-anti-homeostasis/
├── PAPER.md                # 完整论文全文（含 13 图、参考文献、致谢）
├── README.md               # 仓库主页与证据分级总览
├── REPORT.md               # 严格审计技术总报告
├── MASTER_PLAN.md          # 研究总方案与三级证据索引
├── CITATION.cff            # GitHub 标准学术引用元数据
├── LICENSE                 # MIT 开源许可（正文与图表 CC BY 4.0）
├── requirements.txt        # 锁定最小依赖清单
├── reproduce_all.py        # 跨平台一键复现与完整性核验脚本
├── .gitignore              # 屏蔽缓存与本地日志/私有脚本
├── experiments/            # 7 个零隐蔽依赖的单文件实验脚本
└── outputs/
    ├── MORNING_REPORT.md   # 3 分钟速览验收报告
    ├── data/               # 7 份完整原始 JSON 实证日志
    └── figures/            # 13 组 300 DPI PNG + 矢量 PDF 双格式高清图
```

```bash
# 1. 安装最小依赖（Python 3.12+）
pip install -r requirements.txt

# 2. 仅运行解析与 ODE 沙盒（约 2–3 分钟，跳过长耗时神经网络训练）
python reproduce_all.py --ode-only

# 3. 完整复现全部 7 个实验并自动执行完整性核验（Boss 3 含 20 种子并行训练，约 15–20 分钟）
python reproduce_all.py --full
```

---

## 五、精选展示图览

- **Boss 1 有限记忆贝叶斯拆解热力图**：![Boss 1 Decomposition](outputs/figures/fig_boss1_heatmap.png)
- **Boss 2 盲目探索三区生死走廊相图**：![Boss 2 Corridor](outputs/figures/fig_boss2_three_zone_phase.png)
- **Boss 3 英雄日记蒸馏对照组（Poly2/线性岭回归 vs 20 种子 GRU）**：![Boss 3 Comparison](outputs/figures/fig_boss3_breakthrough_comparison.png)
- **Boss 4 Part A 自适应福利官三级严密审计**：![Boss 4 Part A](outputs/figures/fig_boss4_sisyphus_limit_cycle.png)
- **Boss 4 Part B 五大福利协议帕累托对比（含纯 $\alpha$ 等权限策略 3a）**：![Boss 4 Part B](outputs/figures/fig_boss4_protocol_tradeoff.png)

## 六、引用格式（Citation）

如引用本研究的代码、数学证明或结论，请使用仓库根目录的 [CITATION.cff](CITATION.cff)（GitHub 侧边栏支持一键复制 BibTeX）。更多文档导航：[PAPER.md](PAPER.md) ｜ [REPORT.md](REPORT.md) ｜ [outputs/MORNING_REPORT.md](outputs/MORNING_REPORT.md) ｜ [MASTER_PLAN.md](MASTER_PLAN.md)。
