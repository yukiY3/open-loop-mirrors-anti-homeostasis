# 研究总方案与三级证据分级索引（修订封箱版）

> **项目推荐仓库名**：`open-loop-mirrors-anti-homeostasis`  
> **文档导航**：英文完整论文与报告请见 [REPORT_en.md](REPORT_en.md)；中文完整论文请见 [PAPER.md](PAPER.md)；项目主页请见 [README.md](README.md) / [README_zh.md](README_zh.md)；中文技术审计报告与晨间速览请见 [REPORT_zh.md](REPORT_zh.md) 与 [outputs/MORNING_REPORT.md](outputs/MORNING_REPORT.md)。全部脚本均为独立单文件 Python 实现，无跨文件隐蔽依赖。

---

## 一、证据分级铁律与框架边界规范

### 1. 三级证据分级体系（全文强制执行）
- **一级（严格解析证明 / Theorem & Proposition）**：仅限通过完备符号推演、无隐含假设跳跃的命题（如沙盒 A 的 $\Theta(\log L)$ 对数反转律、沙盒 B 的 3D 鞍结充分条件与特征多项式恒等式、Boss 2 在非平凡区 $U_{\text{met}} \in (0.20, 0.582843]$ 内的回撤单调性上界与高代谢慢流形发散、沙盒 C 的 $O(1/M)$ 标度病态、Boss 4 Part A 在 $U_c \in (0.582843, 0.595070)$ 上的三极点负反馈 $a_4=+\Theta(k)>0$ 且 $H_3=-\Theta(k^2)$ 必触发 Hopf 失稳命题）。
- **二级（计算机辅助严格验证 / Computer-Assisted Verification）**：仅限使用向外舍入区间算术（`mpmath.iv`）并完成完备状态-参数空间包围的命题，同时显式写明结论的数学边界（如沙盒 B 连续上下稳定支 Routh-Hurwitz 认证、Boss 4 Part A 经 $F_1\le F_\alpha\le F_0$ 单调夹逼与 Sturm/笛卡尔法则排除补集后的原低增益连续参数箱 $k \in [80, 300]$ 局部无经典 Hopf 分岔认证，并附 $\mathbb{R}^4$ 拓扑边界声明）。
- **三级（高精度数值观测 / High-Precision Numerical Observation）**：凡依赖 `float64` ODE 积分、离散网格扫描、神经网络训练或蒙特卡洛采样的结果一律归入此类，严禁使用“证明”“定理”“严格证伪”等措辞。

### 2. 认识论与术语硬红线
1. **中性动力学与控制论术语**：统一采用 **反稳态张力（Anti-homeostatic Tension）**、**内生停滞势能（Endogenous Stagnation Potential）**、**稳健自迭代走廊（Robust Self-Iteration Corridor）** 与 **双模块加权投票的粗粒化等效动力学方程**。
2. **零算力背景引理**：符号换名规范不变性（交叉熵对词表置换同构）与确定性死循环损失归零（高可预测性 $\neq$ 主体向好）仅作纯文字引理交代，零算力投入。
3. **补丁一（意识边界与条件式福利命题）**：全部模型仅刻画功能与动力学层面的效价、算力分配与张力结构，绝不越界宣称证明或证伪主观现象意识（Qualia）；福利冲突严格限定为条件式命题；不将生物式快苦误述为一切自迭代的唯一必要条件。
4. **补丁二（反馈闭环拓扑三对照组与功能脑区映射）**：摒弃以参数量作为内驱力判据，严格按优化闭环拓扑划分为：
   - **对照组 1（开环静态模仿 MLE）**：沙盒 A 1.1、Boss 1、Boss 3；
   - **对照组 2（外生演化 / 具身闭环）**：范式上与对照组 1 严格切割；
   - **对照组 3（内生多模块张力耦合——功能脑区分工）**：沙盒 B 1.0、沙盒 C 1.0、Boss 2、Boss 4。

---

## 二、七大独立单脚本实验清单（全部采用仓库相对路径）

| 模块 | 单文件脚本 | 数据产物 | 高清双格式图表（300 DPI PNG + 矢量 PDF） |
|---|---|---|---|
| **沙盒 A 1.1**（跨架构前缀反转标度律） | [experiments/sandbox_a_prefix_reversal.py](experiments/sandbox_a_prefix_reversal.py) | [outputs/data/sandbox_a_results.json](outputs/data/sandbox_a_results.json) | [PNG](outputs/figures/sandbox_a_scaling_and_delta.png) / [PDF](outputs/figures/sandbox_a_scaling_and_delta.pdf) |
| **沙盒 B 1.0**（双模块慢-快分岔与 3D 鞍结证明） | [experiments/sandbox_b_slow_fast_bifurcation.py](experiments/sandbox_b_slow_fast_bifurcation.py) | [outputs/data/sandbox_b_results.json](outputs/data/sandbox_b_results.json) | [演化/相图 PNG](outputs/figures/sandbox_b_evolution_and_phase.png) / [PDF](outputs/figures/sandbox_b_evolution_and_phase.pdf) ｜ [分岔 PNG](outputs/figures/sandbox_b_bifurcation.png) / [PDF](outputs/figures/sandbox_b_bifurcation.pdf) |
| **沙盒 C 1.0**（纯盲对称走廊、三代接力与 $O(1/M)$ 剖析） | [experiments/sandbox_c_blind_symmetry_and_corridor.py](experiments/sandbox_c_blind_symmetry_and_corridor.py) | [outputs/data/sandbox_c_results.json](outputs/data/sandbox_c_results.json) | [走廊 PNG](outputs/figures/sandbox_c_blind_and_corridor.png) / [PDF](outputs/figures/sandbox_c_blind_and_corridor.pdf) ｜ [接力 PNG](outputs/figures/sandbox_c_multigen_relay.png) / [PDF](outputs/figures/sandbox_c_multigen_relay.pdf) |
| **Boss 1**（有限记忆贝叶斯基准拆解与超窗漂移） | [experiments/boss1_window_noise.py](experiments/boss1_window_noise.py) | [outputs/data/boss1_window_noise.json](outputs/data/boss1_window_noise.json) | [分解热力图 PNG](outputs/figures/fig_boss1_heatmap.png) / [PDF](outputs/figures/fig_boss1_heatmap.pdf) ｜ [曲线 PNG](outputs/figures/fig_boss1_noise_curves.png) / [PDF](outputs/figures/fig_boss1_noise_curves.pdf) |
| **Boss 2**（盲目探索、毒苹果三区走廊与高代谢发散） | [experiments/boss2_poison_corridor.py](experiments/boss2_poison_corridor.py) | [outputs/data/boss2_poison_corridor.json](outputs/data/boss2_poison_corridor.json) | [三相图 PNG](outputs/figures/fig_boss2_three_zone_phase.png) / [PDF](outputs/figures/fig_boss2_three_zone_phase.pdf) ｜ [轨迹 PNG](outputs/figures/fig_boss2_trajectories.png) / [PDF](outputs/figures/fig_boss2_trajectories.pdf) |
| **Boss 3**（英雄日记蒸馏：线性/Poly2 对照与 5 vs 15 种子复核） | [experiments/boss3_hero_diary_distillation.py](experiments/boss3_hero_diary_distillation.py) | [outputs/data/boss3_hero_diary_distillation.json](outputs/data/boss3_hero_diary_distillation.json) | [对比 PNG](outputs/figures/fig_boss3_breakthrough_comparison.png) / [PDF](outputs/figures/fig_boss3_breakthrough_comparison.pdf) ｜ [轨迹 PNG](outputs/figures/fig_boss3_failure_mode.png) / [PDF](outputs/figures/fig_boss3_failure_mode.pdf) |
| **Boss 4**（三极点 Hopf / 区间认证 / 盐度矩阵 & 策略 3a 等权限熔断） | [experiments/boss4_sisyphus_and_protocol.py](experiments/boss4_sisyphus_and_protocol.py) | [outputs/data/boss4_sisyphus_and_protocol.json](outputs/data/boss4_sisyphus_and_protocol.json) | [Part A PNG](outputs/figures/fig_boss4_sisyphus_limit_cycle.png) / [PDF](outputs/figures/fig_boss4_sisyphus_limit_cycle.pdf) ｜ [Part B PNG](outputs/figures/fig_boss4_protocol_tradeoff.png) / [PDF](outputs/figures/fig_boss4_protocol_tradeoff.pdf) |
