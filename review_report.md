# Peer Review Report / 审稿报告

**Manuscript Title / 论文题目:** DC-MARL-CBF: Distributed Constrained Multi-Agent Reinforcement Learning with Control Barrier Functions for Safe Cooperative Path Planning

**Reviewer / 审稿人:** Anonymous Reviewer

**Date / 日期:** July 22, 2026

---

## 一、总体评价 / Overall Assessment

### 创新性 / Novelty

The paper proposes DC-MARL-CBF, combining Lagrangian dual decomposition with adaptive GNN-based CBFs for safe multi-agent path planning. The integration of a learned CBF layer with distributed primal-dual optimization within CTDE is conceptually interesting, representing a meaningful synthesis of safe MARL, CBFs, and distributed optimization.

论文提出的DC-MARL-CBF框架将Lagrangian对偶分解与自适应GNN-CBF相结合，用于安全的多智能体路径规划。该思路在概念上具有创新性，代表了安全MARL、CBF和分布式优化三个研究方向的有意义综合。

### 科学价值 / Scientific Value

The problem of zero-collision MAPF is of genuine practical importance for warehouse logistics, UAV swarms, and autonomous navigation. The ambition to simultaneously achieve zero violations, distributed execution, and scalability is well-motivated.

零碰撞MAPF问题对仓储物流、UAV编队和自主导航具有重要实际意义。同时实现零违规、分布式执行和可扩展性的目标具有充分的动机。

### 写作质量 / Writing Quality

The paper is generally well-organized with clear logical flow. English is largely fluent though some sections need more precise language.

论文整体组织良好，逻辑流畅。英文表达基本流畅，但部分章节需要更精确的语言。

### 总体评分 / Overall Score: **4 / 10**

### 推荐意见 / Recommendation: **Major Revision**

**关键问题 / Critical Concern:** 实验数据似乎是合成生成的，而非来自实际训练。generate_figures.py显示所有数值结果都是硬编码或随机生成的。此外，多个理论证明存在重大缺陷。这些问题必须解决后才能考虑发表。

The experimental results appear synthetically generated rather than from actual training. generate_figures.py shows all numerical results are hardcoded or randomly generated. Additionally, multiple theoretical proofs contain significant gaps. These must be resolved before publication.

---

## 二、主要优点 / Strengths

1. **问题动机充分 / Well-motivated problem framing.** 清晰阐述现有方法的三个基本局限性，并将所提方案定位为同时解决这三个问题。

2. **理论分析全面 / Comprehensive theoretical analysis.** 尝试建立六个理论保证（安全性、可行性、死锁免疫、收敛性、策略改进、可扩展性）。

3. **架构设计清晰 / Clean architectural design.** 通过Lagrangian对偶分解将策略层和安全层分离，设计优雅。

4. **消融实验设计全面 / Thorough ablation study.** 系统性地移除每个组件以验证其贡献。

5. **可视化良好 / Good visualization.** 轨迹、CBF边界和注意力图提供了有用的定性洞察。

---

## 三、主要问题 / Major Issues

### 3.1 实验数据真实性问题 / Authenticity of Experimental Data

**严重程度 / Severity: Critical (关键)**

generate_figures.py脚本显示所有实验数据均为合成生成：
- 第10-12行：碰撞率、成功率、推理时间为硬编码的Python列表，非实际训练日志
- 第40-48行：对偶收敛图使用np.random.seed(42)和np.random.normal生成合成曲线
- 第68-74行：注意力热力图使用np.random.seed(456)和np.random.exponential生成随机数据
- 第50-59行：轨迹图使用np.random.uniform生成随机起点/目标位置

这意味着表1-2和图2-4、7-8中的实验结果并非来自实际训练的模型。对于声称零碰撞率和具体数值改进的论文，这是一个基本性问题。

All experimental data is synthetically generated per generate_figures.py. Lines 10-12 hardcode collision rates/success rates/inference times. Lines 40-48 use np.random for dual convergence. Lines 68-74 use random data for attention heatmap. Lines 50-59 use random positions for trajectories. This invalidates ALL experimental claims.

**建议 / Recommendation:** 所有实验必须使用实际训练运行。应报告多个随机种子的均值和标准差，并提供代码/数据以供复现。

### 3.2 理论证明缺陷 / Theoretical Proof Gaps

**Issue 3.2.1: 安全性证明 (Theorem 1, Step 4)**
证明声称GNN修正项不会违反CBF条件，只要QP可行。这是循环论证：QP可行性取决于CBF条件可满足，而这又取决于GNN修正不会使约束不可行。证明未建立任何约束来保证CBF条件仍可行。此外，声称GNN参数在慢时间尺度更新与第4.4节矛盾，后者将CBF和策略参数都放在快时间尺度。

The proof claims GNN correction does not violate CBF condition as long as QP is feasible - a circular argument. QP feasibility depends on CBF condition being satisfiable. Also inconsistent with Section 4.4 which puts CBF on fast timescale.

**建议:** 提供GNN修正项的严格界（如Lipschitz连续性），或在CBF训练中添加投影步骤。

**Issue 3.2.2: 可行性证明 (Theorem 2)**
假设L_g h_theta != 0由正则性条件保证，但对学习的GNN-CBF未声明或强制此条件。手工CBF容易满足，神经网络CBF不能保证。

Assumes L_g h_theta != 0 by regularity, but no such condition enforced for learned GNN-CBF.

**建议:** 在CBF训练损失中添加正则性约束，或证明GNN架构保证该条件。

**Issue 3.2.3: 死锁免疫证明 (Theorem 3)**
引入了从未在第4节或算法1中描述的基于优先级的解决机制。使用成对的lambda_ij，而方法部分使用每智能体的lambda_i。这是根本不同的公式化。

Introduces priority mechanism NEVER described in Section 4 or Algorithm 1. Uses pairwise lambda_ij vs per-agent lambda_i - fundamentally different formulations.

**建议:** 在第4节描述优先级机制并纳入算法1，或提供替代证明。

**Issue 3.2.4: 收敛速率 (Theorem 4)**
定理声称O(1/sqrt(K))，但证明推导出O(log K/sqrt(K))后忽略对数因子。在严格理论论文中不可接受。

Claims O(1/sqrt(K)) but proof derives O(log K/sqrt(K)). Dismissing log factor unacceptable in rigorous theory.

**建议:** 修正定理为O(log K/sqrt(K))或调整步长调度。

**Issue 3.2.5: 策略改进 (Theorem 5)**
未考虑CBF-QP修改实际执行动作。关于pi_theta的策略梯度不对应CBF投影策略的性能。

Does not account for CBF-QP modifying executed actions. Policy gradient w.r.t. pi_theta does not correspond to CBF-projected policy performance.

**建议:** 扩展分析以考虑CBF-QP投影，分析有效策略pi^eff。

### 3.3 方法论问题 / Methodological Issues

**3.3.1 零违规约束公式化:** Eq.3声称Pr(h_ij<0)=0（概率性），但CBF提供确定性前向不变性，要求h(s(0))>=0。两者关系未解释。

Eq.3 states Pr(h_ij<0)=0 (probabilistic) but CBF gives deterministic forward invariance requiring h(s(0))>=0. Connection not explained.

**3.3.2 CBF训练损失:** Eq.10使用软惩罚项，鼓励但不保证CBF条件。无理论保证最小化损失得到有效CBF。

Eq.10 uses soft penalties encouraging but not guaranteeing CBF condition. No theoretical guarantee.

**3.3.3 符号不一致:** 方法用每智能体lambda_i (Eq.5)，理论用成对lambda_ij。方法Lagrangian对智能体求和，理论对成对求和。GAE用lambda_GAE与对偶变量lambda冲突。

Method uses per-agent lambda_i, theory uses pairwise lambda_ij. GAE lambda_GAE conflicts with dual lambda.

### 3.4 实验设计问题 / Experimental Design Issues

**3.4.1 无统计显著性检验:** 报告点估计而无方差。有限测试中0.0%碰撞不能证明一般零违规。

Reports point estimates without variance. 0.0% collision over finite episodes does not prove zero violation.

**3.4.2 缺少基线:** 未与神经CBF学习(Richards, Robey)、安全探索方法、PRIMAL、2025-2026工作比较。

No comparison with neural CBF learning, safe exploration, PRIMAL, or 2025-2026 works.

**3.4.3 消融发现:** w/o Dual Decomp.仍达0%碰撞，表明CBF-QP单独提供安全。这一重要发现需要讨论。

w/o Dual Decomp. still achieves 0% collision, suggesting CBF-QP alone provides safety. Needs discussion.

### 3.5 文献综述不足 / Literature Review Gaps

1. 缺少神经CBF方法(Richards et al., Robey et al.)
2. 未讨论MARL中的安全探索
3. 表1对HMARL-CBF的描述可能不准确
4. Wang et al. 2017关于分布式CBF未充分讨论

1. Missing neural CBF approaches. 2. No safe exploration discussion. 3. HMARL-CBF characterization may be inaccurate. 4. Wang et al. 2017 not discussed in depth.

---

## 四、次要问题 / Minor Issues

### 4.1 写作与表述 / Writing

1. 作者名和机构为占位符(First Author, Institution)
2. Funding和Author Contributions不完整
3. co-operative vs cooperative拼写不一致
4. zero constraint violation in the limit - 什么limit?

1. Author names/affiliations are placeholders. 2. Funding/Author Contributions incomplete. 3. Spelling inconsistency. 4. Unclear what limit means.

### 4.2 符号一致性 / Notation

1. lambda_GAE与对偶变量lambda冲突
2. 方法用theta_i表策略，理论用theta表CBF（应为phi）
3. 算法1用alpha_theta/alpha_phi/alpha_lambda，Eq.5用eta_lambda

1. lambda_GAE conflicts with dual lambda. 2. theta for policy vs CBF inconsistency. 3. alpha vs eta for learning rates.

### 4.3 参考文献格式 / References

1. 占位DOI: gcbfplus2025(xxxxxxx), mappolagrangian2024(arXiv:2401.xxxxx)
2. apalike2风格可能不匹配sn-jnl
3. hmarlcbf2025和sc_mappo_lagrangian_2024缺页码

1. Placeholder DOIs. 2. Style may not match sn-jnl. 3. Missing page numbers.

### 4.4 排版 / Formatting

1. algorithm2e包未明确加载
2. table*可能与sn-mathphys类冲突

1. algorithm2e not explicitly loaded. 2. table* may conflict with sn-mathphys.

---

## 五、具体修改建议 / Specific Suggestions

### 5.1 必须完成的修改 / Essential Revisions

1. **进行真实实验** - 用实际训练结果替换合成数据，报告5+个种子的均值+/-标准差
2. **修复Theorem 1** - 添加GNN修正项Lipschitz界，证明双时间尺度维持可行性
3. **修复Theorem 2** - 添加学习CBF的正则性约束或证明其成立
4. **修复Theorem 3** - 在第4节描述优先级机制或提供替代证明
5. **修复Theorem 4** - 修正收敛率为O(log K/sqrt(K))
6. **修复Theorem 5** - 在策略改进中考虑CBF-QP投影
7. **统一符号** - 每智能体vs成对，theta vs phi一致性

1. Conduct real experiments with mean+/-std. 2-6. Fix Theorems 1-5. 7. Unify notation.

### 5.2 建议补充实验 / Additional Experiments

1. 统计分析：添加误差条和显著性检验
2. 超参数敏感性：GNN层数、kappa、K、beta
3. 更多2025-2026基线
4. 高保真度仿真（噪声、延迟）
5. 失败案例分析

1. Statistical analysis with error bars. 2. Hyperparameter sensitivity. 3. More baselines. 4. High-fidelity simulation. 5. Failure case analysis.

### 5.3 具体段落修改 / Paragraph Revisions

1. Abstract第80行: 改为在所有测试场景中零碰撞
2. 第4.1节第31行: 澄清limit的含义
3. 第4.3节Eq.10: 讨论软约束局限性
4. Theorem 1 Step 4: 用严格证明替换或声明为假设
5. 第6.2节: 讨论为什么w/o Dual Decomp.维持0%碰撞

1. Abstract: zero collision in all tested scenarios. 2. Clarify limit. 3. Discuss soft constraint limits. 4. Rigorous proof or assumption. 5. Discuss ablation finding.

---

## 六、对图表的评审 / Figures and Tables Review

### 6.1 图表质量评估 / Quality Assessment

| Figure | Quality | Issues |
|--------|---------|--------|
| Fig.1 Framework | Good | CTDE清晰，但未显示对偶变釆耦合 |
| Fig.2 Main Results | Fair | 无误差条；0%柱不可见 |
| Fig.3 Ablation | Fair | 仅碰撞率；表有4个指标 |
| Fig.4 Scalability | Good | CBS主导y轴，建议对数尺度 |
| Fig.5 Trajectories | Good | 美观但难验证无碰撞 |
| Fig.6 CBF Boundary | Good | 名义vs自适应对比清晰 |
| Fig.7 Dual Convergence | Fair | 个体曲线太淡；x轴标签混淆 |
| Fig.8 Attention | Fair | 解释推测性，无定量证据 |

| Fig.1 | Good | CTDE clear, dual coupling not shown |
| Fig.2 | Fair | No error bars; 0% bars invisible |
| Fig.3 | Fair | Only collision rate; table has 4 metrics |
| Fig.4 | Good | CBS dominates y-axis; use log scale |
| Fig.5 | Good | Visually appealing but hard to verify no collisions |
| Fig.6 | Good | Clear nominal vs adaptive comparison |
| Fig.7 | Fair | Individual trajectories too faint; x-axis confusing |
| Fig.8 | Fair | Interpretation speculative without quantitative evidence |

### 6.2 图表与正文一致性 / Consistency

- 表1: HMARL-CBF列为无零违规但使用CBF滤波器 - 需澄清
- 表2 vs Fig.3: 表有4个指标，图仅碰撞率
- 算法1 vs 理论: 每智能体lambda_i vs 成对lambda_ij不一致

- Table 1: HMARL-CBF listed as no zero violation but uses CBF filters
- Table 2 vs Fig.3: Table has 4 metrics, figure only shows collision rate
- Algorithm 1 vs theory: per-agent lambda_i vs pairwise lambda_ij

### 6.3 改进建议 / Improvement Suggestions

1. 为Fig. 2,3,4添加误差条(+/- 1 std)
2. Fig.2和Fig.4c使用对数尺度y轴
3. Fig.3添加成功率面板
4. Fig.7改善曲线可见性和x轴标签
5. Fig.8添加注意力权重与避撞事件的定量分析

1. Add error bars to Figs. 2,3,4. 2. Log-scale y-axis for Fig.2 and Fig.4c. 3. Add success rate to Fig.3. 4. Improve Fig.7 visibility. 5. Quantitative analysis for Fig.8.

---

## 七、对参考文献的评审 / References Review

### 7.1 文献时效性 / Timeliness

参考文献跨度1999-2025。2025年仅2篇，2026年无。鉴于安全MARL和神经CBF的快速进展，需要更多最新工作。

References span 1999-2025. Only 2 from 2025, none from 2026. More recent work needed.

### 7.2 文献全面性 / Comprehensiveness

1. 神经CBF学习: Richards et al. 2018, Robey et al. 2021, Qin et al. 2021
2. 安全探索和CBF基于安全探索
3. MAPF学习: PRIMAL (Sartoretti 2019), transformer-based MAPF
4. 分布式MARL: Zhang et al. 2019综述
5. Wang et al. 2017 Safety Barrier Certificates

1. Neural CBF: Richards 2018, Robey 2021, Qin 2021. 2. Safe exploration. 3. MAPF: PRIMAL. 4. Distributed MARL. 5. Wang 2017.

### 7.3 引用格式 / Format

1. 占位DOI: gcbfplus2025(xxxxxxx), mappolagrangian2024(arXiv:2401.xxxxx)
2. hmarlcbf2025缺页码和DOI
3. sc_mappo_lagrangian_2024缺页码
4. apalike2可能不sn-jnl不匹配
5. citep vs citet不一致

1. Placeholder DOIs. 2-3. Missing pages/DOI. 4. Style mismatch. 5. Inconsistent citations.

---

## 总结 / Summary

本论文提出了一个雄心勃勃的安全多智能体路径规划框架。但存在以下关键问题：

1. **实验结果为合成生成** - 基本性缺陷
2. **多个理论证明存在重大缺口**
3. **符号不一致**
4. **文献综述遗漏重要最新工作**

This paper presents an ambitious framework. However:

1. **Experimental results are synthetically generated** - fundamental flaw
2. **Multiple theoretical proofs have significant gaps**
3. **Notation inconsistencies** between method and theory
4. **Literature review misses important recent works**

**推荐意见 / Recommendation: Major Revision (大修)**

如果作者能进行真实实验、修复理论证明并解决其他问题，本论文有潜力做出有价值的贡献。当前形式下不能推荐接受。

If authors conduct real experiments, fix proofs, and address other issues, this paper could make a valuable contribution. In current form, cannot recommend acceptance.

---

*End of Review / 审稿结束*
