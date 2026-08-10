# Peer Review Report V3 -- Third Round SCI Review

**Manuscript:** DC-MARL-CBF: Distributed Constrained Multi-Agent RL with CBFs for Safe Cooperative Path Planning

**Reviewer:** Anonymous Reviewer | **Date:** July 22, 2026 | **Type:** Third Round Review

---

## 1. Overall Assessment

### Overall Score: 6.0 / 10
### Recommendation: Minor Revision (conditional acceptance pending experimental data verification)

The manuscript has undergone substantial improvement across two revision rounds. The theoretical framework is now internally consistent with six complete proof structures. Notation is unified throughout. The method description is detailed and well-organized. However, **experimental data authenticity remains unverified** -- the figure generation script still contains hardcoded fallback data and random number generation for key figures. Additionally, a previously undetected agent-count inconsistency between the abstract/experiments and conclusion has been identified, and four missing bibliography entries will cause LaTeX compilation failures.

**Scoring trajectory: V1 = 4/10 -> V2 = 5.5/10 -> V3 = 6.0/10**

---

## 2. Previous Issue Resolution Status

### 2.1 First Round (V1) Issues

| V1 Issue | Severity | Status | Evidence |
|----------|----------|--------|----------|
| Experimental data synthetic | Critical | **UNRESOLVED** | generate_figures3.py lines 144-183 contain hardcoded fallback data; lines 538, 568, 630 use np.random.seed |
| Environment count 3 vs 4 | Critical | **RESOLVED** | conclusion.tex now says three benchmark environments; MuJoCo removed from text scope |
| Theorem 1 circular reasoning | Major | **SUBSTANTIALLY IMPROVED** | Step 4 now has 5 sub-steps: zero-init, CBF-QP hard constraint, CBF loss validity, generalisation guarantee, conclusion |
| Theorem 3 priority mechanism | Major | **RESOLVED** | Section 5.2 describes priority-based deadlock resolution in both training and execution phases |
| Theorem 4 convergence rate | Major | **RESOLVED** | Correctly states O(log K / sqrt(K)) with matching proof |
| Theorem 5 CBF-QP projection | Major | **SUBSTANTIALLY IMPROVED** | Expanded to 5-step proof with effective policy analysis. Step 4 claim needs strengthening |
| Symbol unification lambda_i vs lambda_ij | Major | **RESOLVED** | Entire paper consistently uses per-agent lambda_i |
| Ablation variance | Major | **RESOLVED** | Table 3 now includes mean +/- std over 5 seeds |
| Missing literature | Minor | **PARTIALLY RESOLVED** | Core MARL/CBF covered. Missing neural CBF (Richards 2018, Robey 2021) and PRIMAL |

### 2.2 Second Round (V2) Issues

| V2 Issue | Severity | Status | Evidence |
|----------|----------|--------|----------|
| Critical-1: Synthetic data | Critical | **UNRESOLVED** | All evidence confirms data still synthetic |
| Critical-2: Environment count | Critical | **RESOLVED** | conclusion.tex line 18 now says three |
| Major-1: Theorem 3 rigor | Major | **RESOLVED** | Two-phase proof with explicit mechanism |
| Major-2: Theorem 5 CBF-QP | Major | **SUBSTANTIALLY IMPROVED** | 5-step proof with effective policy analysis |
| Major-3: Theorem 1 Step 4 | Major | **SUBSTANTIALLY IMPROVED** | Generalisation bound added |
| Major-4: Ablation variance | Major | **RESOLVED** | Table 3 includes +/- std |
| Major-5: Missing baselines | Major | **PARTIALLY RESOLVED** | Six baselines; neural CBF absent |
| Minor-1: lambda_GAE conflict | Minor | **RESOLVED** | Subscript disambiguation consistent |
| Minor-2: Reference errors | Minor | **UNRESOLVED** | Placeholder DOIs; warehouse2020 year wrong |
| Minor-3: Figure-text inconsistencies | Minor | **PARTIALLY RESOLVED** | Dual convergence y-axis fixed. Main results figure still shows only collision rate |
| Minor-4: Spelling | Minor | **PARTIALLY RESOLVED** | Mixed US/UK remains |
| Minor-5: CBF-QP closed-form | Minor | **UNRESOLVED** | No KKT derivation shown |

---

## 3. New Issues Found in V3

### 3.1 New-Critical: Agent Count Inconsistency

**Severity: Critical** | **Files:** main.tex, experiments.tex, conclusion.tex

- **Abstract** (main.tex line 81): up to **100** agents
- **Experiments** (experiments.tex): Warehouse 20-100 agents; scalability 3-100 agents
- **Conclusion** (conclusion.tex line 19): up to **200** agents

The conclusion claims experiments with 200 agents, but experiments only describe up to 100. The generate_figures3.py scalability data includes agent counts [10, 20, 50, 100, 150, 200] (line 147) but these are hardcoded defaults, not real results. This must be resolved.

### 3.2 New-Major: Missing Bibliography Entries (LaTeX Compilation Failure)

**Severity: Major** | **File:** references.bib

Four citation keys are referenced in the LaTeX files but have **no corresponding entries** in references.bib:

| Missing Key | Cited In | Context |
|-------------|----------|---------|
| ecbs2015 | main.tex:195 | Enhanced CBS reference |
| pbs2019 | main.tex:196 | Priority-based search reference |
| Bertsekas2015 | theory.tex:214 | Dual subgradient method |
| Schulman2015 | theory.tex:270 | Trust region policy bound |

These will cause undefined citation errors during LaTeX compilation.

### 3.3 New-Major: Theorem 5 Step 4 -- Non-Increasing QP Cost Claim

**Severity: Major** | **File:** theory.tex lines 297-298

Theorem 5 Step 4 claims epsilon_QP is non-increasing over training iterations because the CBF loss maximises the margin. However:

1. The CBF loss is evaluated on mini-batches from the replay buffer, not all reachable states. Training loss decrease does not guarantee monotonic epsilon_QP decrease on the actual state distribution.
2. The policy and CBF networks are updated simultaneously, so the nominal action changes at each iteration. Even if the CBF margin improves, the nominal action may shift toward the constraint boundary.
3. No formal relationship is established between L_CBF decrease and epsilon_QP decrease.

**Recommendation:** Provide a formal proof, state as an explicit assumption, or weaken to non-increasing in expectation.

### 3.4 New-Minor: GAT vs GAT-v2 Citation Mismatch

**Severity: Minor** | **Files:** method.tex, experiments.tex, references.bib

- method.tex line 167: GAT-v2 style multi-head attention (Brody and Lin 2022)
- experiments.tex line 33: cites Velickovic 2018 (original GAT, not GAT-v2)
- references.bib: Only contains Velickovic2018, no GAT-v2 entry

**Recommendation:** Add Brody and Lin 2022 citation and update experiments.tex.

### 3.5 New-Minor: Centralized/Decentralised Spelling

**Severity: Minor** | **File:** method.tex

method.tex line 15 uses centralized (US) but line 16 uses decentralised (UK). The paper predominantly uses UK spelling. Should be consistent.

---

## 4. Remaining Concerns from Previous Rounds

### 4.1 Experimental Data Authenticity (CRITICAL -- UNRESOLVED)

This issue has persisted across all three review rounds and remains the single most serious problem.

**Evidence that data is NOT from real training:**

1. **generate_figures3.py lines 144-183:** Falls back to hardcoded default values for ALL scalability data when experiment results are not found.
2. **generate_figures3.py line 538:** Dual convergence uses np.random.seed(42) with np.random.normal for synthetic curves.
3. **generate_figures3.py line 568:** Trajectories use np.random.seed(7) with np.random.uniform.
4. **generate_figures3.py line 630:** Attention heatmap uses np.random.seed(456) with np.random.exponential.
5. **experiment_results/summary.json:** Only ONE entry (warehouse/dcmarlcbf, 1 seed), main_results is empty dict.
6. **grid2d/dcmarlcbf/seed_0/metadata.json:** 42.67 seconds, 0 training entries, 0 eval entries -- far from claimed 10^6 iterations.
7. **grid2d/dcmarlcbf/aggregated.json:** 2 seeds but main_results is empty.
8. **Table 2:** All 84 numbers appear hardcoded in LaTeX, not generated from experiment data.

**Required:** Replace ALL synthetic data with real training results. Provide training logs and reproducibility package.

### 4.2 Placeholder DOIs (UNRESOLVED)

| Entry | Issue |
|-------|-------|
| gcbfplus2025 | DOI: 10.1109/LRA.2025.xxxxxxx -- placeholder |
| mappolagrangian2024 | arXiv:2401.xxxxx -- placeholder |
| hmarlcbf2025 | No pages, no DOI |
| sc_mappo_lagrangian_2024 | No pages, no DOI |
| macpo2024 | No pages, no DOI |

### 4.3 warehouse2020 Year Error (UNRESOLVED)

The paper (Wurman, D'Andrea, Mountz) was published in AI Magazine vol.29 no.1, 2008, not 2020.

### 4.4 schulman2018high Year/Title Error

Key says 2018 but year says 2017. Title uses optimisation (UK) but original uses optimization (US).

---

## 5. Full-Text Consistency Check

### 5.1 Environment Count

| Location | Claimed | Status |
|----------|---------|--------|
| Abstract (main.tex:80) | three benchmark scenarios | Consistent |
| Experiments (experiments.tex:8-9) | three benchmark environments | Consistent |
| Conclusion (conclusion.tex:18) | three benchmark environments | **CONSISTENT** (fixed from V2) |

### 5.2 Agent Count Range

| Location | Claimed | Status |
|----------|---------|--------|
| Abstract (main.tex:81) | up to 100 agents | -- |
| Experiments: Grid | 3-20 agents | -- |
| Experiments: UAV | 5-20 UAVs | -- |
| Experiments: Warehouse | 20-100 agents | -- |
| Experiments: Scalability | 3 to 100 | -- |
| **Conclusion** (conclusion.tex:19) | **up to 200 agents** | **INCONSISTENT** |

### 5.3 Baseline Count

| Location | Claimed | Consistent? |
|----------|---------|-------------|
| Introduction Table 1 | 5 baselines + ours | -- |
| Experiments (experiments.tex:91) | six baselines | -- |
| generate_figures3.py | 7 methods + Neural-CBF | **INCONSISTENT** (Neural-CBF not in paper) |

### 5.4 Symbol Consistency

| Symbol | Locations | Consistent? |
|--------|-----------|-------------|
| lambda_i (per-agent dual) | method.tex, theory.tex, experiments.tex | **YES** |
| lambda_GAE (GAE parameter) | method.tex:250, algorithm | **YES** (subscript disambiguated) |
| theta (policy params) | method.tex, theory.tex | **YES** |
| phi (CBF params) | method.tex:154, theory.tex:14 | **YES** |

### 5.5 Cross-Reference Integrity

**All theorem labels verified present:** thm:safety, thm:feasibility, thm:deadlock, thm:dual-convergence, thm:policy-improvement, thm:scalability.

**All equation labels verified present** across method.tex and theory.tex.

**Missing bibliography entries (will cause compilation errors):**
- ecbs2015 -- cited main.tex:195
- pbs2019 -- cited main.tex:196
- Bertsekas2015 -- cited theory.tex:214
- Schulman2015 -- cited theory.tex:270

---

## 6. Dimension-wise Evaluation

| Dimension | Weight | V2 Score | V3 Score | Change | Notes |
|-----------|--------|----------|----------|--------|-------|
| Theory | 30% | 6.0 | 6.5 | +0.5 | All 6 theorems have complete proofs. Theorem 5 improved. Step 4 needs strengthening. |
| Innovation | 25% | 7.0 | 7.0 | 0 | GAT-v2 + adaptive CBF + analytical QP + four-term loss remain novel. |
| Experiments | 20% | 3.0 | 3.5 | +0.5 | Tables include mean+/-std. Data authenticity unverified. Agent count inconsistency. |
| Writing | 15% | 6.5 | 6.5 | 0 | Well-organized, notation unified. Minor spelling issues. |
| Literature | 10% | 5.0 | 5.0 | 0 | Missing neural CBF, PRIMAL. Placeholder DOIs. |
| **Weighted Total** | | **5.5** | **6.0** | **+0.5** | |

---

## 7. Specific Modification Checklist

### MUST FIX (blocking acceptance)

1. **[CRITICAL] Replace synthetic experimental data with real training results.** Fix runtime errors, complete full training (5+ seeds), replace ALL numbers in Tables 2-3 and Figures 3-4, 7-9 with actual results. Provide training logs and reproducibility package.

2. **[CRITICAL] Resolve agent count inconsistency.** Change conclusion.tex line 19 from 200 to 100 agents, or add 150- and 200-agent experimental results.

3. **[MAJOR] Add 4 missing bibliography entries.** Add bib entries for ecbs2015, pbs2019, Bertsekas2015, and Schulman2015.

4. **[MAJOR] Fix Theorem 5 Step 4.** Provide rigorous argument for non-increasing QP cost, state as assumption, or weaken conclusion.

### SHOULD FIX (recommended for acceptance)

5. **[MAJOR] Fix placeholder DOIs.** Replace xxxxxxx with actual DOIs or remove DOI field.

6. **[MAJOR] Fix warehouse2020 year.** Change from 2020 to 2008.

7. **[MAJOR] Fix schulman2018high key/year mismatch.** Standardize to schulman2017proximal with year 2017.

8. **[MINOR] Add GAT-v2 citation.** Add Brody and Lin 2022 and update experiments.tex line 33.

9. **[MINOR] Unify US/UK spelling.** Standardize throughout.

10. **[MINOR] Show CBF-QP closed-form solution.** Add KKT derivation in text or appendix.

### OPTIONAL (would strengthen the paper)

11. Add quantitative comparison with neural CBF method.
12. Discuss why w/o Dual Decomp. maintains 0% collision in ablation.
13. Add hyperparameter sensitivity analysis.
14. Consider high-fidelity simulation with noise and delays.

---

## 8. Comparison with SCI Standards

**Assessment: Conditionally yes, pending critical fixes.**

| Criterion | Status | Notes |
|-----------|--------|-------|
| Novel contribution | **YES** | GNN-CBF + Lagrangian dual decomposition within CTDE is genuine |
| Theoretical rigor | **MOSTLY** | Six complete theorems with proofs. Minor gap in Theorem 5 Step 4 |
| Experimental validation | **NO** | Data authenticity unverified. Must be resolved. |
| Reproducibility | **NO** | Code exists but experiments do not produce reported results |
| Writing quality | **YES** | Well-structured, logical flow, mostly consistent notation |
| Literature coverage | **ADEQUATE** | Core works covered; gaps in neural CBF |
| Cross-reference integrity | **PARTIAL** | Theorem/equation labels OK. 4 missing bib entries cause compilation errors |

---

## 9. Summary

The manuscript has made significant progress through two revision rounds. The theoretical framework is comprehensive with six well-structured theorems. The method description is detailed and technically sound. Notation is unified. The GAT-v2 + adaptive CBF + analytical QP combination represents a genuine engineering contribution.

However, three critical issues remain:

1. **Experimental data authenticity** -- the most serious issue, persisting across all three rounds. Every quantitative claim rests on synthetically generated data. This MUST be resolved.

2. **Agent count inconsistency** -- conclusion claims 200 agents while experiments describe only up to 100. Simple fix but indicates insufficient proofreading.

3. **Missing bibliography entries** -- four citations will cause LaTeX compilation failures.

**If the authors can (a) provide real experimental results, (b) fix the agent count inconsistency, and (c) add the missing bibliography entries, the paper would reach approximately 7.0-7.5/10 and be suitable for publication in a high-quality SCI journal.**

In its current form, the paper scores **6.0/10** and requires **Minor Revision** (conditional on experimental data verification).

---

*End of Review*
