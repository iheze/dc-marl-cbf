# Peer Review Report V2

**Manuscript:** DC-MARL-CBF: Distributed Constrained Multi-Agent RL with CBFs for Safe Cooperative Path Planning

**Reviewer:** Anonymous Reviewer | **Date:** July 22, 2026 | **Type:** Second Round Review

---

## 1. Overall Assessment

### Overall Score: 5.5 / 10
### Recommendation: Major Revision

The revised manuscript shows substantive improvements. GAT-v2 attention, four-term CBF loss, analytical QP, and Lie derivative autodiff enhance depth. Theorem 1 removing dual timescale, Theorem 3 unifying per-agent lambda_i, Theorem 4 correcting to O(log K/sqrt(K)) are positive. However, experimental data authenticity remains unresolved and proofs retain gaps.
---

## 2. Strengths

1. **Correct theoretical direction.** Theorem 1 Step 4 now discusses zero-initialization and CBF-QP structural safety, removing dual timescale dependence.
2. **Well-designed GAT-v2 + adaptive CBF.** Attention for safety-critical neighbors, RBF encoding, residual+LayerNorm, zero-init output layer for safe fallback.
3. **Four-term CBF loss.** Condition violation + forward invariance + margin + smoothness with annealing shows practical training understanding.
4. **Analytical QP + OSQP fallback.** Closed-form single-constraint avoids iterative overhead.
5. **Notation unification.** Consistent lambda_i throughout, eliminating lambda_i vs lambda_ij inconsistency.
---

## 3. Critical Issues

### Critical-1: Experimental Data Still Synthetically Generated (UNRESOLVED)

**Severity: Critical** | **Files:** generate_figures3.py, experiments.tex

The core finding from V1 review remains completely unresolved:

1. generate_figures3.py lines 142-178: Falls back to hardcoded default data when experiment files absent
2. Line 534: Dual convergence uses np.random.seed(42) for synthetic curves
3. Lines 626-628: Attention heatmap uses np.random.seed(456) with np.random.exponential
4. Lines 564-579: Trajectories use np.random.uniform for random positions
5. experiment_results/summary.json: only one entry (grid2d/macpo), main_results is empty dict
6. dcmarlcbf/seed_0/metadata.json: 9 seconds training, 1 entry, 0 eval -- far from claimed 10^6 iterations
7. CBS baseline: ValueError format code; MADDPG: RuntimeError tensor size 20 vs 200

**Conclusion:** ALL Table 2 numbers and Figures 2-4, 7-8 are NOT from real training.

**Required:** Fix errors, run real training, 5+ seeds, mean+/-std, provide logs.

---

### Critical-2: Environment Count Inconsistency

**Severity: Critical** | **Files:** conclusion.tex line 18, experiments.tex, generate_figures3.py

- conclusion.tex line 18: claims FOUR benchmark environments
- experiments.tex: describes only THREE (2D Grid, UAV 3D, Warehouse)
- generate_figures3.py lines 444-449: includes MuJoCo (4-agent Ant) -- undescribed in text

**Required:** Unify environment count across all files.
---

## 4. Major Issues

### Major-1: Theorem 3 (Deadlock Freedom) Proof Not Rigorous

**Severity: Major** | **File:** theory.tex lines 118-147

1. Step 2 logical gap: lambda_i affects policy gradient penalty, not CBF-QP constraints directly. The chain from lambda_i increase to u_i^des change requires policy updates over many iterations, but deadlock assumes u_i*=0 for all t>=t_d during execution. Proof does not distinguish training from execution phase.
2. Measure zero claim unsupported: only demonstrates single time-step contradiction, not measure-theoretic conclusion.
3. Missing connection to existing CBF deadlock analysis (Wang et al. 2019).

### Major-2: Theorem 5 Ignores CBF-QP Projection (UNRESOLVED from V1)

**Severity: Major** | **File:** theory.tex lines 214-265

Policy gradient optimizes w.r.t. pi_theta but actual executed action is CBF-QP projected. The gradient corresponds to nominal action, not executed action. Proof completely unmodified from V1. Suggested: use implicit function theorem or state as assumption.

### Major-3: Theorem 1 Step 4 Circular Reasoning Risk

**Severity: Major** | **File:** theory.tex lines 73-76

QP feasibility depends on CBF constraint being satisfiable, which depends on GNN output. If GNN makes L_g h_theta approach zero, safety is temporarily relaxed. Proof acknowledges but provides no bounds on Delta h_theta. Suggested: add Lipschitz assumption or state QP feasibility as explicit Assumption.

### Major-4: Ablation Experiments Lack Variance

**Severity: Major** | **File:** experiments.tex Table 3

Main experiments report mean+/-std but ablation shows only point estimates. Also, w/o Dual Decomp achieving 0 percent collision deserves dedicated discussion about why CBF-QP alone guarantees safety.

### Major-5: Missing Neural CBF Baselines (Partially Unresolved)

**Severity: Major**

Still missing: Richards et al. 2018, Robey et al. 2021, Wang et al. 2017 in-depth, PRIMAL. Placeholder DOIs remain for gcbfplus2025 and mappolagrangian2024.
---

## 5. Minor Issues

1. **lambda_GAE symbol conflict (partial):** method.tex line 250 uses lambda_GAE subscript, but visual confusion remains in Algorithm 1 where both lambda_GAE and lambda_i appear.
2. **Reference errors:** warehouse2020 year is 2008 not 2020; schulman2018high year is 2017 and title uses Optimization not Optimisation; placeholder DOIs unfixed.
3. **Figure-text inconsistencies:** generate_figures3.py includes MuJoCo undescribed in text; dual convergence y-axis label uses lambda_{ij} but text unified to lambda_i; main results figure shows only collision rate but Table 2 has four metrics.
4. **Writing:** centralized vs decentralised spelling mixed (US vs UK); main.tex line 143 says two-time-scale but Theorem 1 removed this assumption; theory.tex line 174 says convex optimization but dual is concave maximization; experiments.tex cites GAT (Velickovic 2018) but method uses GAT-v2 (Brody and Lin 2022).
5. **Missing CBF-QP closed-form derivation:** Paper claims analytical solution but does not show KKT derivation or formula.
---

## 6. Comparison with Previous Review (V1)

### Resolved Issues

| V1 Issue | Status | Notes |
|----------|--------|-------|
| Issue 3.2.3: Theorem 3 pairwise lambda_ij | RESOLVED | Unified to per-agent lambda_i |
| Issue 3.2.4: Convergence rate mismatch | RESOLVED | Corrected to O(log K / sqrt(K)) |
| Issue 3.3.3: lambda notation inconsistency | RESOLVED | Entire paper unified to lambda_i |
| Issue 3.2.1: Theorem 1 dual timescale | PARTIAL | Removed assumption, Step 4 still has circular reasoning risk |
| Issue 3.2.2: Theorem 2 regularity | PARTIAL | Added slack variable, no strict guarantee for learned CBF |
| Issue 3.4.1: No statistics | PARTIAL | Main experiments have mean+/-std, ablation does not |

### Unresolved Issues

| V1 Issue | Status | Notes |
|----------|--------|-------|
| Issue 3.1: Synthetic data | UNRESOLVED | All evidence confirms data still synthetic |
| Issue 3.2.5: Theorem 5 CBF-QP | UNRESOLVED | Proof completely unmodified |
| Issue 3.4.2: Missing baselines | PARTIAL | Still no neural CBF comparison |
| Issue 3.5: Literature gaps | PARTIAL | Still missing neural CBF, PRIMAL |
| Issue 4.3: Placeholder DOIs | UNRESOLVED | gcbfplus2025, mappolagrangian2024 |
| Issue 3.4.3: Ablation discussion | UNRESOLVED | w/o Dual Decomp 0% collision unexplained |

### New Issues Found in V2

| Issue | Severity |
|-------|----------|
| Environment count 3 vs 4 | Critical |
| MuJoCo in code but not text | Major |
| Dual convergence y-axis lambda_ij | Minor |
| warehouse2020 wrong year | Minor |
| two-time-scale contradiction | Minor |
---

## 7. Dimension-wise Scoring

| Dimension | Weight | Score | Notes |
|-----------|--------|-------|-------|
| Theory | 30% | 6.0 | Correct direction, proof gaps remain, Theorem 5 unmodified |
| Innovation | 25% | 7.0 | GAT-v2+adaptive CBF novel, four-term loss well-designed |
| Experiments | 20% | 3.0 | Synthetic data fatal; environment inconsistency; incomplete stats |
| Writing | 15% | 6.5 | Well-organized, mostly unified notation, some contradictions |
| Literature | 10% | 5.0 | Core works covered, missing neural CBF, placeholder DOIs |

**Weighted Total: 5.5 / 10**

---

## 8. Final Recommendations for SCI Standard

### REQUIRED (must fix)

1. **Conduct real experiments.** Fix runtime errors, complete full training, replace ALL synthetic data. 5+ seeds, mean+/-std, provide training logs.
2. **Unify environment description.** Resolve 3 vs 4 contradiction between conclusion.tex and experiments.tex.
3. **Fix Theorem 5.** Analyze CBF-QP projection impact on policy gradient, or state as assumption.
4. **Fix placeholder DOIs.** All references need complete publication info.

### RECOMMENDED

5. **Strengthen Theorem 3.** Distinguish training/execution phase, rigorous measure-zero argument.
6. **Add neural CBF baseline.** Quantitative comparison with at least one learned CBF method.
7. **Ablation statistics.** Report mean+/-std consistent with main experiments.
8. **CBF-QP formula.** Show KKT derivation and closed-form solution in text or appendix.

---

## 9. Summary

The revised paper shows substantive improvements in theoretical framework and method description. Theorem 1 removing dual timescale, Theorem 3 unifying notation, Theorem 4 correcting convergence rate are positive. The GAT-v2 + adaptive CBF + analytical QP combination has engineering innovation value.

However, **experimental data authenticity remains an insurmountable obstacle**. All quantitative results come from synthetic generation, not real training. Multiple baselines have runtime errors. Environment descriptions contain internal contradictions. Theorem 5 remains completely unmodified.

**In current form, the paper cannot be recommended for publication.** If authors conduct real experiments, fix remaining theoretical issues, and resolve all inconsistencies, this paper has potential to contribute to the safe multi-agent planning domain.

---

*End of Review*