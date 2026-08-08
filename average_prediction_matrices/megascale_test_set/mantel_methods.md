# Mantel permutation tests — algorithmic details

Reference implementation: `signed_directionality_analysis.py` (`mantel`,
`benjamini_hochberg`), `directionality_analysis.py` (`mantel_spearman`,
`partial_mantel_spearman`) and `ddg_vs_model_spearmanr.py` (`mantel`, model-vs-
$\Delta\Delta G$ comparison; imports the shared BH correction). Written as a
reproducible basis for a Methods section.

---

## 1. Notation and objects

All matrices are indexed by the same ordered set of the **20 standard amino
acids** (`AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'`), so every matrix is 20 × 20 and
row/column index *i* denotes the same residue in every matrix.

* **Model matrix** $M \in \mathbb{R}^{20\times20}$. $M_{ij}$ is the model's score
  for the substitution of residue $i$ by residue $j$ (a mean predicted
  stabilization / destabilization, or a BLOSUM62 log-odds score). $M$ is **not
  symmetric** for the `mean_pred_*` matrices. Destabilization matrices are
  **sign-flipped** ($M \leftarrow -M$) before testing so that, in all conditions,
  a larger entry has the same directional meaning.
* **Property-difference matrix** $D^{(p)} \in \mathbb{R}^{20\times20}$ for
  amino-acid property $p$ with per-residue values $x_p(\cdot)$:

$$
D^{(p)}_{ij} = x_p(j) - x_p(i) \quad \text{(signed)},
\qquad
\bigl|D^{(p)}_{ij}\bigr| = \bigl|x_p(j) - x_p(i)\bigr| \quad \text{(magnitude)} .
$$

  The signed form is **antisymmetric** ($D_{ij} = -D_{ji}$); the magnitude form is
  **symmetric**. This is deliberate: because the symmetric and antisymmetric parts
  of $M$ are orthogonal under the inner product used by the correlation, testing
  against the signed $D$ isolates the **directional (antisymmetric) component** of
  $M$, whereas testing against $|D|$ probes only its **symmetric** component. Raw
  (unnormalized) property values are used, since the rank statistic is invariant
  to monotone rescaling.
* **Property-type distance matrices** (used for the type-level analyses):
  for property type $t$ (hydrophobic / steric / electronic), residues are
  represented by their $z$-scored property vectors restricted to $t$, and
  $D^{(t)}_{ij}$ is either the **Euclidean** distance in that subspace or a
  **PCA-truncated Mahalanobis (whitened)** distance retaining the leading
  principal components that explain `pca_var = 0.95` of the block variance
  (whitened scores $U_{:,1:k}\sqrt{n-1}$, so Euclidean distance on them equals
  Mahalanobis distance restricted to the retained directions).

## 2. Entry set

Two entry sets are used, matched to the symmetry of the statistic:

| Analysis | Entries | Count |
|---|---|---|
| Per-property signed / magnitude tests (`signed_directionality_analysis.py`) | **ordered** off-diagonal pairs $\{(i,j): i \neq j\}$ | 380 |
| Property-type distance tests (`directionality_analysis.py`) | **unordered** pairs, upper triangle $\{(i,j): i<j\}$ | 190 |

The **diagonal is always excluded** (self-substitutions are not informative and
are set to 0 or NaN by construction). Ordered pairs are required whenever $M$ or
$D$ is asymmetric, since the antisymmetric information lives entirely in the
difference between $(i,j)$ and $(j,i)$; the upper triangle suffices when both
matrices are symmetric.

## 3. Test statistic

The statistic is the **Spearman rank correlation** between the vectorized entries
of the two matrices, computed as a Pearson correlation of mid-rank–transformed
vectors (ties receive average ranks):

$$
r_{\mathrm{obs}}
= \operatorname{corr}\Bigl( \operatorname{rank}\bigl(\mathrm{vec}(M)\bigr),\
                            \operatorname{rank}\bigl(\mathrm{vec}(D)\bigr) \Bigr).
$$

A Pearson variant (no rank transform) is available via `method='pearson'` and is
computed alongside the Spearman statistic in `analyze()`; all reported figures use
Spearman.

## 4. Permutation scheme

The 380 (or 190) entries are **not independent**: each amino acid appears in 19
pairs, so entries sharing a residue are correlated by construction, and any
parametric correlation test would be strongly anticonservative. The Mantel
procedure builds the null distribution by permuting the **objects** (amino acids)
rather than the entries.

For each of $B$ permutations:

1. Draw a uniform random permutation $\pi$ of the 20 amino-acid indices.
2. **Relabel one matrix jointly on rows and columns**: $M^{\pi} = M[\pi,\pi]$
   (`M[np.ix_(perm, perm)]`). The other matrix is held fixed.
3. Recompute the statistic $r^{(b)}$ between $M^{\pi}$ and the fixed matrix,
   using the identical entry set and rank transform.

Applying the *same* permutation to rows and columns is essential: it is exactly a
renaming of the amino acids, so it **preserves the internal dependency structure
of the matrix** (row/column marginal effects and the shared-residue correlation
among entries) while destroying only the correspondence between the two matrices.
This realizes the null hypothesis "$M$ and $D$ are unrelated given these 20
residues". Permuting entries individually, or permuting rows and columns
independently, would destroy the matrix structure and yield an invalid null.

## 5. p-value

A two-sided permutation p-value is computed by comparing absolute values, with
the observed configuration counted as one admissible arrangement:

$$
p = \frac{1 + \#\bigl\{\, b : |r^{(b)}| \ge |r_{\mathrm{obs}}| \,\bigr\}}{1 + B}.
$$

The $+1$ in numerator and denominator makes the test exact/valid (it prevents
$p = 0$ and guarantees the correct level). With $B = 4999$ the smallest attainable
p-value is $1/5000 = 2\times10^{-4}$.

## 6. Partial Mantel test

To ask whether a property type is associated with $M$ **beyond** what the other
types explain, a partial Mantel test (Smouse–Long–Sokal) is used. Let $a$, $b$ be
the vectorized entries of $M$ and $D^{(t)}$, and let $C$ be the matrix whose
columns are the rank-transformed vectorized entries of the remaining type
distances plus an intercept column. Define the residual-projection operator

$$
P = I - C\,(C^{\top}C)^{+}\,C^{\top},
$$

using the Moore–Penrose pseudoinverse for numerical stability. The partial
statistic is the Pearson correlation of the residualized ranks,

$$
r_{\mathrm{partial}}
= \operatorname{corr}\bigl(P\,\operatorname{rank}(a),\; P\,\operatorname{rank}(b)\bigr),
$$

i.e. only the component of each variable orthogonal to the controls contributes.
Significance uses the same permutation scheme as above, relabelling **only** the
$D^{(t)}$ matrix; $C$, $P$ and $P\,\operatorname{rank}(a)$ are fixed and computed
once, and $P\,\operatorname{rank}(b)$ is recomputed for each permutation.

## 7. Missing data

Some model matrices contain missing off-diagonal entries (substitution pairs
absent from the underlying dataset). These are handled by complete-case masking
on the vectorized entries. Two cases arise:

* When the **permuted matrix is the one carrying NaNs** (`signed_directionality_analysis.py`,
  where $M$ is relabelled), the finite mask is **recomputed inside every
  permutation**, because relabelling moves the missing entries. Failing to do so
  produces invalid (anticonservative) p-values.
* When the permuted matrix is fully observed (`directionality_analysis.py`, where
  the property matrix is relabelled), the mask is fixed across permutations.

A statistic is returned as NaN if fewer than 3 finite pairs remain.

## 8. Parameters and reproducibility

| Parameter | Value |
|---|---|
| Permutations $B$ | 4999 (1999 in `merged_importance_figures.py`) |
| RNG | NumPy PCG64 via `np.random.default_rng(seed)`, `seed = 0` |
| Correlation | Spearman (mid-ranks); Pearson computed in parallel |
| Entries | off-diagonal only; 380 ordered or 190 unordered |
| Tie handling | average ranks (`scipy.stats.rankdata`) |
| Sign convention | destabilization matrices negated before testing |
| Multiple testing | Benjamini–Hochberg FDR, $\alpha = 0.05$, family = one figure (§9) |
| Significance mark | single `*` if $q < 0.05$, else `ns` (no graded levels) |

A single RNG stream is threaded sequentially through all tests within a run, so
results are exactly reproducible from the seed, but individual tests are not
independently seeded (re-running a subset of tests in isolation reproduces the
same *statistics* but not the identical permutation draws).

## 9. Multiple testing

Each cell of each figure is a separate Mantel test. The Mantel procedure corrects
for the non-independence of amino-acid *pairs within* a single test; it does
nothing about the number of tests across a figure. Raw permutation p-values are
therefore adjusted by the **Benjamini–Hochberg (BH) step-up procedure**, and
figures report **FDR-adjusted q-values**, not raw p-values.

### 9.1 Procedure

For a family of $m$ tests with p-values $p_{(1)} \le \dots \le p_{(m)}$, the
adjusted values are

$$
q_{(i)} = \min_{k \ge i}\ \min\!\left(1,\ \frac{m}{k}\,p_{(k)}\right),
$$

i.e. $m p_{(i)}/i$ made monotone non-decreasing by a running minimum from the
largest p-value downwards, then clipped to $[0,1]$. A cell is marked significant
(a single asterisk `*`) when $q < \alpha$ with $\alpha = 0.05$; otherwise `ns`.
No graded significance levels are used. Implementation:
`benjamini_hochberg()` in `signed_directionality_analysis.py`, verified against
`scipy.stats.false_discovery_control(method='bh')` to $\sim10^{-16}$. Tests
returning a NaN statistic are passed through as NaN and **excluded from $m$**.

### 9.2 Family definition

The family is *all cells displayed in a single figure*, pooled across every
factor shown in that figure. BLOSUM62, where used as a visual baseline, is
removed before the correction so it does not inflate $m$.

| Figure | Factors pooled | Tests $m$ | $0.05/m$ | $B=4999$ sufficient? |
|---|---|---|---|---|
| Per-condition heatmap (`heatmap_spearman__*`) | 2 properties × 7 models × 2 difference types | 28 | $1.8\times10^{-3}$ | yes |
| Combined, 2 conditions (`heatmap_combined__stab_destab_all`) | + 2 conditions | 56 | $8.9\times10^{-4}$ | yes |
| Combined, 3 conditions (`heatmap_combined__all_core_surface`) | + 3 conditions | 84 | $6.0\times10^{-4}$ | yes |
| Model-vs-$\Delta\Delta G$ (`ddg_vs_model_spearmanr_heatmaps_T`) | 3 conditions × 6 models | 18 | $2.8\times10^{-3}$ | yes |
| 50-property grids (`property_grid_*`) | — | — | — | correlations only; no Mantel test, no significance marks |

Because each figure defines its own family, a test appearing in two figures
receives different q-values in each (e.g. the V14 / `all` / ThermoMPNN / signed
test is one of 84 in the combined figure and one of 28 in the per-condition
figure). For publication, one canonical family should be nominated per reported
claim and stated in the figure caption.

### 9.3 Choice of BH over Bonferroni

The tests are numerous and strongly positively dependent — property types are
mutually correlated, and the `all` / `core` / `surface` conditions are computed
over overlapping sets of mutations — which is the regime BH is designed for and
where Bonferroni would be severely underpowered. Under positive regression
dependency BH controls the FDR exactly. If a dependence-agnostic guarantee is
required, the Benjamini–Yekutieli variant is valid under arbitrary dependence at
the cost of a $\sum_{i=1}^{m} 1/i$ factor (≈ 4.5 for $m = 56$).

### 9.4 Interaction with permutation granularity

BH compares $p_{(i)}$ against $i\alpha/m$; the smallest such threshold is
$\alpha/m$, which must remain above the permutation resolution floor
$1/(B+1) = 2\times10^{-4}$, or the most significant tests cannot be resolved
finely enough to be declared significant. This holds for every family above
(final column). It would **not** hold if per-property Mantel tests were added to
the 50-property grids ($m = 7\times50\times3\times2 = 2100$, $\alpha/m =
2.4\times10^{-5}$), which would require $B \gtrsim 4\times10^{4}$ permutations.

### 9.5 Effect of the correction

The correction is non-destructive at the reported effect sizes. In the
model-vs-$\Delta\Delta G$ figure ($m = 18$), 15/18 cells remain significant; the
tightest surviving case moves from $p = 0.0102$ to $q = 0.0122$, and the three
non-significant cells ($r = 0.10$–$0.21$) were already non-significant before
adjustment. Twelve of the 18 tests sit at the permutation floor
($p = 2\times10^{-4} \rightarrow q = 4\times10^{-4}$).

### 9.6 Note on pooling difference types

The $|\Delta|$ and $\Delta$ columns interrogate orthogonal (symmetric vs.
antisymmetric) components of the same matrix and are therefore close to
independent, whereas conditions and properties are not. Pooling them into one
family is valid for BH but conflates two distinct questions (does *magnitude*
matter vs. does *direction* matter); defining one family per difference type is a
defensible alternative that halves $m$.

## 10. Assumptions and limitations

* **Exchangeability.** The null assumes the 20 amino-acid labels are exchangeable.
  The effective sample size is therefore the **20 residues**, not the 380 pairs —
  there are only $20!$ distinguishable relabellings, and no amount of structure in
  how $M$ was estimated increases the resolution of the test.
* **$M$ is treated as fixed.** The test asks whether $M$ and $D$ correspond given
  these 20 residues; it does not propagate estimation uncertainty in $M$ itself.
  A bootstrap over the data from which $M$ was estimated would address a different
  (and complementary) question.
* **Asymmetric generalization.** Classical Mantel is formulated for symmetric
  distance matrices on the upper triangle. Using all ordered off-diagonal pairs is
  a valid generalization here — joint row/column relabelling preserves
  exchangeability regardless of symmetry — and is what permits the directional
  (antisymmetric) analysis.
* **Resolution floor.** p-values are granular at $1/(B+1)$; see §11.

## 11. References

1. Mantel, N. The detection of disease clustering and a generalized regression
   approach. *Cancer Res.* **27**, 209–220 (1967).
2. Smouse, P. E., Long, J. C. & Sokal, R. R. Multiple regression and correlation
   extensions of the Mantel test of matrix correspondence. *Syst. Zool.* **35**,
   627–632 (1986).
3. Legendre, P. & Legendre, L. *Numerical Ecology* 3rd edn, Ch. 10 (Elsevier, 2012).
4. Phipson, B. & Smyth, G. K. Permutation p-values should never be zero.
   *Stat. Appl. Genet. Mol. Biol.* **9**, 39 (2010).
5. Benjamini, Y. & Hochberg, Y. Controlling the false discovery rate.
   *J. R. Stat. Soc. B* **57**, 289–300 (1995).
6. Benjamini, Y. & Yekutieli, D. The control of the false discovery rate in
   multiple testing under dependency. *Ann. Stat.* **29**, 1165–1188 (2001).
