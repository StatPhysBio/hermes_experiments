# Directionality analysis — partial Spearman ρ and how it handles collinearity

This document explains the **partial Spearman correlation** used in
[`directionality_analysis.py`](directionality_analysis.py) to ask a directional
question — *do amino-acid pairs with higher model-matrix values tend to have
larger differences in a given property type?* — while controlling for the fact
that the property types are themselves correlated. The companion regression
write-up is in [`property_importance_methods.md`](property_importance_methods.md).

---

## 1. Setup

* $M \in \mathbb{R}^{20\times20}$ — a model's symmetric substitution /
  (de)stabilization matrix. We use its **upper triangle**: the $\binom{20}{2}=190$
  unordered off-diagonal amino-acid pairs $(a,b)$.
* For each property type $t \in \{\text{electronic}, \text{hydrophobic},
  \text{steric}\}$, a per-pair **dissimilarity** in that type's standardized
  subspace:

$$
D_t(a,b) = \sqrt{\sum_{p \in G_t} \bigl(\tilde x_{a,p} - \tilde x_{b,p}\bigr)^2}.
$$

Flattening the upper triangles gives three predictor vectors
$\mathbf d_{\text{elec}}, \mathbf d_{\text{hydro}}, \mathbf d_{\text{steric}}
\in \mathbb{R}^{190}$ and one response vector $\mathbf m \in \mathbb{R}^{190}$.

We work with **Spearman** (rank) correlation because the claim is monotonic
("higher → higher"), not linear, and because model matrices live on very
different scales. Let $R(\cdot)$ denote the rank transform (average ranks for
ties). All quantities below are computed on ranked vectors
$\mathbf m^R = R(\mathbf m)$, $\mathbf d_t^R = R(\mathbf d_t)$.

---

## 2. The problem: marginal correlation is confounded by collinearity

The **marginal** Spearman correlation

$$
\rho_t = \operatorname{corr}\bigl(\mathbf m^R,\ \mathbf d_t^R\bigr)
$$

answers "are $M$ and type-$t$ distances associated?" — but the three
$\mathbf d_t$ are **correlated with one another** (a pair of residues that differ
a lot sterically often also differs electronically/hydrophobically). Concretely,
in this data the pairwise rank correlations among the type distances are large.

So a big $\rho_{\text{steric}}$ can arise in two very different ways:

1. steric differences genuinely track $M$; **or**
2. steric differences merely *co-vary* with hydrophobic/electronic differences,
   and it is the latter that track $M$ — steric is just "riding along."

The marginal correlation cannot tell these apart. This is the same
collinearity confound that made individual regression weights untrustworthy,
now showing up in a correlation.

---

## 3. Partial Spearman ρ: definition

The **partial** correlation isolates the association between $M$ and one type
*after removing everything the other types can linearly explain*. For type $t$,
let the controls be the other two type-distance vectors,
$\mathbf C = [\mathbf d_{t'}^R,\ \mathbf d_{t''}^R,\ \mathbf 1]$ (ranked, plus an
intercept column).

**Step 1 — residualize both sides on the controls.** Regress the ranked response
and the ranked predictor on the controls and keep the residuals:

$$
\mathbf r_M = \mathbf m^R - \mathbf C\,\hat\beta_M, \qquad
\mathbf r_t = \mathbf d_t^R - \mathbf C\,\hat\beta_t,
$$

where $\hat\beta = (\mathbf C^\top \mathbf C)^{-1}\mathbf C^\top(\cdot)$ is the
least-squares fit. Equivalently, using the **residual-projection matrix**

$$
P = I - \mathbf C\,(\mathbf C^\top \mathbf C)^{-1}\mathbf C^\top,
\qquad
\mathbf r_M = P\,\mathbf m^R,\quad \mathbf r_t = P\,\mathbf d_t^R .
$$

$P$ is the orthogonal projector onto the subspace **orthogonal to the controls**.
Multiplying by $P$ literally subtracts the part of each vector that lies in the
span of the other two type-distances.

**Step 2 — correlate the residuals.**

$$
\boxed{\ \rho_{t\,\mid\,\text{others}}
= \operatorname{corr}\bigl(\mathbf r_M,\ \mathbf r_t\bigr)
= \frac{\mathbf r_M^\top \mathbf r_t}
       {\lVert \mathbf r_M\rVert\,\lVert \mathbf r_t\rVert}\ }
$$

In code, $P$ and $\mathbf r_M$ are computed **once** (the controls and $M$ are
fixed); only $\mathbf r_t$ changes, which is what makes the permutation test
below cheap. (For a single control this reduces to the familiar closed form
$\rho_{t\mid c} = (\rho_{tc\,\text{-adjusted}})$; the projector form generalizes
it to *several* controls at once, which is what we need here — two controls.)

---

## 4. Why this handles the collinearity problem

The key is what $P$ does geometrically. Write each ranked distance vector as

$$
\mathbf d_t^R = \underbrace{\widehat{\mathbf d_t^R}}_{\text{explainable by the other types}}
\;+\; \underbrace{\mathbf r_t}_{\text{the part unique to } t}.
$$

- $\widehat{\mathbf d_t^R} = (I-P)\,\mathbf d_t^R$ is the component of type-$t$
  variation that the other two types can reproduce — i.e. the **shared,
  collinear** part.
- $\mathbf r_t = P\,\mathbf d_t^R$ is the component of type-$t$ variation that is
  **orthogonal to the other types** — variation that is genuinely *specific* to
  type $t$ and cannot be mimicked by the others.

The partial correlation uses **only $\mathbf r_t$**. So it measures whether the
*type-specific* part of the distances — the part no other type shares — still
tracks $M$. If type $t$'s marginal signal was purely borrowed from a correlated
neighbor, then $\mathbf r_t$ carries none of that borrowed signal and
$\rho_{t\mid\text{others}} \to 0$. If type $t$ has its own, independent directional
relationship with $M$, it survives.

This is exactly the fix for the confound in §2:

| | shared (collinear) variance | unique variance |
|---|---|---|
| **marginal $\rho_t$** | counted (inflates/borrows) | counted |
| **partial $\rho_{t\mid\text{others}}$** | **removed** | counted |

Symmetrically, $M$ is also residualized ($\mathbf r_M$), so any part of $M$
already accounted for by the other types is not double-counted. The comparison
is thus "**type-$t$-specific distance** vs. **the part of $M$ not explained by the
other types**."

**Interpretation rule of thumb**

- $\rho_t$ large **and** $\rho_{t\mid\text{others}}$ large → a robust,
  type-specific directional association (e.g. `hermes_py_050` steric).
- $\rho_t$ large **but** $\rho_{t\mid\text{others}}\approx 0$ → the marginal
  association was collinearity/borrowing, not specific to $t$ (e.g. several
  models' hydrophobic signal collapses once steric is controlled for).

Caveat: partialling assumes the controls' influence is (rank-)linear, and it
answers a *conditional* question. A type with genuine but fully-shared influence
will show a small partial ρ — that is correct behavior (you cannot attribute
shared variance to one type), not a defect.

---

## 5. Significance: partial **Mantel** permutation test

The 190 pairs are **not independent** — each amino acid appears in 19 pairs — so
the usual correlation p-value is invalid (badly anti-conservative). We therefore
assess significance with a **Mantel** permutation that respects the matrix
structure:

1. Compute the observed statistic $\rho_{t\mid\text{others}}$.
2. Repeat $N$ times ($N=4999$): draw a random permutation $\pi$ of the 20 amino
   acids, **relabel the type-$t$ distance matrix** jointly on rows and columns,
   $D_t \mapsto D_t[\pi,\pi]$, re-extract its upper triangle, residualize with the
   **same fixed** $P$, and recompute the partial correlation against the fixed
   $\mathbf r_M$.
3. Two-sided p-value:

$$
p = \frac{1 + \#\{\,|\rho^{(\text{perm})}| \ge |\rho^{(\text{obs})}|\,\}}{1 + N}.
$$

Permuting whole amino-acid labels (not individual pairs) preserves the
dependency structure of a distance matrix, so the null correctly represents "no
association between $M$ and type-$t$ distances beyond what the other types
explain." The controls and $\mathbf r_M$ are held fixed while only $D_t$ is
relabelled, which is the standard partial-Mantel construction (Smouse–Long–Sokal).

---

## 6. A *different* collinearity: **within** a property type

Sections 2–5 deal with collinearity *between* the three types — the partial
correlation removes it. But there is a second collinearity, **within** each type:
a type has ~15–18 properties that are themselves strongly correlated (steric
mean $|{\rm corr}|\approx0.44$; the 50 properties have effective rank ~15–20). Does
that inflate the scores the way it inflated the regression coefficients?

**Not in the same way.** Each type is collapsed to a *single fixed scalar* $D_t$
*before* any statistic is computed — there is no fitted per-property coefficient,
so there is no credit-splitting / variance-inflation mechanism, and the Mantel
permutation p-values remain valid whatever $D_t$ is. Two regimes:

- **Perfectly collinear properties → no effect.** If two properties are
  identical, $D_t = \sqrt{\Delta_1^2+\Delta_2^2}=\sqrt2\,|\Delta_1|$, a constant
  rescaling. Spearman ρ is invariant to monotonic rescaling of $D_t$, so a
  duplicated descriptor changes ρ by **exactly zero**. (A real advantage of using
  a rank correlation on an aggregate versus per-property coefficients.)
- **Partially collinear properties → a metric *tilt*.** Correlated-but-not-
  identical descriptors don't merely rescale $D_t$; they rotate the effective
  direction of the distance toward whichever sub-axis is sampled by the most
  descriptors. Euclidean distance implicitly **up-weights the most redundantly
  measured direction** of the type. So a large $\rho_t$ might reflect "$M$ tracks
  *that over-represented* sub-axis," not the type as a whole. This **biases** the
  estimate up or down (depending on alignment with $M$); it is not a p-value
  problem, but it is an interpretation problem.

### 6.1 The whitened (Mahalanobis) distance

To neutralize the tilt, replace the Euclidean distance with a **Mahalanobis**
distance within each type,

$$
D_t(a,b) = \sqrt{\Delta_{ab}^\top\,\Sigma_t^{-1}\,\Delta_{ab}},
\qquad \Delta_{ab} = x_a - x_b,
$$

where $\Sigma_t$ is the covariance of type $t$'s properties across the 20 amino
acids. $\Sigma_t^{-1}$ **de-correlates** the block, so every *independent*
dimension contributes equally and redundant descriptors no longer dominate.

A raw inverse is unstable here (20 amino acids, ~15–18 properties $\Rightarrow$
$\Sigma_t$ near-singular), so we use **PCA-truncated whitening**: keep the top-$k$
principal components explaining `pca_var` (default 95%) of the block's variance,
standardize each to unit variance, and take Euclidean distance on those. Using
the SVD $X_t^{c}=U S V^\top$ of the centered type block, the whitened coordinates
of the kept components are

$$
Z = U_{:,1:k}\,\sqrt{n-1},
\qquad
D_t(a,b) = \lVert z_a - z_b\rVert ,
$$

which equals the Mahalanobis distance restricted to the reliable directions.
Truncation discards the tiny eigenvalues that a full inverse would explode. This
is the exact analogue of the PCA-regression trick, applied to the *distance*
instead of the *coefficients*. Choose it with `distance='mahalanobis'` in
[`directionality_analysis.py`](directionality_analysis.py); `distance='euclidean'`
is the untilted-but-collinearity-weighted default.

### 6.2 Use it as a robustness check

Report both. If a type's sign and significance survive under **both** the
Euclidean and the whitened distance, the directional claim does not depend on how
many descriptors happen to represent that type — the strongest form of the
statement. The script emits `directionality_distance_robustness.png` (Euclidean ρ
vs whitened ρ for every model×type); points on the $y=x$ line are robust.

Empirically the check matters: **steric and electronic associations sit on the
diagonal (robust)**, whereas several **hydrophobic** associations collapse toward
zero under whitening (e.g. `neg_ddg` hydrophobic marginal $\rho$: $0.35^{***}\to
0.07^{\text{ns}}$; `thermompnn`: $0.20^{*}\to-0.01^{\text{ns}}$). The hydrophobic
block — the most redundant, with 18 descriptors — had its Euclidean ρ inflated by
within-type collinearity; whitening reveals that inflation. `hermes_py_050`'s
steric signal, by contrast, stays strong and significant under both
($\rho=0.71\to0.53$, partial $0.69\to0.47$, both $^{***}$), so that conclusion is
solid.

---

## 7. Summary

- **Marginal Spearman ρ** answers "is $M$ associated with type-$t$ distance?" but
  is confounded because the three type-distances are collinear (*between*-type).
- **Partial Spearman ρ** projects out the other types first ($P\,\mathbf d_t^R$),
  so it uses only the variance **unique** to type $t$, and correlates it with the
  part of $M$ the other types don't explain. Shared/collinear variance is
  removed, so a surviving partial ρ is a defensible statement of a *type-specific*
  directional relationship.
- **Within-type** collinearity does not inflate the statistic (no fitted
  coefficient; rank-invariant to duplicate descriptors) but *tilts* the Euclidean
  distance metric. The **whitened (Mahalanobis / PCA-truncated) distance** removes
  the tilt; agreement between the two distances is a robustness check.
- **Partial Mantel** supplies a valid p-value under the non-independence of
  amino-acid pairs.

## References

- Mantel, N. (1967). "The detection of disease clustering and a generalized
  regression approach." *Cancer Research*, 27(2), 209–220. *(Original Mantel
  test.)*
- Smouse, P. E., Long, J. C. & Sokal, R. R. (1986). "Multiple regression and
  correlation extensions of the Mantel test of matrix correspondence."
  *Systematic Zoology*, 35(4), 627–632. *(Partial Mantel test.)*
- Legendre, P. & Legendre, L. (2012). *Numerical Ecology* (3rd ed.), Elsevier —
  Ch. 10, partial correlations and (partial) Mantel tests.
