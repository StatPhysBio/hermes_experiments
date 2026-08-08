# Property-importance analysis — methods & math

This document explains the regression pipeline in
[`property_importance_analysis.py`](property_importance_analysis.py): how each
model's amino-acid substitution matrix is explained by amino-acid **property
differences**, how the learned weights are made interpretable, and how we measure
the **collective importance of each property type** (electronic / hydrophobic /
steric).

---

## 1. Data and notation

* 20 amino acids, indexed $a, b \in \{1,\dots,20\}$.
* Each model provides a **substitution matrix** $M \in \mathbb{R}^{20\times20}$
  (`model_df`). $M_{ab}$ is the model's (symmetric) score for substituting
  amino acid $a \leftrightarrow b$. The diagonal $M_{aa}$ is defined to be $0$
  (self-substitution) and is excluded.
* Each amino acid $a$ has $P = 50$ physico-chemical **properties** $x_{a,p}$,
  $p = 1,\dots,50$, partitioned into three disjoint **types**:

$$
\mathcal{T} = \{\text{electronic},\ \text{hydrophobic},\ \text{steric}\},
\qquad
\{1,\dots,50\} = \bigsqcup_{t\in\mathcal{T}} G_t .
$$

### 1.1 Property normalization

Each property column is standardized (`norm_type='zscore'`) across the 20 amino
acids before anything else:

$$
\tilde{x}_{a,p} = \frac{x_{a,p} - \mu_p}{\sigma_p},
\qquad
\mu_p = \tfrac{1}{20}\sum_a x_{a,p},\quad
\sigma_p = \operatorname{std}_a(x_{a,p}).
$$

Missing property values are mean-imputed ($\tilde x=0$ after z-scoring), so no
amino acid is dropped for a missing property.

### 1.2 Property-difference features

For each property $p$ we form a $20\times20$ **difference matrix**

$$
D^{(p)}_{ab} = \bigl|\tilde{x}_{a,p} - \tilde{x}_{b,p}\bigr|.
$$

(The absolute value is toggled by `use_abs`; it makes the feature symmetric and
zero on the diagonal, matching $M$.)

### 1.3 Design matrix

We regress over the **off-diagonal** substitutions only. Let $\Omega = \{(a,b):
a\neq b\}$ index them (up to $380$ ordered pairs). Stacking:

$$
X \in \mathbb{R}^{n\times 50}, \quad X_{(ab),\,p} = D^{(p)}_{ab};
\qquad
y \in \mathbb{R}^{n},\quad y_{(ab)} = M_{ab}.
$$

**NaN handling (minimum exclusion).** A pair $(a,b)$ is kept iff its target and
*all* 50 features are finite:

$$
\text{keep }(a,b)\iff \bigl(\,\text{finite}(y_{ab})\,\bigr)\ \wedge\
\bigwedge_{p}\text{finite}(X_{(ab),p}).
$$

This is complete-case (listwise) deletion: it drops the *fewest* rows that still
leave a fully-observed design matrix with all 50 properties retained. In
practice only a handful of rows drop, and they come from missing entries in $M$
(some models lack certain substitution pairs), not from the properties.

---

## 2. The linear model

We model each substitution score as an intercept plus a weighted sum of property
differences:

$$
\boxed{\ \hat{y}_{ab} = \beta_0 + \sum_{p=1}^{50} w_p\, D^{(p)}_{ab}\ }
\qquad\Longleftrightarrow\qquad
\hat{y} = \beta_0 \mathbf{1} + X w .
$$

One weight $w_p$ per property. Three estimators are available via `method`.

### 2.1 OLS (`method='ols'`)

$$
w^{\text{OLS}} = \arg\min_{w,\beta_0}\ \lVert y - \beta_0\mathbf 1 - Xw\rVert_2^2 .
$$

Solved with `np.linalg.lstsq` on $[X\,|\,\mathbf 1]$ (intercept column dropped
when `fit_intercept=False`).

### 2.2 Ridge (`method='ridge'`)

Features are standardized to $Z$ (columns mean-0, std-1) so the penalty is
applied fairly, and the intercept is never penalized:

$$
b^{\text{ridge}} = \arg\min_b\ \lVert (y-\bar y) - Zb\rVert_2^2 + \alpha\lVert b\rVert_2^2
= \bigl(Z^\top Z + \alpha I\bigr)^{-1} Z^\top (y-\bar y).
$$

Weights are mapped back to original feature units, $w_p = b_p/\sigma_p^{(X)}$, so
ridge weights stay comparable to OLS/PCA. $\alpha$ is `ridge_alpha`.

### 2.3 PCA / principal-component regression per type (`method='pca'`)

Within **each type block** $Z_{G_t}$ we take the SVD, keep the top $k_t$
components explaining `pca_var` (e.g. 95%) of that block's variance, regress $y$
on the retained scores, and **project the coefficients back** to the original
per-property space:

$$
Z_{G_t} = U_t S_t V_t^\top,\quad
V_{t,k} = \text{first }k_t\text{ columns of }V_t,\quad
w_{G_t} = \tfrac{1}{\sigma^{(X)}_{G_t}}\, V_{t,k}\, b_t .
$$

This removes redundant within-type directions (the collinear ones), so the
returned $w$ lives in a lower-dimensional subspace but still has length 50 and is
plottable. It is *principal-component regression* applied blockwise.

### 2.4 Goodness of fit

$$
R^2 = 1 - \frac{\sum_{ab}(y_{ab}-\hat y_{ab})^2}{\sum_{ab}(y_{ab}-\bar y)^2}.
$$

---

## 3. Making the weights interpretable — target normalization (Option A)

**The problem.** The property features are z-scored (comparable), but each
model's target $M$ lives on its *own* scale (e.g. BLOSUM log-odds vs. predicted
$\Delta\Delta G$; observed ranges differ by an order of magnitude). So a weight
$w_p$ has different units per model, and magnitudes are **not** comparable across
models.

**The fix.** Standardize the target over the same off-diagonal, NaN-filtered
entries used in the fit (`normalize_target='zscore'`):

$$
y \leftarrow \frac{y - \bar y}{\operatorname{std}(y)} .
$$

Because $X$ is also standardized, each $w_p$ becomes a **standardized regression
coefficient**:

> a 1 SD change in property-difference $p$ shifts the target by $w_p$ of its own
> standard deviations, *holding the other properties fixed*.

These are dimensionless and comparable across properties and models. Centering
the target only makes sense **with an intercept**, so we set
`fit_intercept=True`; with both $X$ and $y$ centered the intercept is ~0 and, as
a bonus, the earlier negative-$R^2$ artifacts (from forcing the fit through the
origin on shifted data) disappear. `normalize_target='std'` divides by the std
without centering, if you prefer to preserve the meaningful zero and keep
`fit_intercept=False`.

### 3.1 Why standardized coefficients are *not* clean feature importance

The phrase "holding the other properties fixed" is the catch. $w_p$ is a
**partial** effect, and under collinearity (within a type the mean $|{\rm corr}|$
reaches ~0.44, with some pairs ~0.97) this is unstable:

* a genuinely relevant property can receive a *small* $w_p$ because a correlated
  neighbor absorbed the credit (small weight $\ne$ unimportant);
* credit is split arbitrarily among correlated features, so individual weights
  reshuffle between similar models (this is exactly the bootstrap instability
  measured by `compare_methods`).

Hence individual per-property bars should be read as *standardized effects*, not
as importances — **which is why we aggregate to the type level.**

---

## 4. Collective importance of each property type (Shapley / LMG)

We want one number per type $t$: how much of the explained variance the whole
block $G_t$ collectively accounts for, **crediting correlation between types
fairly**.

### 4.1 Subset fit

For any subset of types $S \subseteq \mathcal{T}$, fit OLS using only the
features in those types and record its $R^2$:

$$
\phi(S) = R^2\ \text{of the model using columns}\ \bigcup_{t\in S} G_t,
\qquad \phi(\varnothing) = 0 .
$$

$\phi$ is well defined and stable even under *within*-type collinearity, because
collinearity affects the coefficients, not the achievable fit $R^2$.

### 4.2 Shapley value

The importance of type $t$ is its Shapley value — the average marginal $R^2$ gain
from adding $t$, over all orderings of the types. With $m=|\mathcal{T}|=3$:

$$
\boxed{\ 
\text{Imp}(t) = \sum_{S \subseteq \mathcal{T}\setminus\{t\}}
\frac{|S|!\,\bigl(m-|S|-1\bigr)!}{m!}\ \bigl[\phi(S\cup\{t\}) - \phi(S)\bigr]\ }
$$

Equivalently, averaging over all $m!$ permutations $\pi$ of the types and letting
$\text{Pre}_\pi(t)$ be the types before $t$ in $\pi$:

$$
\text{Imp}(t) = \frac{1}{m!}\sum_{\pi}
\bigl[\phi(\text{Pre}_\pi(t)\cup\{t\}) - \phi(\text{Pre}_\pi(t))\bigr].
$$

This is the **LMG / Shapley-regression** decomposition of $R^2$
([Lindeman, Merenda & Gold 1980](#references); [Lipovetsky & Conklin 2001](#references);
[Grömping 2006](#references)), here applied to *groups* of predictors (property
types) rather than individual predictors. With only 3 types it is exact and
cheap: $2^3=8$ distinct subset fits (memoized), averaged over $3! = 6$ orderings.

### 4.3 Key properties

* **Efficiency (additivity).** The parts sum to the whole:

$$
\sum_{t\in\mathcal{T}} \text{Imp}(t) = \phi(\mathcal{T}) = R^2_{\text{full}} .
$$

  (Verified numerically: e.g. `hermes_py_050` gives
  electronic 0.274 + hydrophobic 0.218 + steric 0.435 = 0.927 = full $R^2$.)
* **Symmetry / fair sharing.** Variance jointly explainable by two correlated
  types is split evenly between them (averaging over orderings), so
  between-type correlation does not arbitrarily favor whichever block "goes
  first."
* **Order-independence.** Unlike sequential (Type-I) $R^2$, the result does not
  depend on the order in which blocks are entered.

The stacked-bar figure `property_type_importance.png` shows $\text{Imp}(t)$ per
model; each stack's height is the model's full $R^2$.

---

## 5. Outputs

| File | Content |
|------|---------|
| `property_importance_weights.png` | Per-property standardized weights $w_p$, one subplot per model, shared y-axis, colored by type. |
| `property_type_importance.png` | Shapley $R^2$ share per property type, stacked per model (stack height = full $R^2$). |
| `method_comparison.png` | OLS vs. ridge vs. PCA: fit quality ($R^2$) vs. weight instability (mean bootstrap std of $w$). |
| `property_importance_weights.csv` | The learned weights. |

## 6. How to read the results

1. **Type-level importance (`property_type_importance.png`)** — the trustworthy
   "feature importance." Robust to the within-type collinearity you were worried
   about, and additive to $R^2$.
2. **Per-property weights** — read as *standardized partial effects*; comparable
   across models thanks to Option A, but don't over-interpret a single bar among
   correlated properties.
3. **Method comparison** — use it to pick an estimator: ridge ≈ OLS in fit but
   more stable weights; PCA is most stable but sacrifices some $R^2$.

## 7. Key parameters (`__main__`)

| Name | Meaning |
|------|---------|
| `norm_type` | property-column normalization (`zscore` recommended) |
| `use_abs` | use $\lvert\Delta x\rvert$ as the difference feature |
| `normalize_target` | target scaling: `zscore` (Option A), `std`, or `None` |
| `fit_intercept` | include $\beta_0$ (should be `True` with `zscore` target) |
| `method` | `ols` / `ridge` / `pca` |
| `ridge_alpha` | L2 strength for ridge |
| `pca_var` | variance kept per type for PCA |

---

## References

The property-type importance is the **Shapley value applied to $R^2$ as the
characteristic function**, with each property type treated as a single player (a
grouped/coalitional variant of the LMG method). The tightest citations for the
method as used here are Lipovetsky & Conklin (2001) for the Shapley-regression
idea and Grömping (2006) for the LMG formulation and implementation.

**Foundational**

- Shapley, L. S. (1953). "A value for n-person games." In H. W. Kuhn & A. W.
  Tucker (eds.), *Contributions to the Theory of Games, Vol. II*, Annals of
  Mathematics Studies 28, Princeton University Press, pp. 307–317. *(Original
  Shapley value and its axioms: efficiency, symmetry, etc.)*

**Shapley value for regression / $R^2$ decomposition (closest to this method)**

- Lipovetsky, S. & Conklin, M. (2001). "Analysis of regression in game theory
  approach." *Applied Stochastic Models in Business and Industry*, 17(4),
  319–330. *(Canonical "Shapley regression": frames the $R^2$-share problem as a
  cooperative game.)*
- Lindeman, R. H., Merenda, P. F. & Gold, R. Z. (1980). *Introduction to
  Bivariate and Multivariate Analysis.* Scott, Foresman, Glenview, IL. *(The
  "LMG" method — averaging sequential $R^2$ over all orderings of regressors;
  equals the Shapley value when players are individual predictors.)*
- Kruskal, W. (1987). "Relative importance by averaging over orderings."
  *The American Statistician*, 41(1), 6–10.

**Practical / review (recommended starting points)**

- Grömping, U. (2006). "Relative importance for linear regression in R: the
  package `relaimpo`." *Journal of Statistical Software*, 17(1), 1–27. *(Makes
  the LMG = Shapley connection explicit; practical implementation.)*
- Grömping, U. (2007). "Estimators of relative importance in linear regression
  based on variance decomposition." *The American Statistician*, 61(2), 139–147.
- Chevan, A. & Sutherland, M. (1991). "Hierarchical partitioning."
  *The American Statistician*, 45(2), 90–96. *(Closely related additive
  $R^2$-decomposition.)*

**Variance-based / modern ML context**

- Owen, A. B. (2014). "Sobol' indices and Shapley value." *SIAM/ASA Journal on
  Uncertainty Quantification*, 2, 245–251. *(Shapley for variance-based
  importance.)*
- Lundberg, S. M. & Lee, S.-I. (2017). "A unified approach to interpreting model
  predictions." *Advances in Neural Information Processing Systems (NeurIPS) 30*.
  *(SHAP; the modern Shapley-for-feature-importance line — attributes
  predictions rather than $R^2$, but conceptually related.)*
