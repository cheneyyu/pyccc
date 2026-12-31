# Compare communication scores across samples

For a comparison between conditions, use the same expression units, gene
identifiers, cell types and interaction definitions. For example, normalize
counts to 10,000 per cell using full-library totals, then apply `log1p` before
selecting signaling genes. A common scale cannot correct batch effects or
confounding between condition and donor.

## See how a single value changes the comparison

In these synthetic samples, MIF and its two receptor subunits are identical
across conditions. Only the largest CCL4 value differs. Its partner CCR5 is
silent. Run the following blocks in order or substitute your own AnnData
objects and interaction table.

```python
import numpy as np
import pandas as pd
from anndata import AnnData
import pyccc as pc

def sample(peak):
    x = np.zeros((80, 5))
    x[:40, 0] = 2
    x[40:, 1:3] = 3
    x[0, 3] = peak
    data = AnnData(x)
    data.var_names = ["MIF", "CD74", "CD44", "CCL4", "CCR5"]
    data.obs["cell_type"] = ["T"] * 40 + ["Monocyte"] * 40
    data.obs["donor_id"] = ["D1", "D2"] * 40
    return data

treated, control = sample(8), sample(4)
lr = pd.DataFrame({
    "ligand": ["MIF", "CCL4"],
    "receptor": ["CD74_CD44", "CCR5"],
    "pathway": ["MIF", "CCL"],
})
```

## Fit the reference once

CellChat-style scoring divides the relevant expression values by their
maximum. Inspect the gene that sets the maximum before comparing networks.

```python
samples = {"treated": treated, "control": control}
audit = pc.audit_expression_scale(samples, lr)
print(audit[["maximum", "max_gene", "n_at_max", "shared_scale"]])
divisor = float(audit.shared_scale.iloc[0])

options = dict(label_a="treated", label_b="control", score_method="cellchat",
               aggregate="tri_mean", align_groups="strict", min_pct=0.0)
local = pc.compare_samples(treated, control, "cell_type", lr, **options)
fit = pc.compare_samples(treated, control, "cell_type", lr,
                         expression_scale=divisor, **options)
for comparison in (local, fit):
    print(comparison.pathway_changes[["pathway", "prob_a", "prob_b", "delta_prob"]])
```

With separate divisors of 8 and 4, MIF scores are **0.158** in the treated
sample and **0.429** in the control. Using 8 for both gives **0.158** in each.
The first sample is the numerator for fold changes. `delta_prob` is the first
score minus the second. Strict alignment requires matching ordered cell types.

For a single contrast, `shared_scale=True` fits the maximum across the two
samples. For several contrasts, fit it once across your reference panel and
pass the same `expression_scale` each time. Use only one of these options.
Both require `score_method="cellchat"`. Use matching cofactor settings in
the audit and the scoring call. Record the divisor, gene panel and preprocessing.
Changing the divisor can alter relative scores through saturation and cofactors.
Changing which edges pass a filter can also change the set of scores being summed.

## Account for donors

```python
summary = pc.donor_communication(
    treated, "cell_type", "donor_id", lr, expression_scale=divisor,
    min_cells=20, complete=True,
)
print(summary.cell_counts)
print(summary.included.sum())
print(summary.network.pathway_summary())
```

Subset the data to one condition first. Within each donor and cell type, pyCCC computes the arithmetic mean and fraction of cells expressing each gene. It averages each quantity across eligible donors with equal weights before evaluating complex and interaction scores. This estimates the network of the average expression profile. Averaging donor-specific networks targets another quantity. Complete coverage uses the same donors for every selected cell type. An incomplete design can be retained by setting `complete=False`, which changes the donor population across cell types. The return value includes individual summaries for audit. No cell-level hypothesis test is run. For between-condition inference use independent donors as the sampling units and honor pairing, covariates and study design.

## Rescale individual archived scores

The example below rescales the control result from its original maximum of
4 to the common maximum of 8. It reproduces the control scores in `fit`.

```python
refitted = pc.rescale_hill_scores(
    local.b.interactions["prob"], source_scale=audit.loc["control", "maximum"],
    target_scale=divisor,
)
np.testing.assert_allclose(refitted, fit.b.interactions["prob"])
```

Use individual, unsaturated Hill scores. With unchanged exponent n, the log odds of the Hill term shift by 2n times the log of the old divisor divided by the new divisor. This requires a ligand and a receptor summary that each scale linearly. For modifiers outside that transform supply both positive source multipliers and nonnegative target multipliers. Set `coreceptor_ratio` to the target divided by the original coreceptor product inside the transform. Otherwise recompute from expression. A pathway sum, a blank entry or a thresholded table cannot reconstruct missing scores. Do not use transported scores to invent P values.

## Prioritize receivers given the ligand

```python
ranking = pc.rank_receivers(summary.mean, lr, relative=True, smoothing=0.1)
print(ranking[ranking.ligand == "MIF"].sort_values("rank"))
```

The relative option normalizes each receptor chain to its mean over the fixed receiver panel, adds smoothing, then takes a geometric mean within each complex and an arithmetic mean across distinct available complexes. With `relative=False` use the original expression scale and sum the alternatives. A silent complex or unmeasured chain is counted explicitly. No available complex gives a missing score. This diagnostic is conditional on the ligand being supplied and has no sender term. Transcript detection alone does not establish surface expression or response.

## Use a separate spatial reference

This independent example estimates which contact between cell types
contributes most to the local CXCL12–CXCR4 expression product. The labels and
coordinates describe a small synthetic reference. The target needs only cell
type means and abundances.

```python
import numpy as np
import pandas as pd
import pyccc as pc

types = ["Fibroblast", "T", "B"]
labels = np.repeat(types, 3)
coords = np.array([(i, j) for i in range(3) for j in range(3)])
ref = pc.pool_contact_reference([pc.build_contact_reference(labels, coords)])
means = pd.DataFrame({"CXCL12": [3, 0, 0], "CXCR4": [0, 2, 3]}, index=types)
counts = pd.Series([30, 20, 10], index=types)
pairs = pd.DataFrame({"pair_id": ["P1"], "ligand": ["CXCL12"], "receptor": ["CXCR4"]})
out = pc.rank_contact_mass(means, counts, pairs, ref, top_k=1)
print(out[["sender", "receiver", "fraction", "covered"]])
```

Supply at least seven observations and two spatial coordinates per observation.
For multiple sections, call `build_contact_reference` separately on each, then
pool the results. `fraction` is the predicted share of total mass for that
molecular pair across all distinct cell type combinations. A tied rank can
return several interfaces. A pair with zero total mass has undefined fractions
and appears only when `top_k=None`.

Use a shared cell taxonomy, one coordinate system per reference section and one row per physical unit. Check duplicate IDs and coordinates. For each molecular pair this separate analysis ranks directed interfaces between distinct cell types. It multiplies the product of mean expressions by estimated cell counts and a reference enrichment of proximity. Unseen interfaces receive a neutral factor and a false coverage flag. Sampling that enriches selected cells can distort target counts. Use an independent tissue composition estimate where available. Results concern summed local transcript products. They do not measure biochemical affinity, secretion or signaling.

## Permutations and missing tests

Sparse, nonnegative trimean permutations on the CPU reuse ordered values across label draws when the input is supported and Numba is available. The same divisor is used in the observation and all permutations. The optimization does not change the randomization unit. Cell-type permutations within donors can test enrichment within a condition. Testing a difference between conditions requires a donor-level design.

In bridge format 2, missing tests are blank in the TSV and `pval_available` distinguishes them from measured zero. R stores 1 in the numerical slot and records unavailable rows in the single-object options. Counts and weights in this visualization bridge describe all exported scores. For older files lacking this flag, recover the original P values or mark them unavailable. Some earlier exports used zero for missing values. Keep the included R helpers and the bridge tables together.

## Check whether two archived scores can change order

Use `audit_hill_direction` when you have positive scores and modifier counts, but lack the original expression summaries. Pair each positive interaction with its exact counterpart by sender, receiver, interaction and model. Order the two arms by the original expression divisor. The smaller divisor can belong to either condition.

```python
import pandas as pd
import pyccc as pc

edges = pd.DataFrame({
    "score_low": [0.1, 0.1],
    "score_high": [0.075, 0.075],
    "ratio": [1.2, 1.2],
    "co_A_n": [0, 0], "co_I_n": [0, 1],
    "agonist_n": [0, 0], "antagonist_n": [0, 0],
})
checked = pc.audit_hill_direction(edges, hill=1.0, kh=0.5)
assert checked.decision.tolist() == ["reverse", "unresolved"]
```

`ratio` is the larger original divisor divided by the smaller one. The result bounds the first score after changing its divisor to the larger value. The second score stays fixed. Enter the number of activating and inhibitory co-receptor genes, agonist genes and antagonist genes from the interaction catalogue. Use the same count for both endpoints of an outer modifier. The function applies that count twice. Conservative upper counts covering both arms widen the bounds. A single possible inhibitor makes the second example ambiguous. Measure the missing modifier summaries or refit unresolved cases.

For an unmodified edge subtract the log odds of the second score from those of the first, using base two. Dividing that difference by twice the Hill exponent gives the critical log2 divisor ratio. The margin is the critical log2 ratio minus the observed log2 ratio. A positive margin predicts a larger first score under a common divisor. For modified edges this simple rule is unavailable.

Use unrounded positive scores from homogeneous summaries, identical Hill settings for the signal and its modifiers, and an expression maximum in each arm. The calculation assumes the product form of CellChat-style cofactors. Exclude spatial weights, population factors, thresholded zeros and other multipliers. The returned bounds concern mathematical ordering at fixed support. They have no confidence level. Changes to the support or cell populations need a separate evaluation.

### Bound a pathway or network total

For a known panel of matched positive edges, add the lower limits and the upper limits separately. Compare the resulting interval with the larger-divisor arm’s fixed total. A majority of reversing edges can coexist with a stable total. Retain unresolved edges in the calculation.

```python
edges["sender"] = ["T", "B"]
edges["receiver"] = ["Mono", "Mono"]
edges["interaction"] = ["pair_1", "pair_2"]
keys = ["sender", "receiver", "interaction"]
total = pc.audit_hill_sum(edges, edge_keys=keys)
print(total[["original_ratio", "shared_ratio_min", "shared_ratio_max", "decision"]])
```

Use a single pair of conditions with the same orientation throughout each call. Pass one pathway at a time for pathway-specific estimates. The original and shared ratios use the smaller-divisor arm as numerator. Reversing the orientation inverts and interchanges the two limits. A shared direction requires the entire interval to lie on one side of equality. Changing membership or recalculating selection requires separate data.

### Optional summary bounds

Archive the largest group expression summary after dividing by the original maximum. For example, if every normalized gene summary is at most 0.25 in the smaller-divisor arm, record that upper bound for both endpoints.

```python
edges["bound"] = 0.25
checked = pc.audit_hill_direction(edges, summary_caps=("bound", "bound"))
narrower = pc.audit_hill_sum(edges, edge_keys=keys, summary_caps=("bound", "bound"))
assert narrower.shared_ratio_max.item() <= total.shared_ratio_max.item()
```

For a separate upper bound per cell type, supply two column names in sender and receiver order. Include the entire measured panel, including all modifiers, and the same aggregation procedure used to compute each score. Round upper bounds upward if necessary. An underestimated bound can invalidate a decision even if the feasibility check passes. Leave this option unset when evidence for the tighter range is unavailable.
