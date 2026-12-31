# Trace a difference between conditions

A change in a pathway score can come from either side of a comparison.
Use a condition contrast to recover the interactions in each condition, or
trace a signaling role to the edges that determine it.

## Two-parent condition contrast

`prepare_condition_contrast()` accepts two independently fingerprinted
`CCCResult` objects. It returns a `DerivedTraceResult` whose internal standard
`CCCResult` stores exact copies of both parents' source rows. These copies keep
the parent result fingerprint and the upstream `row_instance_id`.

```python
contrast = pyccc.prepare_condition_contrast(
    treated,
    control,
    label_a="treated",
    label_b="control",
    value="prob",
    by=("source", "target"),
)

axis = pyccc.plot_condition_contrast(contrast)
mark_id = contrast.marks.query(
    "source == 'fibroblast' and target == 'myeloid'"
).iloc[0]["mark_id"]
selection = contrast.trace(mark_id)
```

`selection.contributions` contains one record per source-row contribution:

- `parent_id` identifies the fingerprinted parent and condition role;
- `upstream_row_instance_id` identifies the row in that parent;
- `coefficient` is `+1` for condition A and `-1` for condition B;
- `role` is `condition_a` or `condition_b`.

The machine-readable transformation DAG has separate parent-selection and
aggregation nodes followed by a signed-contrast node:

```text
select A -> aggregate A --\
                           -> delta = value_A - value_B
select B -> aggregate B --/
```

This is a real two-parent transformation. It is not reconstructed from an
already merged differential table.

The derived result uses the normal archive contract:

```python
contrast.to_file("contrast.pyccc")
restored = pyccc.DerivedTraceResult.from_file("contrast.pyccc")
restored.trace(mark_id)
```

## Signaling-role points

`prepare_signaling_roles()` constructs one point per cell-group/pathway
combination:

```python
view = pyccc.prepare_signaling_roles(result)
axis = pyccc.plot_signaling_roles(result, view)
selection = result.trace(view.marks.loc[0, "mark_id"])
```

Its machine formula is:

```text
outgoing = sum(score where source == group)
incoming = sum(score where target == group)
total = outgoing + incoming
```

The transformation DAG includes a role-fanout node. An autocrine row therefore
appears twice in `selection.contributions`, once as `outgoing` and once as
`incoming`, while `selection.rows` returns the unique source-row instance once.
This distinction prevents a many-to-many contribution mapping from silently
losing role multiplicity.

Both Matplotlib renderers bind mark identity to the concrete bar or scatter
point. `save_figure()` writes the normal SVG/PDF primitive locator and trace
sidecar, and `.pyccc` archives restore the same mapping in a fresh process.

## Explicit visual-surface boundary

`traceability_coverage_matrix()` returns the machine-readable coverage table
used by the software documentation and manuscript source data. Network edges,
pathway bars, LR bubbles, condition contrasts, and signaling-role points have
registered source-row mappings. Heatmaps, spatial views, reports, and
signaling-pattern/river views are marked `partial` or `no` where their
normalization denominators, spatial graph lineage, report-level transforms,
or factorization/flow transformations are not yet represented.

The runnable example is
[`examples/derived_trace_views.py`](https://github.com/cheneyyu/pyccc/blob/v1.0.0/examples/derived_trace_views.py).
