# Trace a plot back to its interaction rows

Run the [six-cell example](quickstart.md) first. The same two MIF scores can be explored from the network itself. Each selectable edge has a mark ID, which locates the contributing rows even after saving and reloading the result.

![The two MIF scores have different receptor contributions.](_static/mif.svg)

## Identifiers in a saved result

pyccc trace schema 2 separates semantic identity from result state. The
identity contract is stored in every `.pyccc` archive and `*.trace.json`
sidecar:

```text
identity schema          2
canonicalization         pyccc-canonical-v2
hash                     SHA-256
Unicode normalization    NFC
finite float encoding    IEEE-754 hexadecimal
missing values           one explicit typed sentinel
```

## Three row identities

`CCCResult` recomputes four identity columns when it is constructed, prepared,
traced, or saved:

- `biological_row_key` hashes the semantic fields that are present among
  `dataset`, `sample`, `condition`, `source`, `target`, `ligand`, `receptor`
  and `pathway`. Scores and arbitrary metadata do not enter this key.
- `row_content_hash` hashes every non-identity column. Consequently score,
  p/q-value, or metadata changes describe a new row state.
- `row_instance_id` appends an occurrence number to the content hash. Exact
  duplicate records therefore remain separate and their multiplicity is
  retained.
- `row_id` is a compatibility alias of `row_instance_id`; new code should use
  the explicit name.

Row order and column order do not change the identity multiset. A new
plot-unrelated metadata column leaves `biological_row_key` unchanged but
changes `row_content_hash`, `row_instance_id`, the result fingerprint, and
result-state-specific mark versions. Exact duplicates are indistinguishable
records: their occurrence suffixes express multiplicity, not an intrinsic
ordering among identical copies.

Canonical scalars are typed. Strings and column names use NFC normalization;
booleans and integers do not collide; finite floats use `float.hex()`;
positive/negative infinity cannot collide with strings; missing values,
timestamps, timedeltas, sequences, sets and mappings have explicit tags.
Hash collisions between unequal canonical payloads are detected within a
table and fail closed.

## Semantic marks and mark versions

Each prepared mark has:

- `semantic_mark_id`, derived from view type, row-affecting filters,
  aggregation formula, grouping key and canonicalization version;
- `mark_version_id`, derived from the semantic mark plus the exact result
  fingerprint;
- `mark_id`, retained as a compatibility alias of `mark_version_id`.

Thus a pathway bar remains the same *semantic* bar after a score update, while
its concrete result-state version changes. `PreparedTraceView` similarly
exposes `semantic_view_id`, `view_version_id`, and the compatibility alias
`view_id`.

The three currently registered preparation methods are:

- `result.prepare_network_edges()`;
- `result.prepare_pathway_bars()`;
- `result.prepare_lr_bubbles()`.

Each returns a backend-neutral `marks` table and an extensible `mapping` table.
The mapping includes row semantic/content/instance identities plus
`parent_id`, `coefficient`, and `role`. The serialized view also stores
`parent_results` and a machine-readable `transformation.steps` list. Direct
aggregates use coefficient `1.0`; signed contrasts and weighted multi-parent
views can use the same schema without discarding sign, weight, or parent
identity.

```python
view = result.prepare_network_edges(
    pathway=["TGFb"],
    significant_only=True,
)
mark_id = view.marks.loc[0, "mark_id"]

selection = result.trace(mark_id)
selection.rows                  # exact row instances, duplicates retained
selection.contributions         # parent, coefficient, role per instance
selection.filters
selection.formula
selection.transformation        # machine-readable transform steps
selection.parent_results
selection.inference_parameters
```

The result fingerprint covers the canonical interaction multiset, analysis
context, metadata, and provenance. Provenance records the interaction input,
software/dependency environment, and—when `compute_communication()` is
used—fingerprints of the selected AnnData expression state and LR table.

## Start from a rendered primitive

Renderer bindings are implemented for the three registered view types:
network edges, pathway bars and LR bubbles. They let a user start from the
artist, point, layer row or static element that was selected instead of first
locating a row in `view.marks`.

Matplotlib edges and bars carry `gid=mark_id` and are pickable. Bubble
collections carry one mark ID per point. A GUI pick can be connected directly
to `result.trace()`:

```python
axis = cp.net_circle(result)

def inspect(selection, event):
    display(selection.rows)
    print(selection.filters, selection.formula)

pyccc.enable_matplotlib_trace(axis, result, callback=inspect)
```

`trace_matplotlib_pick(result, event)` provides the same resolution for an
existing pick event.

Plotly places `mark_id` in `customdata[0]` for every populated heatmap cell,
bar or bubble. Its hover template exposes the ID, and a browser/Jupyter/Dash
click payload can be resolved directly:

```python
selection = pyccc.trace_plotly_event(result, clickData)
```

For plotnine, `mark_id` is mapped to the otherwise unused `label` aesthetic.
It survives scale/stat processing in the post-build layer data:

```python
plot = cg.bubble(result)
marks = pyccc.plotnine_built_primitives(plot)
mark_id = pyccc.plotnine_mark_id(
    plot,
    layer_index=marks[0].geometry["layer_index"],
    row_index=marks[0].geometry["row_index"],
)
selection = result.trace(mark_id)
```

The runnable example is
[`examples/rendered_mark_trace.py`](https://github.com/cheneyyu/pyccc/blob/v1.0.0/examples/rendered_mark_trace.py).

## Static SVG, PDF and report locators

`save_figure`, `save_ggplot`, `save_interactive_html` and
`save_cellchat_report` add a versioned `rendered_primitives` section to the
normal trace sidecar. Each record stores renderer, view type, mark label,
primitive path, page, panel and geometry.

- SVG elements carry both `id=mark_id` and
  `data-pyccc-mark-id=mark_id`; multi-point collections have per-point
  elements. `trace_svg_element(result, element)` resolves a parsed XML/DOM
  element.
- PDF does not expose a portable object model. Its sidecar stores page, panel,
  visible mark label and a bounding box in exported-page fractions.
- Plotly HTML retains the mark in the artifact's `customdata`, while the
  sidecar records curve/point or heatmap row/column indices.
- plotnine records the built layer/row address together with the exported
  static geometry.

```python
archive = pyccc.load_render_trace_sidecar(
    "network.pdf.trace.json",
    result=restored,
)
primitive = archive.select(
    renderer="matplotlib",
    page=1,
    panel="axes-1",
    mark_label="fibroblast → myeloid",
)
selection = primitive.trace(restored)

# Page-fraction coordinates from a PDF viewer are also accepted.
primitive = archive.select_at(page=1, x=0.46, y=0.72)
```

The renderer records contain only JSON data, not live renderer objects, and
therefore remain queryable after the original Python session ends.

## Archive schema and migration

`result.to_file("analysis.pyccc")` writes archive format 2, a ZIP container
with:

- `manifest.json`: result context, provenance, identity contract, registered
  trace-storage references and checksums;
- `interaction_schema.json`: column names, dtypes and categorical metadata;
- `interactions.jsonl`: one row array per line.
- `trace_views.jsonl`, `trace_marks.jsonl`, and `trace_mapping.jsonl`:
  independently checked, streaming trace metadata and mappings.

JSON Lines is written incrementally rather than materializing a nested
whole-table or whole-mapping JSON object in the manifest. The reader validates
all payload hashes and restores the dtype schema. Archive format 1
(`interactions.json`) remains readable.
During migration, legacy row IDs are mapped by exact legacy content and
legacy `mark_id` lookup remains available. A legacy mark cannot retroactively
acquire a true cross-state semantic identity, so it is explicitly tagged
`semantic-mark-legacy-*` and its transformation records the migration.
Unknown future schema/canonicalization/hash versions fail closed.

```python
result.to_file("analysis.pyccc")

# another process
restored = pyccc.CCCResult.from_file("analysis.pyccc")
selection = restored.trace(mark_id)
```

## Sidecar compatibility and file movement

Sidecar schema 2 defines a **compatible result** as exact equality of the full
result fingerprint. Subsets and supersets are not accepted, even if all
referenced row IDs happen to exist. The identity contract and each registered
view are validated before registration.

For at most 50,000 mapping entries the mapping remains in the JSON sidecar.
Larger mappings are streamed to
`<artifact>.trace.json.mapping.jsonl.gz`; the main JSON stores its basename,
schema, entry count and SHA-256. Artifact, JSON sidecar and mapping companion
must then be moved or copied together. A missing, truncated or modified
companion fails closed.

```python
restored.load_trace_sidecar("network.pdf.trace.json")
```

With the default `verify_artifact=True`, the artifact named by the sidecar
must exist in the same directory and its SHA-256 must match. Moving or copying
artifact and sidecar together works. Renaming only one file, omitting the
artifact, editing the artifact, or pairing the sidecar with a different result
fails closed. For deliberate mapping-only recovery when the visual artifact
is unavailable, callers must explicitly opt out:

```python
pyccc.load_trace_sidecar(
    "network.pdf.trace.json",
    result=restored,
    verify_artifact=False,
)
```

This checksum is an integrity match, not a digital signature or proof of
origin.

Matplotlib, plotnine and Plotly preparation routes share the same mark table
and mapping. Renderer-specific primitive lookup is serialized in the renderer
extension of the same sidecar schema.
