# Trace a plot back to its interaction rows

## Compare the two MIF edges

Open `mif.pyccc` from the [six-cell example](quickstart.md). The two edges
from T cells have the same total score. To compare their receptor contributions,
select both edges in the MIF network and trace each one by its `mark_id`.

### 1. Select the edges

```python
import numpy as np
import pandas as pd
import pyccc as pc

result = pc.CCCResult.from_file("mif.pyccc")
view = result.prepare_network_edges(pathway="MIF")
edges = view.marks.query("source == 'T'").set_index("target")
```

### 2. Recover the interaction rows

`result.trace()` returns a `TraceSelection`. For this network, the sum of
`prob` across the selected rows equals the edge score. Check each sum before
rounding the values for display.

```python
scores = {}
for target in ["B", "Monocyte"]:
    edge = edges.loc[target]
    selection = result.trace(edge["mark_id"])
    rows = selection.rows
    assert np.isclose(rows["prob"].sum(), edge["value"])
    scores[target] = rows.groupby("receptor")["prob"].sum()

print(pd.DataFrame(scores).round(3).to_string())
```

```text
                B  Monocyte
receptor
CD74_CD44   0.500     0.667
CD74_CXCR4  0.667     0.500
```

In these synthetic data, CD74–CXCR4 contributes more to the B cell score,
whereas CD74–CD44 contributes more to the monocyte score. Both edges sum to
1.167 after rounding. These scores describe expression of the ligand and
receptor complexes. They do not establish receptor activation.

### 3. Inspect the calculation

```python
selection = result.trace(edges.loc["B", "mark_id"])
print(selection.formula)
print(selection.filters)
```

Use `selection.inference_parameters` for the scoring settings and
`selection.transformation` for the operations that produced the displayed
value. `selection.parent_results` identifies the input results.
`selection.contributions` records how each row enters the calculation,
including its coefficient and role. See
[condition contrasts and signaling roles](derived_traceability.md) for
examples where a row carries a negative sign or contributes twice.

## Start from a rendered primitive

A mark is a displayed value, such as a network edge, pathway bar or
ligand–receptor bubble. The plotting backend associates the drawn object
with its mark ID. In an interactive Matplotlib session, select an edge to
print its interaction rows.

```python
import matplotlib.pyplot as plt
import pyccc.plotting as cp

axis = cp.net_circle(result, pathway="MIF")

def inspect_edge(selection, event):
    print(selection.rows[["source", "target", "ligand", "receptor", "prob"]])

connection = pc.enable_matplotlib_trace(axis, result, callback=inspect_edge)
```

Call `plt.show()` to display the figure in an interactive script. To export
the same figure, save it before closing the window.

| Backend | How to identify a mark |
| --- | --- |
| Matplotlib | Edges and bars store the mark ID in `gid`. Bubble collections store one ID per point. Pass a pick event to `pc.trace_matplotlib_pick(result, event)`. |
| Plotly | Each populated point or cell stores its ID in `customdata[0]`. Pass the click payload to `pc.trace_plotly_event(result, clickData)`. |
| plotnine | The built layer retains the ID in `label`. Use `pc.plotnine_built_primitives(plot)` to inspect layer and row indices, then `pc.plotnine_mark_id(plot, layer_index=i, row_index=j)` to retrieve the ID. |

The [rendered mark example](https://github.com/cheneyyu/pyccc/blob/v1.0.0/examples/rendered_mark_trace.py)
includes all three backends.

## Static SVG, PDF and report locators

When a figure has registered marks, `save_figure()`, `save_ggplot()`,
`save_interactive_html()` and `save_cellchat_report()` write a
`*.trace.json` file alongside it. This file, called a sidecar, records
the mark IDs and their positions. The following example retrieves the
T cell to B cell edge by its label on the first page of a PDF.

```python
pdf = cp.save_figure(axis.figure, "network.pdf", also_svg=False)
plt.close(axis.figure)

restored = pc.CCCResult.from_file("mif.pyccc")
archive = pc.load_render_trace_sidecar(f"{pdf}.trace.json", result=restored)
edge = archive.select(renderer="matplotlib", page=1, mark_label="T → B")
selected = edge.trace(restored)
assert selected.rows.equals(selection.rows)
```

`archive.select()` requires exactly one match. If a label appears in several
panels, specify `panel` as well. The `rendered_primitives` records contain
the renderer, view type, label, object path, page, panel and geometry.

- **PDF and reports.** `archive.select_at(page=1, x=x, y=y)` takes fractions
  of the page width and height measured from the lower left. If several
  bounding boxes contain the point, the smallest one takes precedence.
- **SVG.** A marked element carries `id` and `data-pyccc-mark-id`.
  Pass the parsed element to `pc.trace_svg_element(result, element)`.
  Each point in a collection has its own element.
- **Plotly HTML.** The sidecar stores curve and point indices or heatmap
  row and column indices. The HTML retains the ID in `customdata`.
- **plotnine.** The sidecar stores the built layer and row indices
  together with the exported geometry.

## Identifiers in a saved result

An identifier can refer to a biological interaction, an exact record or a
displayed value. Choose the identifier according to what must remain stable
when the analysis changes.

### Three row identities

| Column | What it identifies |
| --- | --- |
| `biological_row_key` | The combination of available `dataset`, `sample`, `condition`, `source`, `target`, `ligand`, `receptor` and `pathway` fields. |
| `row_content_hash` | All columns except the identity columns, including scores, P values, adjusted P values and row metadata. |
| `row_instance_id` | One occurrence of a record. An occurrence number appended to the content hash preserves exact duplicates. |

`row_id` is an alias for `row_instance_id`. Reordering rows or columns
preserves the set of IDs and their counts. The suffixes of identical
records distinguish copies within a table without assigning a biological
order. Adding a metadata column changes the content and instance IDs
but leaves the biological key unchanged.

Identity schema 2 uses SHA-256 and `pyccc-canonical-v2`. Strings and
column names use Unicode NFC. Finite floats use `float.hex()`. Type tags
distinguish booleans, integers, infinities, missing values, timestamps,
timedeltas and containers. Missing values share a single typed representation.
The reader rejects unsupported identity schemes. If two different records
in one table produce the same hash, pyCCC raises an error.

### Semantic marks and mark versions

`prepare_network_edges()`, `prepare_pathway_bars()` and
`prepare_lr_bubbles()` return a `PreparedTraceView`. Its `marks` table
contains displayed values. Its `mapping` table links them to row IDs,
`parent_id`, `coefficient` and `role`. Direct sums use a coefficient of 1.
The serialized view includes `parent_results` and `transformation.steps`.

- `semantic_mark_id` identifies the view type, filters that affect row
  selection, aggregation formula, grouping key and canonicalization version.
- `mark_version_id` combines that identity with the result fingerprint.
  `mark_id` is its compatibility alias.
- A view has corresponding `semantic_view_id` and `view_version_id`
  fields. `view_id` is an alias for `view_version_id`.

Updating a score can preserve the semantic ID of a pathway bar while
changing its version. The fingerprint covers all interaction rows and their
multiplicities, analysis context, metadata and provenance. Provenance
includes the software environment and input records. For
`compute_communication()`, it also includes fingerprints of the selected
AnnData expression data and ligand–receptor table.

## Archive schema and migration

`result.to_file("analysis.pyccc")` writes a ZIP archive in format 2.
`pc.CCCResult.from_file("analysis.pyccc")` checks the stored hashes and
restores the column types and registered views.

| Archive entry | Contents |
| --- | --- |
| `manifest.json` | Analysis context, provenance, identity settings, references to trace files and checksums. |
| `interaction_schema.json` | Column names, data types and categorical metadata. |
| `interactions.jsonl` | One array per interaction row. |
| `trace_views.jsonl`, `trace_marks.jsonl`, `trace_mapping.jsonl` | View definitions, marks and row mappings for registered views. |

The writer streams JSON Lines entries. The reader also accepts format 1
archives containing `interactions.json`. It matches legacy rows by their
original content and preserves lookup by the old `mark_id`. Migrated marks
carry the prefix `semantic-mark-legacy-*` because their original identifiers
cannot establish identity across result versions. The transformation
records the migration.

## Sidecar compatibility and file movement

Keep the figure and its sidecar together with their original filenames.
For more than 50,000 mapping entries, also copy
`<artifact>.trace.json.mapping.jsonl.gz`. The sidecar records the companion
filename, schema, entry count and SHA-256 checksum. Smaller mappings remain
in the sidecar.

`restored.load_trace_sidecar("network.pdf.trace.json")` verifies the figure
by default. Sidecar schema 2 requires the full result fingerprint to match.
A subset or superset of the interaction rows fails this check even when
it contains all rows used in the figure.

If the figure is unavailable, use
`pc.load_trace_sidecar("network.pdf.trace.json", result=restored, verify_artifact=False)`
to recover the mapping. This option bypasses the figure check only. A missing
or damaged mapping companion still prevents loading. Checksums detect
changes to files but do not authenticate their origin.
