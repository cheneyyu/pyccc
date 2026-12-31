# API reference

After `import pyccc as pc`, call `pc.compute_communication(...)` to obtain a
{py:class}`~pyccc.CCCResult`. The [quickstart](quickstart.md) names this object `result`.

| Task | Python entry points |
| --- | --- |
| [Load interactions](lr_resources.md) | {py:func}`~pyccc.load_lr_table`, {py:func}`~pyccc.load_cellchatdb` |
| [Score cell populations](analysis.md) | {py:func}`~pyccc.compute_communication`, {py:meth}`result.network() <pyccc.CCCResult.network>` |
| [Trace an edge to its pairs](traceability.md) | {py:meth}`result.prepare_network_edges() <pyccc.CCCResult.prepare_network_edges>`, {py:meth}`result.trace() <pyccc.CCCResult.trace>` |
| Save and reopen a result | {py:meth}`result.to_file() <pyccc.CCCResult.to_file>`, {py:meth}`CCCResult.from_file() <pyccc.CCCResult.from_file>` |
| [Compare conditions](comparisons_v3.md) | {py:func}`~pyccc.audit_expression_scale`, {py:func}`~pyccc.compare_samples`, {py:func}`~pyccc.compare_communication` |
| [Trace a contrast](derived_traceability.md) | {py:func}`~pyccc.prepare_condition_contrast`, {py:meth}`DerivedTraceResult.trace() <pyccc.DerivedTraceResult.trace>` |
| [Match proteins with BLASTP](sequence_alignment.md) | {py:func}`~pyccc.load_protein_fasta`, {py:func}`~pyccc.align_lr_sequences` |
| [Rank pairs with ESM C](dbfree_ccc.md) | {py:func}`~pyccc.predict_lr_dbfree`, {py:func}`~pyccc.compute_dbfree_communication` |

```{contents} On this page
:local:
:depth: 1
```

(top-level-api)=
## Public names in `pyccc`

Classes and functions are listed alphabetically here and by module below.

```{eval-rst}
.. automodule:: pyccc
   :members:
   :undoc-members:
```

## Analysis

```{eval-rst}
.. automodule:: pyccc.analysis
   :members:

.. automodule:: pyccc.patterns
   :members:

.. automodule:: pyccc.expression
   :members:
```

## Tracing scores and figures

Use {py:meth}`~pyccc.CCCResult.trace` with a mark ID from a prepared view.
For a comparison, call {py:meth}`~pyccc.DerivedTraceResult.trace` on the
contrast to recover rows from both conditions.

```{eval-rst}
.. automodule:: pyccc.derived_trace
   :members:

.. automodule:: pyccc.render_trace
   :members:
```

(differential-analysis)=
## Sample comparisons and donor summaries

Use {py:func}`~pyccc.compare_samples` for two AnnData objects or
{py:func}`~pyccc.compare_communication` for two existing results.

```{eval-rst}
.. automodule:: pyccc.diff
   :members:

.. automodule:: pyccc.scaling
   :members:

.. automodule:: pyccc.donors
   :members:

.. automodule:: pyccc.direction
   :members:

.. automodule:: pyccc.receivers
   :members:
```

## Spatial contacts and validation

The package exports `interface_prior.build_reference` and
`interface_prior.pool_reference` as {py:func}`~pyccc.build_contact_reference`
and {py:func}`~pyccc.pool_contact_reference`.

```{eval-rst}
.. automodule:: pyccc.interface_prior
   :members:

.. automodule:: pyccc.spatial_validation
   :members:
```

(ligand-receptor-databases)=
## Ligand–receptor resources

```{eval-rst}
.. automodule:: pyccc.database
   :members:

.. automodule:: pyccc.lr_resources
   :members:

.. automodule:: pyccc.training_data
   :members:
```

## Protein sequences and reference alignment

```{eval-rst}
.. automodule:: pyccc.sequence
   :members:

.. automodule:: pyccc.lr_alignment
   :members:
```

(db-free-prediction)=
## Candidate generation and sequence ranking

See the [sequence guide](sequence.md) for the inputs required by the
bundled model and by a separately trained ranker.

```{eval-rst}
.. automodule:: pyccc.dbfree_candidates
   :members:

.. automodule:: pyccc.embeddings
   :members:

.. automodule:: pyccc.roles
   :members:

.. automodule:: pyccc.pair_features
   :members:

.. automodule:: pyccc.lr_prediction
   :members:

.. automodule:: pyccc.density
   :members:

.. automodule:: pyccc.lr_metric_workflow
   :members:
```

(matplotlib-plotting)=
## Matplotlib

The [plot gallery](plotting_gallery.md) includes examples for each backend.

```{eval-rst}
.. automodule:: pyccc.plotting
   :members:
```

(plotnine-plotting)=
## Plotnine

```{eval-rst}
.. automodule:: pyccc.ggplot
   :members:
```

(interactive-plotting)=
## Interactive plots and HTML export

```{eval-rst}
.. automodule:: pyccc.interactive
   :members:
```

(export-and-reports)=
## CellChat and LIANA import, export and reports

```{eval-rst}
.. automodule:: pyccc.importers
   :members:

.. automodule:: pyccc.cellchat_bridge
   :members:

.. automodule:: pyccc.liana_bridge
   :members:

.. automodule:: pyccc.report
   :members:
```
