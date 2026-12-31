# API reference

Use `import pyccc as pc` for scoring, comparison and sequence workflows.
For figures, import `pyccc.plotting`, `pyccc.ggplot` or `pyccc.interactive`.
The [gallery](plotting_gallery.md) pairs each plot with its calling code.

```{contents} On this page
:local:
:depth: 1
```

## Top-level API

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

.. automodule:: pyccc.importers
   :members:

.. automodule:: pyccc.derived_trace
   :members:
```

## Differential Analysis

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

.. automodule:: pyccc.interface_prior
   :members:
```

## Ligand-Receptor Databases

```{eval-rst}
.. automodule:: pyccc.database
   :members:

.. automodule:: pyccc.lr_resources
   :members:

.. automodule:: pyccc.training_data
   :members:
```

## DB-Free Prediction

```{eval-rst}
.. automodule:: pyccc.dbfree_candidates
   :members:

.. automodule:: pyccc.sequence
   :members:

.. automodule:: pyccc.lr_alignment
   :members:

.. automodule:: pyccc.lr_metric_workflow
   :members:

.. automodule:: pyccc.embeddings
   :members:

.. automodule:: pyccc.pair_features
   :members:

.. automodule:: pyccc.roles
   :members:

.. automodule:: pyccc.lr_prediction
   :members:

.. automodule:: pyccc.density
   :members:

.. automodule:: pyccc.spatial_validation
   :members:
```

## Matplotlib Plotting

```{eval-rst}
.. automodule:: pyccc.render_trace
   :members:

.. automodule:: pyccc.plotting
   :members:
```

## Plotnine Plotting

```{eval-rst}
.. automodule:: pyccc.ggplot
   :members:
```

## Interactive Plotting

```{eval-rst}
.. automodule:: pyccc.interactive
   :members:
```

## Export and Reports

```{eval-rst}
.. automodule:: pyccc.cellchat_bridge
   :members:

.. automodule:: pyccc.liana_bridge
   :members:

.. automodule:: pyccc.report
   :members:
```
