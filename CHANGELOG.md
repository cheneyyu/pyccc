# pyCCC 1.0.0

## Analysis

- Trace a network edge, pathway bar or ligand–receptor bubble to its source rows. Save the result as a `.pyccc` archive to keep the trace across sessions.
- Import CellChat and LIANA interaction tables with their original score definitions. Inspect the source rows on each side of a condition contrast.
- Compare cell populations on a common expression scale, summarize contributions by donor and rank receiver populations. Missing permutation tests remain identifiable.
- Rank protein pairs with ESM C embeddings or retrieve directed reference matches with a local BLASTP search. The two kinds of evidence can be inspected separately.
- Use tissue contact frequencies to rank candidate interfaces and inspect spatial enrichment.

## Documentation

The [quickstart](docs/quickstart.md) uses six synthetic cells to explain why equal pathway scores can have different receptor contributions. The [gallery](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html) connects plots to their Python calls. The [sequence guide](docs/sequence.md) covers model inputs, reference matching and interpretation.

## Installation and compatibility

Python 3.10 or later is required. The base package supports the offline example. The [installation guide](docs/installation.md) lists optional extras. The bundled animal model requires an explicit animal species hint. BLASTP matching requires local NCBI BLAST+ executables. See the [archive guide](docs/traceability.md) before reusing saved marks with changed input data.
