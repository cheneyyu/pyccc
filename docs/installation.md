# Install pyCCC 1.0

Use Python 3.10 or later. In a terminal, create an isolated environment
and install the release wheel.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "https://github.com/cheneyyu/pyccc/releases/download/v1.0.0/pyccc-1.0.0-py3-none-any.whl"
```

In Windows PowerShell, activate the environment with
`.\.venv\Scripts\Activate.ps1`. Check the version in the environment that
will run your analysis.

```bash
python -c "import pyccc; print(pyccc.__version__)"
```

The expected output is `1.0.0`. The [quickstart](quickstart.md) scores six
synthetic cells, traces one edge and saves the result. It works offline after
installation, without R or a GPU.

## Downloads

The [1.0 release](https://github.com/cheneyyu/pyccc/releases/tag/v1.0.0)
includes the wheel, source archive and offline documentation.
The updated `pyccc-1.0.0-handbook.zip` includes the sequence workflows
and examples. Extract the archive and open `index.html` in a browser. To install from the tagged source with Git,
run

```bash
python -m pip install "git+https://github.com/cheneyyu/pyccc.git@v1.0.0"
```

## Optional features

Install extras in the same environment. For example, to add Plotly and
plotnine, run

```bash
python -m pip install "pyccc[interactive,ggplot] @ https://github.com/cheneyyu/pyccc/releases/download/v1.0.0/pyccc-1.0.0-py3-none-any.whl"
```

| Extra | Use |
| --- | --- |
| `interactive` | Interactive Plotly views and HTML export |
| `ggplot` | Plotnine graphics with `pyccc.ggplot` |
| `omnipath` | Fetch ligand–receptor records from OmniPath |
| `liana` | Run LIANA from Python. Reading an existing LIANA table works with the base package. |
| `predict` | Protein embeddings and experimental sequence ranking with ESM C, PyTorch and LightGBM |
| `dev` | Run tests with pytest in a source checkout |
| `docs` | Build the documentation with Sphinx and MyST |

## Data and external programs

- **Interaction tables.** Pass a local DataFrame or use `pc.load_lr_table("pairs.tsv")`
  after `import pyccc as pc`. The first call to `pc.load_cellchatdb("human")`
  downloads and caches the database. To use a local copy, pass
  `path="CellChatDB.human.rda"`.
- **Sequence alignment.** [Reference matching](sequence_alignment.md) requires
  the NCBI BLAST+ programs `blastp` and `makeblastdb` on your `PATH`. It works
  with the base Python package and local protein sequences.
- **Sequence ranking.** The `predict` extra installs Python dependencies.
  Computing new ESM C embeddings also requires access to the corresponding
  model weights. Precompute or cache them before working offline.
