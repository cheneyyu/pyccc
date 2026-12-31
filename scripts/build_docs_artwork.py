"""Regenerate the MIF illustration from the quickstart. Run with pyCCC and Node 18+."""
from pathlib import Path
import json
import subprocess

import numpy as np
import pandas as pd
from anndata import AnnData

import pyccc as pc

adata = AnnData(np.array([[4, 0, 0, 0], [0, 4, 4, 1], [0, 4, 1, 4]] * 2, dtype=float))
adata.var_names = ["MIF", "CD74", "CD44", "CXCR4"]
adata.obs["cell_type"] = ["T", "Monocyte", "B"] * 2
lr = pd.DataFrame({"ligand": "MIF", "receptor": ["CD74_CD44", "CD74_CXCR4"], "pathway": "MIF"})
result = pc.compute_communication(adata, "cell_type", lr, score_method="cellchat")
edges = result.prepare_network_edges(pathway="MIF").marks
data = {}
for receiver in ("Monocyte", "B"):
    edge = edges.query("source == 'T' and target == @receiver").iloc[0]
    rows = result.trace(edge.mark_id).rows
    assert len(rows) == 2 and np.isclose(rows.prob.sum(), edge.value)
    data[receiver] = rows.set_index("receptor").prob.to_dict()

subprocess.run(
    ["node", str(Path(__file__).with_suffix(".mjs"))],
    input=json.dumps(data),
    text=True,
    check=True,
)
