"""Synthetic expression example with two assigned priors. No prediction model is used."""
from anndata import AnnData
import pandas as pd
import numpy as np
import pyccc as pc

x = np.array([[4, 0, 0], [0, 4, 2]] * 2, dtype=float)
adata = AnnData(x)
adata.var_names = ["L1", "R1", "R2"]
adata.obs["cell_type"] = ["A", "B"] * 2
pairs = pd.DataFrame({
    "ligand": ["L1", "L1"], "receptor": ["R1", "R2"],
    "pathway": "example", "model_score": [0.4, 0.8],
})
result = pc.compute_communication(
    adata, "cell_type", pairs, score_method="cellchat",
    lr_score_column="model_score",
)
rows = result.interactions.query("source == 'A' and target == 'B'")
print(rows[["receptor", "expression_score", "lr_prior_score", "communication_score"]])
