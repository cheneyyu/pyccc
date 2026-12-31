import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from pyccc import export_cellchat


def sample():
    return SimpleNamespace(groups=["A", "B"], groupby="group", lr_name="test", condition="test",
        pvalue_cutoff=None, interactions=pd.DataFrame(dict(source=["A","B"],target=["B","A"],
        ligand=["A","A"], receptor=["B","B"], pathway=["Demo","Demo"],prob=[.01,.02],pvalue=[0.,np.nan])))


def test_bridge_missing_is_distinct(tmp_path):
    obj = sample()
    export_cellchat(obj, tmp_path)
    tab = pd.read_csv(tmp_path/"pyccc_cellchat_interactions.tsv", sep="\t")
    assert tab.pval_available.tolist() == [True, False]
    assert tab.pval[0] == 0 and np.isnan(tab.pval[1])
    assert json.loads((tmp_path/"pyccc_cellchat_metadata.json").read_text())["n_missing_pvalues"] == 1
    obj.interactions.drop(columns="pvalue", inplace=True)
    export_cellchat(obj, tmp_path, pvalue_default=0.)
    tab = pd.read_csv(tmp_path/"pyccc_cellchat_interactions.tsv", sep="\t")
    assert not tab.pval_available.any() and (tab.pval == 0).all()
    with pytest.raises(ValueError):
        export_cellchat(obj,tmp_path,pvalue_default=2.)
