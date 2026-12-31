import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from anndata import AnnData
import pyccc as pc

def toy(k=1,csr=True):
    x=np.array([[1,0]]*k+[[0,1],[5,0],[0,3],[9,0]],dtype=float)
    index=pd.Index(list(map(str,range(len(x)))))
    obs=pd.DataFrame(dict(group=list('a'*k+'baba'),sample=[1]*(k+1)+[2,2,3]),index=index)
    return AnnData(sparse.csr_matrix(x) if csr else x,obs=obs,var=pd.DataFrame(index=['L','R']))

def run(x,**kw):
    return pc.donor_communication(x,'group','sample',pd.DataFrame(dict(ligand=['L'],receptor=['R'])),expression_scale=10,**kw)

@pytest.mark.parametrize("k", [1, 50])
@pytest.mark.parametrize("csr", [True,False])
def test_equal_donor_and_complete(k,csr):
    d=run(toy(k,csr))
    np.testing.assert_allclose(d.mean.values, [[3,0],[0,2]])
    assert d.included.values.sum()==4
    assert d.cell_counts.loc['3','b']==0
    assert not d.included.loc['3','a']
    assert len(d.by_donor)==4
    assert d.network.interactions.pvalue.isna().all()
    np.testing.assert_allclose(d.network.interactions.prob,[.06/.56])
    e=run(toy(k,csr),complete=False)
    assert len(e.by_donor)==5
    np.testing.assert_allclose(e.mean.values,[[5,0],[0,2]])

def test_missing_type_is_not_imputed():
    with pytest.raises(ValueError,match='eligible'):
        run(toy(5),min_cells=2,complete=False)
    d=toy()
    d.obs.loc['1','sample']=np.nan
    with pytest.raises(ValueError,match="nonmissing"):
        run(d)

def test_zero_and_detection():
    d=toy(2,False)
    d.X[0,0]=0
    assert run(d).detection.loc['a','L']==.75
    assert run(d,min_pct=.8).network.interactions.empty
