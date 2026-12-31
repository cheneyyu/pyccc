import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from anndata import AnnData
import pyccc as pc

lr = pd.DataFrame({"ligand": ["L", "X"], "receptor": ["R", "Y"], "pathway": ["active", "other"]})
def data(maximum, csr=True):
    x = np.zeros((48, 5))
    x[:24,0], x[24:,1] = 2, 3
    x[0,2] = maximum
    x[1,4] = 10000
    return AnnData(sparse.csr_matrix(x) if csr else x, obs=pd.DataFrame({"type": ["a"]*24+["b"]*24},index=[str(i) for i in range(48)]), var=pd.DataFrame(index=list("LRXYZ")))

@pytest.mark.parametrize("csr",[True,False])
@pytest.mark.parametrize("extra",[{},{"n_permutations":8},{"downsample_per_group":12,"downsample_repeats":4,"aggregate":"mean"},{"downsample_per_group":12,"downsample_repeats":4,"n_permutations":3}])
def test_common_scale(csr,extra):
    a,b=data(20,csr),data(10,csr)
    audit=pc.audit_expression_scale({'a':a,'b':b},lr)
    assert list(audit.maximum)==[20,10] and list(audit.max_gene)==['X','X']
    d=pc.compare_samples(a,b,'type',lr,score_method='cellchat',shared_scale=True,**extra)
    assert np.isclose(d.network_a.to_numpy().sum(),6/(.5*20**2+6))
    assert not d.network_delta.to_numpy().any()
    if "n_permutations" in extra:
        np.testing.assert_allclose(d.a.interactions.pvalue,d.b.interactions.pvalue)
    assert d.b.metadata['inference_parameters']['score']['expression_scale']==20
    if not extra:
        separate=pc.compare_samples(a,b,'type',lr,score_method='cellchat')
        assert separate.network_delta.to_numpy().sum()<0
        assert b.X[0,2]==10

@pytest.mark.parametrize("s",[0,False,-2,'auto',np.nan,np.inf])
def test_invalid_scale(s):
    with pytest.raises(ValueError,match="expression_scale"):
        pc.compute_communication(data(10),'type',lr,score_method='cellchat',expression_scale=s)

def test_options():
    a=data(10)
    with pytest.raises(ValueError,match="feature sets"):
        pc.audit_expression_scale({'a':a,'b':a[:,:2]},lr)
    with pytest.raises(ValueError,match="shared_scale"):
        pc.compare_samples(a,a,'type',lr,shared_scale=True)
    a.layers['alt']=a.X*3
    a.raw=a.copy()
    a.obs['cond']=['a']+['b']*47
    assert pc.audit_expression_scale({'a':a},lr,layer='alt').maximum.iloc[0]==30
    assert pc.audit_expression_scale({'a':a},lr,use_raw=True,condition_key='cond',condition='b').maximum.iloc[0]==3
    a.X[0,0]=-10
    with pytest.raises(ValueError,match="nonnegative"):
        pc.audit_expression_scale({'a':a},lr)
