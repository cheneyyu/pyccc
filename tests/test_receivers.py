import pyccc as pc
import pandas as pd
import numpy as np
import pytest

def test_chains():
    e=pd.DataFrame({'A':[10.,0], 'B':[1.,1], 'C':[0.,0]},index=['t','u'])
    lr=pd.DataFrame({'ligand':['L','L','L','L','S'],'receptor':['A_B','B_A','A_C','A_D','C']})
    r=pc.rank_receivers(e,lr)
    np.testing.assert_allclose(r.score[:2],np.sqrt(np.array([2.1,.1])*1.1))
    assert (r.loc[0,['used','missing','silent']]==1).all() and r.score[2:].isna().all()
    pd.testing.assert_frame_equal(r,pc.rank_receivers(e*[2,4,1],lr))
    np.testing.assert_allclose(pc.rank_receivers(e,lr,relative=False).score[:2],[np.sqrt(10),0])
    with pytest.raises(ValueError):pc.rank_receivers(-e,lr)
    with pytest.raises(ValueError):pc.rank_receivers(e,lr,smoothing=-1)
