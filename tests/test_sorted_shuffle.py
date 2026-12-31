import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from anndata import AnnData
import pyccc as pc
from pyccc import _shuffle
from pyccc.analysis import _group_expression_from_labels

@pytest.mark.parametrize('seed',range(8))
def test_quantile_exact(seed):
    rng=np.random.default_rng(seed)
    sizes=[1,2,3,4,5,7,8,9,10,36,47,103,2000]
    groups=['grp'+str(i) for i in range(len(sizes))]
    labels=np.repeat(groups,sizes).astype(object)
    x=rng.random((len(labels),31))
    x[x<np.linspace(0.,1.,31)]=0
    x=sparse.csr_matrix(x.astype(np.float32 if seed%2 else np.float64))
    names=pd.Index(list(map(str,range(x.shape[1]))))
    codes,summary=_shuffle.prepare(x,labels,groups)
    a=np.random.default_rng(seed).permutation(labels)
    b=np.random.default_rng(seed).permutation(codes)
    np.testing.assert_array_equal(a,np.asarray(groups)[b])
    v,p=summary(b,names)
    expected,q=_group_expression_from_labels(x,names,a,groups,aggregate='tri_mean',trim=.1)
    np.testing.assert_array_equal(v,expected)
    np.testing.assert_array_equal(p,q)

@pytest.mark.parametrize('jobs',[1,2])
@pytest.mark.parametrize('blocked',[False,True])
@pytest.mark.parametrize('method',['cellchat','sqrt'])
def test_selected_permutation_scores(jobs,blocked,method,monkeypatch):
    rng=np.random.default_rng(104)
    labels=np.repeat(list('ABCD'),[20,27,36,42])
    x=rng.integers(1,7,(len(labels),11)).astype(float)
    x[rng.uniform(size=x.shape)<np.linspace(.05,.99,11)]=0
    x[:,10]=0
    x[0,10]=1000
    a=AnnData(sparse.csr_matrix(x),obs=pd.DataFrame({'grp':labels,'batch':np.arange(len(labels))%5},index=list(map(str,range(len(labels))))),var=pd.DataFrame(index=list('ABCDEFGHIJK')))
    lr=pd.DataFrame({'ligand':['A','A_B','D','K'],'receptor':['B','C','F_G','H'],'pathway':list('XYZW'),'agonist_genes':['E','','A',''],'co_A_receptor_genes':['F','','D','']})
    kw=dict(score_method=method,n_jobs=jobs,n_permutations=23,cofactor_adjust=True,permutation_block_key='batch' if blocked else None,population_size=True)
    fast=pc.compute_communication(a,'grp',lr,**kw)
    monkeypatch.setattr(_shuffle,'prepare',lambda *a:None)
    base=pc.compute_communication(a,'grp',lr,**kw)
    assert len(fast.interactions)>0
    pd.testing.assert_frame_equal(fast.interactions,base.interactions,check_exact=True)
