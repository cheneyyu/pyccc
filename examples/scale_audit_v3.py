"""Minimal, deterministic comparison with an inactive maximum-driving gene."""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import pyccc as pc

def sample(peak):
    x = np.zeros((48, 4))
    x[:24, 0], x[24:, 1], x[0, 2] = 2, 3, peak
    return ad.AnnData(sparse.csr_matrix(x),
        obs=pd.DataFrame(dict(cell_type=['A']*24+['B']*24, donor=['D1','D2']*24),
                         index=[str(i) for i in range(48)]),
        var=pd.DataFrame(index=['L','R','X','Y']))

a, b = sample(20), sample(10)
lr = pd.DataFrame(dict(ligand=['L','X'], receptor=['R','Y'], pathway=['active','silent']))
audit = pc.audit_expression_scale({'a':a,'b':b},lr)
print(audit)
opt = dict(score_method='cellchat',aggregate='tri_mean',min_pct=0)
local = pc.compare_samples(a,b,'cell_type',lr,**opt)
shared = pc.compare_samples(a,b,'cell_type',lr,shared_scale=True,**opt)
assert shared.network_delta.abs().sum().sum() == 0 and local.network_delta.sum().sum() < 0
old = local.b.interactions.prob
mapped = pc.rescale_hill_scores(old, source_scale=10, target_scale=20)
np.testing.assert_allclose(mapped,shared.b.interactions.prob)
donors = pc.donor_communication(a,'cell_type','donor',lr,expression_scale=20)
assert donors.included.all().all()
print('Separate and shared score differences')
print(local.network_delta)
print(shared.network_delta)
