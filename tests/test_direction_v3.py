import numpy as np
import pandas as pd
import pytest

from pyccc import audit_hill_direction, rescale_hill_scores


def table(**kwargs):
    data = dict(score_low=.1, score_high=.075, ratio=1.2, co_A_n=0,
                co_I_n=0, agonist_n=0, antagonist_n=0)
    return pd.DataFrame([{**data, **kwargs}])


def test_plain_and_ties():
    x = pd.concat([table(), table(score_high=.11), table(score_high=.1),
                   table(ratio=1), table(score_high=1/(1 + 9 * 1.2**2))])
    out = audit_hill_direction(x)
    assert out.decision.tolist() == ["reverse", "same", "unresolved", "same", "unresolved"]
    np.testing.assert_allclose(out.new_low_min, out.new_low_max)
    np.testing.assert_allclose(out.new_low_max, rescale_hill_scores(
        x.score_low, source_scale=1, target_scale=x.ratio))
    assert abs(out.plain_log2_margin.iloc[-1]) < 1e-12
    assert out.index.equals(x.index) and "decision" not in x
    assert audit_hill_direction(x.iloc[:0]).empty


def test_inhibitor_changes_the_answer():
    out = audit_hill_direction(table(co_I_n=1)).iloc[0]
    assert out.decision == "unresolved" and np.isnan(out.plain_log2_margin)
    for v, expected in [(0., -1), (1., 1)]:
        product = (1 + v)/18
        s = product / 1.2**2 / (1 + v/1.2)
        p = s/(.5 + s)
        assert np.sign(p - .075) == expected
        assert out.new_low_min - 1e-15 <= p <= out.new_low_max + 1e-15


@pytest.mark.parametrize("h,k", [(1,.5), (2,.34), (.7,1.3)])
def test_product_bounds_against_direct_evaluation(h,k):
    rng = np.random.default_rng(92)
    x = rng.random((12, 500))
    r = 1 + 2*rng.random(500)
    def direct(m):
        a, b, c, d, e, f, *other = x / m
        product = a*b*(1+c)*(1+d)/((1+e)*(1+f))
        ag, ant = np.array(other[:4]), np.array(other[4:])
        u, v = (ag/k)**h, (ant/k)**h
        return (product**h / (k**h + product**h) *
                np.prod((1 + 2*u)/(1 + u), axis=0) / np.prod(1 + v, axis=0))
    q = direct(r)
    frame = pd.DataFrame(dict(score_low=direct(1.), score_high=.2, ratio=r,
                              co_A_n=2, co_I_n=2, agonist_n=2, antagonist_n=1))
    out = audit_hill_direction(frame, hill=h, kh=k)
    assert (out.new_low_min <= q + 1e-13).all()
    assert (out.new_low_max >= q - 1e-13).all()
    true = (frame.score_low-.2)*(q-.2)
    assert (true[out.decision == "reverse"] < 0).all()
    assert (true[out.decision == "same"] > 0).all()


@pytest.mark.parametrize("options", [dict(score_low=np.nan),dict(score_high=0),dict(ratio=.9),
                                     dict(co_A_n=.15),dict(score_high=1),dict(agonist_n=-1),
                                     dict(co_I_n=np.inf),dict(ratio=1e250)])
def test_refuse_incompatible(options):
    with pytest.raises(ValueError):
        audit_hill_direction(table(**options))


def test_require_modifier_counts():
    with pytest.raises(ValueError):
        audit_hill_direction(table().drop(columns="co_I_n"))


@pytest.mark.parametrize("h,k", [(1., .5), (.68, .3), (2.3, 1.1)])
def test_caps_enclose_heterogeneous_products(h, k):
    from pyccc import audit_hill_sum
    rng = np.random.default_rng(903)
    n = 1024
    s, t = rng.uniform(.03, 1., (2, n))
    u, v = rng.random((5, n))*s, rng.random((7, n))*t

    def direct(z):
        ligand, gs, bs, gs2, bs2 = z*u
        receptor, gr, br, gr2, br2, a, i = z*v
        x = ligand*receptor*(1+a)/(1+i)
        g = (np.array([gs, gr, gs2, gr2])/k)**h
        b = (np.array([bs, br, bs2, br2])/k)**h
        return (x**h/(k**h+x**h) * ((1+2*g)/(1+g)/(1+b)).prod(axis=0))

    p, ref = direct(1), direct(.75)
    tab = pd.DataFrame(dict(score_low=p, score_high=p[::-1]*.92, ratio=4/3,
                            co_A_n=1, co_I_n=1, agonist_n=2, antagonist_n=2,
                            s=s, t=t, whole=np.maximum(s,t), edge=np.arange(n)))
    kw = dict(hill=h, kh=k)
    coarse = audit_hill_direction(tab, **kw)
    medium = audit_hill_direction(tab, summary_caps=("whole","whole"), **kw)
    fine = audit_hill_direction(tab, summary_caps=("s","t"), **kw)
    for left, right in zip([coarse, medium], [medium, fine]):
        assert np.all(left.new_low_min <= right.new_low_min + 1.e-14)
        assert np.all(left.new_low_max >= right.new_low_max - 1.e-14)
    assert np.all(fine.new_low_min <= ref + 1.e-14)
    assert np.all(fine.new_low_max >= ref - 1.e-14)
    total = audit_hill_sum(tab, edge_keys=["edge"], summary_caps=("s","t"), **kw).iloc[0]
    assert total.new_low_sum_min <= ref.sum() <= total.new_low_sum_max
    assert total.n_edges == n
    assert total.shared_ratio_min <= ref.sum()/tab.score_high.sum() <= total.shared_ratio_max


def test_sum_uses_values_and_keeps_unresolved_edges():
    from pyccc import audit_hill_sum
    # Two small edges reverse. One large edge determines the direction of the sum.
    edges = pd.concat([table(),table(),table(score_low=.45,score_high=.1)])
    edges["edge"] = ["a","b","c"]
    keys = ["edge"]
    assert audit_hill_direction(edges).decision.tolist()==["reverse","reverse","same"]
    assert audit_hill_sum(edges,edge_keys=keys).decision.item()=="same"
    assert audit_hill_sum(edges.iloc[:2],edge_keys=keys).decision.item()=="reverse"
    ambig = table(co_I_n=1).assign(edge="d")
    assert audit_hill_sum(ambig,edge_keys=keys).decision.item()=="unresolved"
    assert audit_hill_sum(pd.concat([ambig,edges]),edge_keys=keys).n_edges.item()==4
    tie = table(score_high=.1).assign(edge=1)
    assert audit_hill_sum(tie,edge_keys=keys).decision.item()=="unresolved"
    for bad in (edges.iloc[:0],edges.assign(edge=None),edges.assign(edge="a"),
                edges.assign(edge=["a","  ","c"]),
                edges.assign(ratio=[1.,1.,1.1]),edges.drop(columns="edge")):
        with pytest.raises(ValueError):
            audit_hill_sum(bad,edge_keys=keys)


@pytest.mark.parametrize("cap", [-1.,0.,1.1,np.nan,np.inf,.0001])
def test_incompatible_cap_rejected(cap):
    with pytest.raises(ValueError):
        audit_hill_direction(table(c=cap),summary_caps=("c","c"))


@pytest.mark.parametrize("fields", [(),("c",),("c","missing"),"cc"])
def test_incomplete_cap_fields_rejected(fields):
    with pytest.raises(ValueError):
        audit_hill_direction(table(c=.5),summary_caps=fields)
