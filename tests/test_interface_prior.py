"""Mathematical and procedural tests for the local extension."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import distance

from pyccc.interface_prior import build_reference, pool_reference, score_interfaces
def test_reference_exact_pair_counts():
    xy = np.column_stack([np.arange(9), np.zeros(9)])
    ids = np.array(["a", "a", "b", "b", "b", "b", "a", "c", "c"])
    table = build_reference(ids, xy)
    D = distance.cdist(xy, xy)
    r = np.median(np.sort(D, axis=1)[:, 6])
    graph = (D > 0) & (D <= r)
    for row in table.itertuples():
        src = ids == row.sender
        dst = ids == row.receiver
        assert graph[src][:, dst].sum() == row.observed
        assert np.isclose(row.expected, graph.sum() * src.sum() * dst.sum() / 72)
    pooled = pool_reference([table, table])
    np.testing.assert_allclose(
        pooled.ratio, (2 * table.observed + 1) / (2 * table.expected + 1)
    )


def test_template_unknown_type_and_order():
    ref = pd.DataFrame(
        {"sender": ["a", "b"], "receiver": ["b", "a"], "ratio": [3.0, 3.0]}
    )
    types = np.array(["c", "a", "b"])
    n = np.array([17, 11, 3])
    u = np.array([[7.0, 1], [4.0, 3], [1.0, 5]])
    v = u + 2
    axes, p = score_interfaces(types, n, u, v, ref)
    assert axes.covered.sum() == 2
    for j, row in enumerate(axes.itertuples()):
        a = np.flatnonzero(types == row.sender)[0]
        b = np.flatnonzero(types == row.receiver)[0]
        expected = u[a] * v[b]
        np.testing.assert_allclose(p["mean"][j], expected)
        np.testing.assert_allclose(p["abundance"][j], expected * n[a] * n[b])
        np.testing.assert_allclose(
            p["template"][j], expected * n[a] * n[b] * (3 if row.covered else 1)
        )
    with pytest.raises(ValueError):
        score_interfaces(types, n, -u, v, ref)
    with pytest.raises(ValueError):
        score_interfaces(types, n, u[:2], v, ref)
    with pytest.raises(ValueError):
        score_interfaces(types, n, u, v, ref.assign(ratio=0))


def test_user_table_sums_and_missing():
    from pyccc.interface_prior import rank_contact_mass

    ref = pd.DataFrame(
        {"sender": ["a", "b"], "receiver": ["b", "a"], "ratio": [2.0, 2.0]}
    )
    x = pd.DataFrame(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        index=["a", "b", "c"],
        columns=["L", "R", "zero"],
    )
    p = pd.DataFrame(
        dict(
            pair_id=["lr", "blank", "rl"],
            ligand=["L", "L", "R"],
            receptor=["R", "zero", "L"],
        )
    )
    n = pd.Series({"b": 1, "a": 1, "c": 1})
    tab = rank_contact_mass(x, n, p, ref, batch_size=1)
    tab2 = rank_contact_mass(x, n, p, ref, batch_size=20)
    pd.testing.assert_frame_equal(tab, tab2)
    assert len(tab) == 18
    assert tab[tab.pair_id == "blank"].fraction.isna().all()
    assert np.isclose(tab[tab.pair_id == "lr"].fraction.sum(), 1)
    top = rank_contact_mass(x, n, p, ref, top_k=1)
    assert list(top.sender) == ["a", "b"]
    assert list(top.receiver) == ["b", "a"]
    assert (top.fraction == 0.5).all()
    with pytest.raises(KeyError):
        rank_contact_mass(x.drop(columns="R"), n, p, ref)
    with pytest.raises(ValueError):
        rank_contact_mass(x, n.drop("b"), p, ref)


def test_invalid_reference():
    from pyccc import build_contact_reference, pool_contact_reference
    with pytest.raises(ValueError):
        build_contact_reference(["A"]*6+[None],np.arange(14).reshape(7,2))
    with pytest.raises(ValueError):
        pool_contact_reference([pd.DataFrame({"observed":[1],"expected":[-1]})])
    with pytest.raises(ValueError):
        pool_contact_reference([],alpha=np.nan)
