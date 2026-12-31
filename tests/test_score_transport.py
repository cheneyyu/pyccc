import numpy as np
import pytest
from pyccc import rescale_hill_scores


@pytest.mark.parametrize("n", [0.5, 1.0, 2.0])
def test_recompute_from_modified_complex_scores(n):
    rng = np.random.default_rng(4)
    a, b, c, d = rng.lognormal(0, 2, (4, 123))
    a[0] = 0
    b[1] = 0

    def one(m):
        k = (1 + a / m) / (1 + c / m)
        outside = (1 + (b/m)**n / (.5**n + (b/m)**n)) * d
        z = (np.sqrt(a*b) * c * k / m**2)**n
        return k, outside, outside * z / (.5**n + z)
    k0, m0, y0 = one(7.)
    k1, m1, y1 = one(16.)
    actual = rescale_hill_scores(y0, source_scale=7, target_scale=16, hill=n,
                                  source_multiplier=m0, target_multiplier=m1,
                                  coreceptor_ratio=k1 / k0)
    np.testing.assert_allclose(actual, y1, atol=1e-12, rtol=2e-11)


def test_plain_transport_and_fixed_mask():
    x = np.array([0, .5, .9])
    y = rescale_hill_scores(x, source_scale=1, target_scale=2)
    np.testing.assert_allclose(y, [0, .2, 9/13])
    np.testing.assert_allclose(rescale_hill_scores(y, source_scale=2, target_scale=1), x)
    assert not np.isclose(rescale_hill_scores(x[:2].mean(), source_scale=1, target_scale=2), y[:2].mean())


@pytest.mark.parametrize("p,source,target", [(1, 1, 1),(-1, 1, 2),(.1, 0, 1),(.1, 1, -1),(np.nan, 1, 1)])
def test_invalid(p,source,target):
    with pytest.raises(ValueError):
        rescale_hill_scores(p, source_scale=source, target_scale=target)
