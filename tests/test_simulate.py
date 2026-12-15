import numpy as np
from conftest import SMALL

from fraudgnn.simulate import simulate


def test_deterministic():
    a1, t1 = simulate(SMALL)
    a2, t2 = simulate(SMALL)
    assert a1.equals(a2) and t1.equals(t2)


def test_basic_shape(small_data):
    accounts, txns = small_data
    assert txns["ts"].is_monotonic_increasing
    assert txns["ts"].min() >= 0 and txns["ts"].max() < SMALL.n_days * 86400
    assert set(txns["pattern"].unique()) == {0, 1, 2, 3}
    assert 0.002 < txns["is_fraud"].mean() < 0.05
    assert (txns["src"] != txns["dst"]).mean() > 0.999


def test_no_transaction_before_account_opens(small_data):
    accounts, txns = small_data
    open_ts = accounts["open_ts"].to_numpy()
    assert (txns["ts"].to_numpy() >= open_ts[txns["src"]]).all()
    assert (txns["ts"].to_numpy() >= open_ts[txns["dst"]]).all()


def test_fraudsters_also_look_normal(small_data):
    # mule and collusion accounts must have some legit-labelled traffic (camouflage)
    accounts, txns = small_data
    bad = accounts.loc[accounts.role.isin(["mule", "collusion"]), "account_id"].to_numpy()
    legit = txns[txns.is_fraud == 0]
    assert np.isin(bad, np.concatenate([legit.src, legit.dst])).mean() > 0.8
