import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraudgnn.data import Split, TemporalDataset, load_or_simulate  # noqa: E402
from fraudgnn.simulate import SimConfig  # noqa: E402

SMALL = SimConfig(n_customers=500, n_merchants=60, n_days=24, n_communities=20, n_rings=3,
                  n_collusion_groups=2, seed=3)
SMALL_SPLIT = Split(window_days=5, val_start=16, test_start=20)


@pytest.fixture(scope="session")
def small_data(tmp_path_factory):
    return load_or_simulate(tmp_path_factory.mktemp("data"), SMALL)


@pytest.fixture(scope="session")
def small_ds(small_data):
    return TemporalDataset(*small_data, split=SMALL_SPLIT)
