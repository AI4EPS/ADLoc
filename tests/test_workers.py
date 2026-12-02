"""invert_location on several spawned workers gives what invert gives event by event, with the setup read from a file,
and RANSAC's clone shares config and the tables rather than copying them."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from test_event_definition import setup

from adloc.sacloc2d import ADLoc
from adloc.utils import invert, invert_location


def test_workers_give_the_serial_answer():
    picks, stations, config, _ = setup()
    picks = pd.concat([picks.assign(idx_eve=i, event_index=i) for i in range(3)], ignore_index=True)   # three copies of one event
    config = {**config, "ncpu": 2, "station_table": np.zeros(20_000)}   # a setup above 64 KB, as a region with thousands of stations
    _, events = invert_location(picks.copy(), stations.copy(), config, ADLoc(config))
    _, one = invert(picks[picks.idx_eve == 0].copy(), stations.copy(), config, ADLoc(config), 0, None)
    assert len(events) == 3
    for c in ("x_km", "y_km", "z_km"):
        assert np.allclose(events[c], one[c].iloc[0], atol=1e-6), c


def test_clone_shares_config_and_tables():
    _, _, config, _ = setup()
    est = ADLoc(config, eikonal={"tt": np.zeros((2, 3, 4)), "zgrid": np.array([0.0, 20.0])})   # a stand-in: only shared, never read
    c = clone(est)
    assert c is not est and c.config is est.config and c.eikonal is est.eikonal
    assert c.events is not est.events and np.array_equal(c.events, est.events)
