"""place_latlon on simulated GTFS-RT data, and STIB-format vs GTFS-RT-format counts."""
import polars as pl
import pytest

from microsegments.config import Config
from microsegments.locate import place, place_latlon
from microsegments.locate.resample import resample
from microsegments.network import build_network
from microsegments.simulate import simulate

NULLS = {"trip_id": pl.Utf8, "direction_id": pl.Int8, "bearing": pl.Float32, "vehicle_id": pl.Utf8}


@pytest.fixture(scope="module")
def sim_net():
    sim = simulate(seed=1, days=3, mode="gtfsrt", change_day=2)
    net = build_network(str(sim.gtfs_dir), "S1", sim.dates)
    return sim, net


def _strip(obs, *cols):
    return obs.with_columns([pl.lit(None, NULLS[c]).alias(c) for c in cols])


def _check(sim, net, r):
    first = net.patterns.select("pattern_uid", "direction_id", pl.col("stop_ids").list.first().alias("sid")).join(
        sim.stops.select("direction_id", pl.col("stop_id").alias("sid"), pl.col("s_m").alias("off")),
        on=["direction_id", "sid"])
    c = r.counted.join(first.select("pattern_uid", "off"), on="pattern_uid")
    err = (c["s_m"].cast(pl.Float64) + c["off"] - c["true_s_m"]).abs()
    return c.height, (err <= 30).mean(), (c["direction_id"] == c["true_direction_id"]).mean()


@pytest.mark.parametrize("strip", [(), ("trip_id",), ("trip_id", "direction_id", "bearing")],
                         ids=["full", "no_trip", "vehicle_only"])
def test_placement(sim_net, strip):
    sim, net = sim_net
    r = place_latlon(_strip(sim.observations, *strip), net, tz=sim.tz)
    n, within, direction = _check(sim, net, r)
    assert n > 0.5 * sim.observations.height
    assert within >= 0.98
    assert direction >= 0.99
    assert r.report["total"] == sim.observations.height
    if strip:   # without trip / direction, unresolved rows are reported, not guessed
        assert r.report["by_trip"] == 0


def test_nothing_known_is_ambiguous(sim_net):
    sim, net = sim_net
    r = place_latlon(_strip(sim.observations, *NULLS), net, tz=sim.tz)
    assert r.report["ambiguous"] > 0.9 * sim.observations.height
    assert r.report["counted"] < 0.05 * sim.observations.height


def test_change_day_version(sim_net):
    sim, net = sim_net
    r = place(sim.observations, net, Config.from_dict({"input": {"kind": "latlon", "timezone": sim.tz}}))
    for d in sim.dates:
        day = set(net.pattern_days.filter(pl.col("service_date") == d)["pattern_uid"].to_list())
        used = set(r.counted.filter(pl.col("service_date") == d)["pattern_uid"].unique().to_list())
        assert used and used <= day, d


def test_stib_vs_gtfsrt_link_totals():
    """Same service, two feed formats: per-link counted totals agree within 3% once the per-vehicle
    feed is resampled onto the 20 s poll grid. (Short workings are off: the STIB rules for them,
    e.g. no layover drop under 100 s, differ by design.)"""
    kw = dict(seed=3, days=3, outages=[], frozen=[], drop_rate=0.0, short_working=False)
    a = simulate(mode="stib", **kw)
    b = simulate(mode="gtfsrt", gtfsrt_interval=(5.0, 10.0), **kw)
    net = build_network(str(a.gtfs_dir), "S1", a.dates)
    ra = place(a.observations, net, Config.from_dict({"input": {"kind": "stib", "timezone": a.tz}}))
    rb = place(b.observations, net, Config.from_dict({"input": {"kind": "latlon", "timezone": b.tz}}))
    fb = resample(rb, 20.0)

    def per_link(f):
        return f.filter("count").group_by("link_key").agg(pl.len().alias("n"))

    j = per_link(ra.frame).join(per_link(fb), on="link_key", suffix="_rt", how="full", coalesce=True).fill_null(0)
    rel = (j["n_rt"] / j["n"] - 1).abs()
    assert rel.max() <= 0.03, j.with_columns(rel=rel).sort("rel")


def test_known_direction_whatever_the_rule():
    """The feed's direction_id makes the direction known for every rule, not only trip / single."""
    import numpy as np
    from microsegments.locate.mapmatch import _known
    how = np.array(["trip", "single", "continuity", "bearing", "single", "continuity", "trip"], dtype=object)
    xd = np.array([-1, 0, 1, 0, -1, -1, 1])
    assert _known(how, xd).tolist() == [True, True, True, True, False, False, True]


def test_by_trip_first_pattern_in_trips_order():
    """A trip_id on several patterns of the version: the first in trips order, whatever the join order."""
    from types import SimpleNamespace as NS
    from microsegments.locate.mapmatch import _by_trip
    V = NS(kinds={"A": ("main", None, 0), "B": ("main", None, 0)})
    cands = [NS(uid="A"), NS(uid="B")]
    x = pl.DataFrame({"trip_id": [f"t{i % 50}" for i in range(2000)]})
    trips = pl.DataFrame({"trip_id": [f"t{i}" for i in range(50)] * 2, "pattern_uid": ["B"] * 50 + ["A"] * 50})
    for _ in range(5):
        choice, how, _ = _by_trip(x, trips, V, cands)
        assert (choice == 1).all() and (how == "trip").all()


def test_trip_fix_out_of_reach_is_off_pattern(sim_net):
    """A fix with a known trip_id but no position near the trip's pattern (feeds report 0 / 0) used to be
    placed with a NaN position and counted; the passage step then failed on its NaN crossing times."""
    from microsegments.tracks import passages
    sim, net = sim_net
    lost = pl.int_range(pl.len()) % 7 == 0
    obs = sim.observations.with_columns(pl.when(lost).then(0.0).otherwise(pl.col("lat")).alias("lat"),
                                        pl.when(lost).then(0.0).otherwise(pl.col("lon")).alias("lon"))
    r = place_latlon(obs, net, tz=sim.tz)
    n_lost = (sim.observations.height + 6) // 7
    assert r.report["off_pattern"] == n_lost and r.report["by_trip"] == sim.observations.height - n_lost
    assert r.frame.height == sim.observations.height - n_lost
    assert not r.frame["s_m"].is_nan().any() and not r.frame["pos_m"].is_nan().any()
    assert passages(r, net, tz=sim.tz)["n"].sum() > 0


def test_nan_coordinates_are_no_position(sim_net):
    """NaN lat / lon (parquet feeds) are reported as no_position like nulls; they used to raise in the index."""
    sim, net = sim_net
    lost = pl.int_range(pl.len()) % 5 == 0
    obs = sim.observations.with_columns(pl.when(lost).then(float("nan")).otherwise(pl.col("lat")).alias("lat"))
    r = place_latlon(obs, net, tz=sim.tz)
    assert r.report["no_position"] == (sim.observations.height + 4) // 5
    assert r.frame.height == sim.observations.height - r.report["no_position"]
