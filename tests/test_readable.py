import numpy as np

from microsegments import readable as R


def _days(rate, D=20, P=40, seed=0):
    rng = np.random.default_rng(seed)
    Pd = np.full((2, D, len(rate)), float(P))
    f = np.stack([np.asarray(rate, float), np.full(len(rate), 0.1)])
    return rng.binomial(P, f[:, None, :], size=(2, D, len(rate))).astype(float), Pd


def test_tighter_target_never_gives_more_segments():
    Nd, Pd = _days(np.full(12, 0.3))
    ln, g = np.full(12, 30.0), np.zeros(12, int)
    counts = [len(R.readable(Nd, Pd, ln, g, 20.0, t, "lost")[0].start) for t in (2.0, 1.0, 0.5)]
    assert counts[0] >= counts[1] >= counts[2]


def test_read_segments_meet_the_target_and_cover_all():
    Nd, Pd = _days(np.full(12, 0.3))
    m, v = R.readable(Nd, Pd, np.full(12, 30.0), np.repeat([0, 1], 6), 20.0, 0.6, "lost")
    assert m.length.sum() == 360
    read = m.trust < 2
    assert np.all(v["se_lost"][read] * 30 / v["length"][read] <= 0.6 + 1e-9)


def test_days_needed_scales_with_the_inverse_square_of_the_change():
    assert R.days_needed(0.5, 20, 1.0) == int(np.ceil(2 * (2.8 * R.safety(20) * 0.5) ** 2 * 20))
    assert R.days_needed(0.5, 20, 100.0) == R.MIN_DAYS
    assert R.days_needed(0.5, 5, 1.0) is None


def test_verdict():
    assert R.verdict(5, .5, 5.2, .5, 20, 20) == "not_detected"
    assert R.verdict(5, .5, 2, .5, 20, 20) == "shorter"
    assert R.verdict(5, .5, 2, .5, 5, 20) == "too_few_days"


def test_time_mode_keeps_the_relative_error():
    Nd, Pd = _days(np.full(12, 0.3))
    m, v = R.readable(Nd, Pd, np.full(12, 30.0), np.zeros(12, int), 20.0, 0.08)
    read = m.trust < 2
    assert read.any() and np.all(v["se_time"][read] / v["time"][read] <= 0.08 + 1e-9)


def test_slow_spots_need_a_significant_excess_over_the_typical_pace():
    t = np.array([4.0, 4.0, 4.0, 12.0, 9.0, 40.0])
    se = np.array([0.5, 0.5, 0.5, 1.0, 2.0, 1.0])
    cand = np.array([1, 1, 1, 1, 1, 0], bool)
    slow, typical = R.slow_spots(t, se, np.full(6, 30.0), cand)
    assert typical == 4.0
    assert slow.tolist() == [False, False, False, True, False, False]   # 9 s is not surely above 8 s; the last is no candidate


def test_t_quantiles_match_tables():
    from microsegments import readable as R
    for df, q in ((9, 2.262), (20, 2.086), (36, 2.028), (float("inf"), 1.960)):
        assert abs(R.t_crit(df) - q) < 1e-3
    assert abs(R.t_sf2(2.262157, 9) - 0.05) < 1e-5 and R.t_sf2(0.0, 5) == 1.0


def test_welch_df_bounds():
    from microsegments import readable as R
    df = float(R.welch_df(1.0, 1.0, 37, 43))
    assert 36 <= df <= 78                     # between the smaller side and the pooled degrees of freedom


def test_verdicts_control_false_discoveries():
    import numpy as np
    from microsegments import readable as R
    rng = np.random.default_rng(0)
    any_flag = 0
    for _ in range(200):                       # 50 segments, no change: BH keeps the family-wise rate near 5 %
        a = rng.normal(10, 1, 50); b = rng.normal(10, 1, 50)
        v = R.verdicts(a, np.ones(50), b, np.ones(50), 40, 40)
        any_flag += any(x in ("shorter", "longer") for x in v)
    assert any_flag / 200 < 0.10
    v = R.verdicts([10, 10], [1, 1], [20, 10.1], [1, 1], 40, 40)
    assert v == ["longer", "not_detected"]
    assert R.verdicts([10], [1], [20], [1], 5, 40) == ["too_few_days"]
