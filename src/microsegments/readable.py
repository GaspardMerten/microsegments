"""Segments that are as short as an error target allows, and before / after checks on them.

Time per vehicle of a segment is ``tau * N / P`` (reports x poll interval / passages). Lost time is its value in a
peak band minus its value in a reference (late evening) band. Neighbouring base segments of one stop-to-stop
link are merged until the predicted standard error of lost time, per 30 m, is within the target; a run that
cannot meet it is left unread. From :data:`MIN_DAYS` days on, the error is at least the one measured from the
spread between days; below that only sampling error is known and before / after verdicts are refused.
"""
from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np

F_SWITCH = 0.5
PLATEAU = 0.25
REL_TARGET = 0.20
LOST_TARGET = 1.0      # seconds per vehicle per REF_LEN
REF_LEN = 30.0
ALONE_FACTOR = 0.7
MIN_DAYS = 10


def v_passage(f, tau, plateau=PLATEAU, f_switch=F_SWITCH):
    f = np.asarray(f, float)
    return tau ** 2 * np.where(f <= f_switch, f * (1 - f), np.maximum(plateau, 0.0) + 0 * f)


def se_time(N, P, tau, phi=1.0, plateau=PLATEAU):
    """Predicted standard error (s) of tau N / P."""
    N = np.asarray(N, float); P = np.asarray(P, float)
    with np.errstate(all="ignore"):
        f = np.where(P > 0, (N + 1.0) / (P + 2.0), np.nan)     # add-one: a segment with no report has no zero variance
        return np.sqrt(phi * v_passage(f, tau, plateau) / P)


def rel_time(N, P, tau, phi=1.0, plateau=PLATEAU):
    with np.errstate(all="ignore"):
        return se_time(N, P, tau, phi, plateau) / (tau * np.asarray(N, float) / np.asarray(P, float))


@dataclass
class Merged:
    start: np.ndarray      # first base index of each merged segment
    stop: np.ndarray       # one past the last
    trust: np.ndarray      # 0, 1, 2
    length: np.ndarray
    N: np.ndarray          # (n_periods, n_merged) reports
    P: np.ndarray          # (n_periods, n_merged) passages (length-weighted mean of the base passages)
    time: np.ndarray       # (n_periods, n_merged) seconds per vehicle = sum of the base estimates
    se: np.ndarray         # (n_periods, n_merged) predicted
    lab: np.ndarray        # base index -> merged index


def _agg(N, P, L, a, b, tau):
    """Reports, passages, time of base[a:b] for every period (rows)."""
    n = N[:, a:b].sum(1)
    w = L[a:b] / L[a:b].sum()
    p = (P[:, a:b] * w).sum(1)
    with np.errstate(all="ignore"):
        t = tau * np.where(P[:, a:b] > 0, N[:, a:b] / P[:, a:b], np.nan).sum(1)
    return n, p, t


def merge(N, P, L, group, tau, mode="time", target=None, phi=1.0, floor_m=0.0, plateau=PLATEAU, alone_factor=None, days=None):
    """N, P: (n_periods, K) or (K,). mode 'time': every period must meet the relative target.
    mode 'lost': periods 0 (peak) and 1 (reference), absolute target per REF_LEN.
    days: optional (Nd, Pd), each (n_periods, D, K) with N = Nd.sum(1), P = Pd.sum(1): day-clustered standard errors."""
    alone_factor = ALONE_FACTOR if alone_factor is None else alone_factor
    N = np.atleast_2d(np.asarray(N, float)); P = np.atleast_2d(np.asarray(P, float)); L = np.asarray(L, float)
    K = N.shape[1]
    target = (REL_TARGET if mode == "time" else LOST_TARGET) if target is None else target
    phi = np.asarray(phi, float)                     # scalar, one per period, or (n_periods, K) per base segment
    phi = np.broadcast_to(phi[:, None] if phi.ndim == 1 else phi, N.shape) if phi.ndim else np.full(N.shape, float(phi))

    C = None
    if days is not None and np.asarray(days[0]).shape[1] >= MIN_DAYS:
        Nd, Pd = (np.asarray(x, float) for x in days); D = Nd.shape[1]
        with np.errstate(all="ignore"):                  # residual of each day and base segment, in seconds per vehicle
            R = np.where(P[:, None, :] > 0, tau * (Nd - (N / P)[:, None, :] * Pd) / P[:, None, :], 0.0)
        C = np.concatenate([np.zeros(R.shape[:2] + (1,)), np.cumsum(R, 2)], 2); kD = D / (D - 1.0)

    def se_of(n, p, a, b):
        se = np.array([se_time(n[i], p[i], tau, phi[i, a:b].mean() if C is None else 1.0, plateau) for i in range(len(n))])
        if C is not None:
            se = np.maximum(se, np.sqrt(kD * ((C[:, :, b] - C[:, :, a]) ** 2).sum(1)))
        return se

    def crit(a, b, tg=None):
        n, p, _ = _agg(N, P, L, a, b, tau)
        ln = L[a:b].sum()
        if ln < floor_m or np.any(p <= 0) or np.any(n <= 0) and mode == "time":
            return False
        if tg is None and b - a == 1:                    # a base segment on its own must pass with a margin
            tg = target * alone_factor
        tg = target if tg is None else tg
        se = se_of(n, p, a, b)
        if mode == "time":
            return bool(np.all(se / (tau * n / p) <= tg))
        return bool(np.sqrt((se[:2] ** 2).sum()) * REF_LEN / ln <= tg)

    starts, stops, trust = [], [], []
    cuts = np.r_[0, np.where(group[1:] != group[:-1])[0] + 1, K]
    for g0, g1 in zip(cuts[:-1], cuts[1:]):
        if group[g0] < 0:                               # masked: kept as base segments, not trusted
            for k in range(g0, g1):
                starts.append(k); stops.append(k + 1); trust.append(2)
            continue
        alone = np.array([crit(k, k + 1) for k in range(g0, g1)])
        k = g0
        while k < g1:
            if alone[k - g0]:
                starts.append(k); stops.append(k + 1); trust.append(0); k += 1
                continue
            r1 = k
            while r1 < g1 and not alone[r1 - g0]:
                r1 += 1
            first = len(starts); a = k
            while a < r1:
                b = a + 1
                while b < r1 and not crit(a, b):
                    b += 1
                if crit(a, b):
                    starts.append(a); stops.append(b); trust.append(1)
                elif len(starts) > first and crit(starts[-1], b, target):  # remainder joins the group before it if that stays within the target
                    stops[-1] = b
                else:                                   # otherwise the remainder stays apart, not read
                    starts.append(a); stops.append(b); trust.append(2)
                a = b
            k = r1
    starts, stops, trust = np.array(starts), np.array(stops), np.array(trust)
    M = len(starts); n = np.zeros((N.shape[0], M)); p = np.zeros_like(n); t = np.zeros_like(n); ln = np.zeros(M)
    lab = np.zeros(K, int)
    for i, (a, b) in enumerate(zip(starts, stops)):
        n[:, i], p[:, i], t[:, i] = _agg(N, P, L, a, b, tau); ln[i] = L[a:b].sum(); lab[a:b] = i
    se = np.stack([se_of(n[:, i], p[:, i], a, b) for i, (a, b) in enumerate(zip(starts, stops))], 1) if M else np.zeros_like(n)
    return Merged(starts, stops, trust, ln, n, p, t, se, lab)


PEAK, REFERENCE = (16, 19), (20, 24)
Z, Z_POWER = 1.96, 0.84        # two-sided 5 %, power 80 %


FDR = 0.05              # Benjamini-Hochberg false discovery rate of the before / after flags of one direction


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularised incomplete beta function (modified Lentz)."""
    tiny = 1e-300; c = 1.0; d = 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny); h = d
    for m in range(1, 300):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d; d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c; c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-12:
            break
    return h


def t_sf2(t: float, df: float) -> float:
    """Two-sided p-value P(|T| > |t|) of Student's t with ``df`` degrees of freedom (normal when df is infinite)."""
    t = abs(float(t))
    if not np.isfinite(t):
        return 0.0 if t == np.inf else float("nan")
    if not np.isfinite(df):
        return math.erfc(t / math.sqrt(2.0))
    if t == 0.0:
        return 1.0
    x = df / (df + t * t); a, b = df / 2.0, 0.5
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_crit(df: float, alpha: float = 0.05) -> float:
    """Two-sided critical value of Student's t (bisection on :func:`t_sf2`); :data:`Z` when df is infinite."""
    if not np.isfinite(df):
        return Z if alpha == 0.05 else float(np.sqrt(2) * _erfinv(1 - alpha))
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf2(mid, df) > alpha else (lo, mid)
    return (lo + hi) / 2


def _erfinv(y: float) -> float:
    lo, hi = 0.0, 6.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if math.erf(mid) < y else (lo, mid)
    return (lo + hi) / 2


def welch_df(se_a, se_b, days_a, days_b):
    """Welch-Satterthwaite degrees of freedom of a difference of two day-clustered estimates (days - 1 each)."""
    va, vb = np.asarray(se_a, float) ** 2, np.asarray(se_b, float) ** 2
    with np.errstate(all="ignore"):
        return (va + vb) ** 2 / (va ** 2 / (days_a - 1.0) + vb ** 2 / (days_b - 1.0))


def mdc(se_before: float, se_after: float) -> float:
    """Smallest change detected 4 times in 5 at the 5 % level."""
    return float((Z + Z_POWER) * np.hypot(se_before, se_after))


def safety(pilot_days: int) -> float:
    """Factor on the pilot's error. Without it the forecast detects 60-69 % of the changes it promises 80 % for;
    calibrated on half of 66 Brussels lines and checked on the other half (82 %), 10 and 20 pilot days."""
    return 1.30 if pilot_days >= 20 else 1.45


def days_needed(se: float, pilot_days: int, change: float, max_days: int = 250) -> int | None:
    """Usable days needed on EACH side to detect ``change`` (s per vehicle), from the standard error ``se``
    seen over ``pilot_days`` days, shrinking as 1/sqrt(days), times :func:`safety`; same period only. Never below
    :data:`MIN_DAYS`; None above ``max_days`` or without a usable pilot."""
    if not (np.isfinite(se) and se > 0 and pilot_days >= MIN_DAYS and change > 0):
        return None
    n = int(np.ceil(2 * ((Z + Z_POWER) * safety(pilot_days) * se * np.sqrt(pilot_days) / change) ** 2))
    n = max(n, MIN_DAYS)
    return n if n <= max_days else None


def direction_days(an, direction_id: int, peak=PEAK, reference=REFERENCE):
    """The display pattern of one direction: segment indices ``ks`` and (Nd, Pd), each (2, days, K):
    reports and passages per day in the peak and reference bands."""
    dd = an.dirs[direction_id]
    ks = dd.pattern_segs[dd.display_uid]
    est = an.estimate(direction_id, W=np.eye(len(dd.days)))
    hours = dd.cols[dd.hour_cols]
    out = []
    for key in ("obs", "passages"):
        out.append(np.stack([np.nan_to_num(est[key][:, dd.hour_cols[(hours >= a) & (hours < z)]][:, :, ks].sum(1))
                             for a, z in (peak, reference)]))
    return ks, out[0], out[1]


def groups(link: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Which neighbours may be merged: same link, stop zones apart; the first stop zone (terminus) is masked."""
    stop = np.asarray(zone) == "stop"
    g = np.cumsum(np.r_[0, (stop[1:] != stop[:-1]) | ((link[1:] != link[:-1]) & ~stop[1:])])
    if len(g) and stop[0]:
        g[g == g[0]] = -1
    return g


def values(Nd: np.ndarray, Pd: np.ndarray, lab: np.ndarray, length: np.ndarray, tau: float) -> dict:
    """Peak time, lost time and their standard errors per merged segment over the days of (Nd, Pd)."""
    M, D = lab.max() + 1, Nd.shape[1]
    ln = np.bincount(lab, weights=length, minlength=M)
    t, se = [], []
    for i in range(2):
        N, P = Nd[i].sum(0), Pd[i].sum(0)
        n = np.bincount(lab, weights=N, minlength=M)
        p = np.bincount(lab, weights=P * length, minlength=M) / ln
        with np.errstate(all="ignore"):
            t.append(np.bincount(lab, weights=np.where(P > 0, tau * N / P, np.nan), minlength=M))
            s = se_time(n, p, tau)
            if D >= MIN_DAYS:
                R = np.where(P > 0, tau * (Nd[i] - (N / P) * Pd[i]) / P, 0.0)
                G = np.zeros((M, D))
                np.add.at(G, lab, R.T)
                s = np.maximum(s, np.sqrt(D / (D - 1.0) * (G ** 2).sum(1)))
        se.append(s)
    return {"time": t[0], "se_time": se[0], "lost": t[0] - t[1], "se_lost": np.hypot(se[0], se[1]), "length": ln, "days": D}


def readable(Nd, Pd, length, group, tau: float, target: float | None = None, mode: str = "time") -> tuple[Merged, dict]:
    """Merged segments meeting the target, and their values. ``mode`` "time": standard error of the peak time
    per vehicle within ``target`` of it (default :data:`REL_TARGET`); "lost": standard error of lost time
    within ``target`` seconds per 30 m (default :data:`LOST_TARGET`)."""
    n = 1 if mode == "time" else 2                       # time per vehicle is judged on the peak alone
    m = merge(Nd[:n].sum(1), Pd[:n].sum(1), length, group, tau, mode, target, days=(Nd[:n], Pd[:n]))
    return m, values(Nd, Pd, m.lab, np.asarray(length, float), tau)


SLOW_FACTOR = 2.0


def slow_spots(time, se_time, length, candidate, factor: float = SLOW_FACTOR, days: int | None = None) -> tuple[np.ndarray, float]:
    """Segments where vehicles take significantly more than ``factor`` times the typical time per metre.

    ``candidate``: the segments that may be judged (typically read, between stop areas, away from termini).
    The typical time per 30 m is the length-weighted median over them; a candidate is slow when the lower 95 %
    bound of its time per 30 m is above ``factor`` times it, with Student's t on ``days`` - 1 degrees of freedom
    (normal when ``days`` is None or below :data:`MIN_DAYS`, where only sampling error is known). Returns (slow, typical)."""
    time, se_time, length = (np.asarray(x, float) for x in (time, se_time, length))
    ok = np.asarray(candidate, bool) & np.isfinite(time) & np.isfinite(se_time) & (length > 0)
    if not ok.any():
        return ok, float("nan")
    pace, w = time[ok] * REF_LEN / length[ok], length[ok]
    order = np.argsort(pace)
    typical = float(pace[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)])
    with np.errstate(all="ignore"):
        q = t_crit(days - 1.0) if days is not None and days >= MIN_DAYS else Z
        low = (time - q * se_time) * REF_LEN / length
    return ok & (low > factor * typical), typical


def verdict(before: float, se_before: float, after: float, se_after: float, days_before: int, days_after: int) -> str:
    """"too_few_days", "shorter", "longer" or "not_detected" for a before / after pair."""
    if min(days_before, days_after) < MIN_DAYS or not np.isfinite(after - before):
        return "too_few_days"
    df = float(welch_df(se_before, se_after, days_before, days_after))
    if abs(after - before) <= t_crit(df if np.isfinite(df) else np.inf) * np.hypot(se_before, se_after):
        return "not_detected"
    return "shorter" if after < before else "longer"


def verdicts(before, se_before, after, se_after, days_before: int, days_after: int, q: float = FDR) -> list[str | None]:
    """:func:`verdict` for every segment of one direction, with the false discovery rate of the flags held at ``q``
    (Benjamini-Hochberg on the two-sided Welch t p-values). NaN pairs give None."""
    from .stats import bh
    b, sb, a, sa = (np.asarray(x, float) for x in (before, se_before, after, se_after))
    ok = np.isfinite(a - b) & np.isfinite(sb) & np.isfinite(sa)
    out: list[str | None] = [None if not o else "too_few_days" for o in ok]
    if min(days_before, days_after) < MIN_DAYS:
        return out
    df = welch_df(sb, sa, days_before, days_after)
    with np.errstate(all="ignore"):
        t = (a - b) / np.hypot(sb, sa)
    p = np.array([t_sf2(t[i], df[i] if np.isfinite(df[i]) else np.inf) if ok[i] else np.nan for i in range(len(a))])
    hit = bh(p, q)
    for i in np.flatnonzero(ok):
        out[i] = ("shorter" if a[i] < b[i] else "longer") if hit[i] else "not_detected"
    return out
