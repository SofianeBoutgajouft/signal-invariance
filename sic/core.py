# Copyright (C) 2026 Sofiane Boutgajouft
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Descriptive statistics and conditional distribution tests, not privacy certificates.

Every test assumes independent replicate histories and within-architecture
exchangeability under its null. Shared market paths and bootstrap resamples do
not automatically satisfy this assumption. Missing estimates are encoded as
observable outcomes. Tests address the supplied finite design only.
"""
from dataclasses import dataclass, asdict
from itertools import combinations
import math
import numpy as np


def detected_atoms(r, mass_min=0.03, decimals=3):
    """Frequency-filtered rounded levels, NOT the population support."""
    r = np.asarray(r, float)
    if r.ndim != 1 or not len(r) or not np.all(np.isfinite(r)):
        raise ValueError('r must be a nonempty finite vector')
    if not 0 < mass_min <= 1:
        raise ValueError('mass_min must lie in (0, 1]')
    v, n = np.unique(np.round(r, decimals), return_counts=True)
    return v[n / len(r) >= mass_min]


def stat_stop(r):
    a = detected_atoms(r); a = a[a < -0.02]
    return float(a.min()) if len(a) else np.nan


def stat_target(r):
    a = detected_atoms(r); a = a[a > 0.02]
    return float(a.max()) if len(a) else np.nan


def stat_reward_risk(r):
    s, t = stat_stop(r), stat_target(r)
    return float(abs(t / s)) if np.isfinite(s) and np.isfinite(t) else np.nan


def stat_continuous_share(r):
    # Count membership in the union, so nearby detected levels cannot double count.
    a = detected_atoms(r)
    on = np.any(np.isclose(np.asarray(r)[:, None], a[None, :], atol=.02, rtol=0), axis=1)
    return float(1 - on.mean())


def stat_t(r):
    sd = np.std(r, ddof=1)
    return float(np.mean(r) * np.sqrt(len(r)) / sd) if sd > 0 else np.nan


DEFAULT_STATISTICS = {
    'stop': stat_stop, 'target': stat_target, 'reward_risk': stat_reward_risk,
    'n_atoms': lambda r: float(len(detected_atoms(r))),
    'atom_at_zero': lambda r: float(np.any(np.abs(detected_atoms(r)) < .02)),
    'continuous_share': stat_continuous_share,
    'win_rate': lambda r: float(np.mean(np.asarray(r) > .02)),
    'mean': lambda r: float(np.mean(r)), 't': stat_t,
}


class Design:
    """Complete crossed design; each value is a vector or a list of vectors.

    Reject invalid and short histories rather than silently selecting them out.
    Pass independent_replicates=True to measure only when the design warrants it.
    """
    def __init__(self, sequences, min_trades=2):
        if not isinstance(min_trades, int) or min_trades < 2:
            raise ValueError('min_trades must be an integer >= 2')
        self.cells = {}
        for key, value in sequences.items():
            if not isinstance(key, tuple) or len(key) != 2 or not all(isinstance(k, str) for k in key):
                raise ValueError('keys must be (signal_name, architecture_name) strings')
            if isinstance(value, np.ndarray) and value.ndim == 1:
                arrays = [value]
            elif isinstance(value, (list, tuple)) and value and np.isscalar(value[0]):
                arrays = [value]
            else:
                arrays = list(value)
            if not arrays:
                raise ValueError(f'empty cell: {key}')
            checked = []
            for arr in arrays:
                x = np.asarray(arr, float)
                if x.ndim != 1 or len(x) < min_trades or not np.all(np.isfinite(x)):
                    raise ValueError(f'invalid or short history in {key}')
                checked.append(x.copy())
            self.cells[key] = checked
        self.signals = sorted({s for s, a in self.cells})
        self.architectures = sorted({a for s, a in self.cells})
        if len(self.signals) < 2 or not self.architectures:
            raise ValueError('at least two signals and one architecture required')
        expected = {(s, a) for s in self.signals for a in self.architectures}
        if set(self.cells) != expected:
            raise ValueError('incomplete crossed design; supply all cells explicitly')


@dataclass
class Result:
    name: str
    descriptive_mean_spread: float | None
    missing_rate_by_cell: dict
    distribution_distance: float
    p_value: float | None
    p_holm: float | None
    status: str


def _encoded(x):
    """Injective encoding of finite values and a distinct missing symbol.

    Pooled, label-free scaling is unchanged by permutation. Scale is not learned
    from labels. All replicate outcomes, including missing ones, are retained.
    """
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    out = []
    for col in x.T:
        missing = ~np.isfinite(col)
        finite = col[~missing]
        mu = finite.mean() if len(finite) else 0.
        sd = finite.std() if len(finite) else 1.
        sd = sd if sd > 1e-12 else 1.
        out.extend([np.where(missing, 0., (col-mu)/sd), missing.astype(float)])
    return np.array(out).T


def _distance_test(x, labels, architectures, permutations, rng):
    z = _encoded(x)
    distance = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    groups = [np.flatnonzero(architectures == a) for a in np.unique(architectures)]
    signals = np.unique(labels)
    def score(y):
        scores = []
        for ix in groups:
            for s, t in combinations(signals, 2):
                ii, jj = ix[y[ix] == s], ix[y[ix] == t]
                # Biased empirical energy distance is nonnegative and valid as
                # a permutation statistic. No asymptotic p-value is used.
                scores.append(2*distance[np.ix_(ii,jj)].mean()
                              - distance[np.ix_(ii,ii)].mean()
                              - distance[np.ix_(jj,jj)].mean())
        return float(np.mean(scores))
    observed = score(labels)
    if not permutations:
        return observed, None
    exceed = 0
    for _ in range(permutations):
        shuffled = labels.copy()
        for ix in groups:
            shuffled[ix] = rng.permutation(shuffled[ix])
        exceed += score(shuffled) >= observed - 1e-12
    return observed, (1+exceed)/(permutations+1)


def measure(design, statistics=None, *, independent_replicates=False,
            permutations=199, alpha=.05, seed=0):
    """Return diagnostics; never labels a statistic safe or publishable.

    Includes an omnibus joint test. Holm correction covers all scalar tests and
    the joint test in this call. Additional calls require their own multiplicity
    plan. A significant test is evidence of a distribution difference, not an
    estimate of optimal attack accuracy. A non-significant test is inconclusive.
    """
    if not isinstance(permutations, int) or permutations < 0 or not 0 < alpha < 1:
        raise ValueError('invalid permutations or alpha')
    stats = dict(DEFAULT_STATISTICS if statistics is None else statistics)
    if not stats or 'joint' in stats:
        raise ValueError('provide statistics; joint is a reserved name')
    rows, labels, arches, keys = [], [], [], []
    for (s,a), histories in sorted(design.cells.items()):
        for r in histories:
            # Unexpected exceptions are errors, not silently missing estimates.
            vals = [float(fn(r)) for fn in stats.values()]
            if any(np.isinf(v) for v in vals):
                raise ValueError('infinite statistic; return NaN for non-identification')
            rows.append(vals); labels.append(s); arches.append(a); keys.append((s,a))
    x = np.asarray(rows); labels=np.array(labels); arches=np.array(arches)
    can_test = independent_replicates and min(map(len, design.cells.values())) >= 2 and permutations > 0
    rng = np.random.default_rng(seed)
    results = []
    for j, name in enumerate([*stats, 'joint']):
        values = x[:,j] if name != 'joint' else x
        missing, means = {}, {}
        if name != 'joint':
            for key in design.cells:
                ix = [i for i,k in enumerate(keys) if k == key]
                vals = x[ix,j]; finite = vals[np.isfinite(vals)]
                missing[str(key)] = float(1-len(finite)/len(vals))
                means[key] = float(finite.mean()) if len(finite) else np.nan
            spreads = []
            for a in design.architectures:
                v = [means[(s,a)] for s in design.signals]
                if np.all(np.isfinite(v)):
                    spreads.append(float(np.std(v)))
            delta = float(np.mean(spreads)) if len(spreads)==len(design.architectures) else None
        else:
            delta = None
        dist,p = _distance_test(values, labels, arches, permutations if can_test else 0, rng)
        status = 'not_tested' if p is None else 'no_difference_detected_not_a_guarantee'
        results.append(Result(name, delta, missing, dist, p, None, status))
    if can_test:
        order = sorted(range(len(results)), key=lambda i: results[i].p_value)
        previous = 0.
        for rank,i in enumerate(order):
            adjusted = min(1., max(previous, (len(results)-rank)*results[i].p_value))
            results[i].p_holm = adjusted; previous = adjusted
            if adjusted <= alpha:
                results[i].status = 'distribution_difference_detected'
    return {
        'scope': 'finite supplied design; no privacy certification',
        'independent_replicates_asserted': bool(independent_replicates),
        'signals': len(design.signals), 'architectures': len(design.architectures),
        'histories': len(x), 'permutations': permutations if can_test else 0,
        'statistics': [asdict(r) for r in results],
    }


def gaussian_information_bound(delta, sigma, *, assume_gaussian_additive_independent=False):
    """Nats, ONLY under T=mu(S)+Z, Z independent Gaussian with sd sigma.

    delta is the population standard deviation of mu(S) under the specified
    prior. Plug-in estimates do not automatically provide a confidence bound.
    The required flag records a caller assertion; it does not validate it.
    """
    if not assume_gaussian_additive_independent:
        raise ValueError('Gaussian additive independent noise must be justified explicitly')
    if not np.isfinite(delta) or not np.isfinite(sigma) or delta < 0 or sigma < 0:
        raise ValueError('delta and sigma must be finite and nonnegative')
    if sigma == 0:
        return 0. if delta == 0 else math.inf
    if delta == 0:
        return 0.
    log_snr = 2*(math.log(delta)-math.log(sigma))
    return float(.5*np.logaddexp(0., log_snr))


capacity_bound = gaussian_information_bound


def fano_accuracy(info_nats, n_classes):
    """Invert full Fano inequality for a UNIFORM K-class prior and true MI bound.

    Valid for binary classes too. Exact zero information returns 1/K. This
    function does not establish that its information input is a valid bound.
    """
    if not isinstance(n_classes, int) or n_classes < 2 or np.isnan(info_nats) or info_nats < 0:
        raise ValueError('need K >= 2 and a nonnegative information bound')
    if info_nats >= math.log(n_classes):
        return 1.
    if info_nats == 0:
        return 1/n_classes
    target = math.log(n_classes) - info_nats
    lo,hi = 0., 1-1/n_classes
    for _ in range(80):
        p=(lo+hi)/2
        h=-p*math.log(p)-(1-p)*math.log1p(-p)+p*math.log(n_classes-1)
        if h < target: lo=p
        else: hi=p
    return 1-(lo+hi)/2


def randomized_response_channel(epsilon, categories=2):
    """Analytic channel, rows true categories, columns disclosed categories.

    No production randomizer is provided. Reproducible simulation seeds must
    never be used as public randomness for a privacy-sensitive release.
    """
    if not np.isfinite(epsilon) or epsilon < 0 or not isinstance(categories,int) or categories < 2:
        raise ValueError('need finite epsilon >= 0 and categories >= 2')
    t = math.exp(-epsilon)
    if t == 0:
        raise ValueError('epsilon causes floating-point underflow; use symbolic probabilities')
    q = 1/(1+(categories-1)*t)
    out = np.full((categories,categories), t*q)
    np.fill_diagonal(out,q)
    return out


def posterior_accuracy_bound(epsilon, prior_max):
    """Bound from a proved pairwise likelihood-ratio guarantee, conditional on Z.

    prior_max is the greatest prior signal probability conditional on already
    disclosed information. This is not a measured bound on raw statistics.
    """
    if not np.isfinite(epsilon) or epsilon < 0 or not 0 < prior_max <= 1:
        raise ValueError('invalid epsilon or prior maximum')
    return 1/(1+(1/prior_max-1)*math.exp(-epsilon))


def audit_concurrency(entries, exits, declared_limit):
    """Count [entry,exit) intervals; exits precede entries at a tied timestamp.

    Each row must represent one position under an agreed position definition.
    Maximum is an observation/lower bound, never proof of a nominal limit.
    """
    en,ex=np.asarray(entries,float),np.asarray(exits,float)
    if en.ndim != 1 or en.shape != ex.shape or not len(en) or not np.all(np.isfinite(en)) or not np.all(np.isfinite(ex)) or np.any(ex<=en):
        raise ValueError('need matched finite intervals with exit > entry')
    if not isinstance(declared_limit,int) or declared_limit < 1:
        raise ValueError('declared_limit must be a positive integer')
    events=sorted([(v,1) for v in en]+[(v,-1) for v in ex])
    current=maximum=0
    for _,change in events:
        current+=change; maximum=max(maximum,current)
    return {'observed_maximum':maximum,'configured_limit_identified':False,
            'status':'contradicted_on_observed_history' if maximum>declared_limit else 'consistent_on_observed_history'}


def audit_holding(durations, declared_limit, *, unit):
    """Durations must already be computed in the explicitly agreed clock."""
    d=np.asarray(durations,float)
    if d.ndim != 1 or not len(d) or not np.all(np.isfinite(d)) or np.any(d<0) or not np.isfinite(declared_limit) or declared_limit<0 or not isinstance(unit,str) or not unit.strip():
        raise ValueError('finite nonnegative durations, limit, and explicit unit required')
    breaches=int(np.sum(d>declared_limit))
    return {'unit':unit,'observed_maximum':float(d.max()),'breaches':breaches,
            'configured_limit_identified':False,
            'status':'contradicted_on_observed_history' if breaches else 'consistent_on_observed_history'}
