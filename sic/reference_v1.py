# Signal-Invariance Criterion
# Copyright (C) 2026 Sofiane Boutgajouft
# Licensed under the GNU Affero General Public License v3 or later.

"""Measuring whether a statistic can be published without revealing the signal.

A statistic computed on a trade sequence is *signal-invariant* if, holding the
exit architecture fixed, its value does not depend on the rule that generated the
entries. Such a statistic carries no information about that rule, so no adversary
extracts any, whatever its resources or methods.

This module measures the departure from invariance, and bounds what an adversary
can achieve from it. It contains no attack code: the adversary models here exist
to validate the bound, not to break anything.

    import sic

    design = sic.Design(sequences)          # {(signal, architecture): r_array}
    report = sic.measure(design, sic.DEFAULT_STATISTICS)
    print(report)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Design", "measure", "InvarianceReport", "capacity_bound", "fano_accuracy",
    "DEFAULT_STATISTICS", "SAFE_SPREAD",
]

SAFE_SPREAD = 1e-9
"""Spread below which a statistic is treated as invariant.

Exact zero is the meaningful value: a statistic determined by the architecture
alone takes identical values across signals, and floating-point noise is the only
reason to allow a tolerance at all.
"""


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def _atoms(r: np.ndarray, tol: float = 0.02, mass_min: float = 0.03):
    """Values carrying non-negligible probability mass."""
    vals, counts = np.unique(np.round(r, 3), return_counts=True)
    keep = counts / len(r) >= mass_min
    return sorted(vals[keep].tolist())


def stat_stop(r):
    """Location of the dominant negative atom."""
    neg = [v for v in _atoms(r) if v < -0.02]
    return min(neg) if neg else np.nan


def stat_target(r):
    """Location of the dominant positive atom."""
    pos = [v for v in _atoms(r) if v > 0.02]
    return max(pos) if pos else np.nan


def stat_reward_risk(r):
    """Ratio of target to stop. Fixed by barrier placement, hence invariant."""
    s, t = stat_stop(r), stat_target(r)
    return abs(t / s) if np.isfinite(s) and np.isfinite(t) and s != 0 else np.nan


def stat_n_atoms(r):
    """Number of distinct exit levels carrying mass."""
    return float(len(_atoms(r)))


def stat_atom_at_zero(r):
    """Whether a mass point sits at zero, which a breakeven produces."""
    return 1.0 if any(abs(v) < 0.02 for v in _atoms(r)) else 0.0


def stat_intermediate_atom(r):
    """Whether a mass point sits strictly between zero and the target."""
    t = stat_target(r)
    if not np.isfinite(t):
        return 0.0
    return 1.0 if any(0.02 < v < t - 0.02 for v in _atoms(r)) else 0.0


def stat_support_range(r):
    """Extent of the support carrying mass."""
    a = _atoms(r)
    return float(max(a) - min(a)) if a else np.nan


def stat_continuous_share(r):
    """Share of outcomes away from the atoms.

    This one reads *mass* rather than structure and is expected to leak. It is
    included as a control: a protocol that reported every candidate as safe
    would not be measuring anything.
    """
    on = sum(float(np.mean(np.isclose(r, v, atol=0.02))) for v in _atoms(r))
    return 1.0 - on


def stat_win_rate(r):
    """Fraction of positive outcomes. Measures signal quality, hence leaks."""
    return float(np.mean(r > 0.02))


def stat_mean(r):
    return float(np.mean(r))


def stat_t(r):
    sd = np.std(r, ddof=1)
    return float(np.mean(r) * np.sqrt(len(r)) / sd) if sd > 0 else np.nan


def stat_skewness(r):
    n = len(r); sd = np.std(r, ddof=1)
    if n < 3 or sd == 0:
        return np.nan
    m = np.mean(r)
    return float(n / ((n-1)*(n-2)) * np.sum(((r - m) / sd) ** 3))


DEFAULT_STATISTICS: Dict[str, Callable[[np.ndarray], float]] = {
    "stop": stat_stop,
    "target": stat_target,
    "reward_risk": stat_reward_risk,
    "n_atoms": stat_n_atoms,
    "atom_at_zero": stat_atom_at_zero,
    "intermediate_atom": stat_intermediate_atom,
    "support_range": stat_support_range,
    "continuous_share": stat_continuous_share,
    "win_rate": stat_win_rate,
    "mean": stat_mean,
    "t": stat_t,
    "skewness": stat_skewness,
}


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------
class Design:
    """A crossed design of signals and exit architectures.

    ``sequences`` maps ``(signal, architecture)`` to an array of R-multiples.
    Several replicates per cell are supported by passing a list of arrays.

    The signal set must be rich enough for the converse to bite: it should span
    strategies of genuinely different predictive quality. A design containing
    only similar strategies understates how much outcome statistics vary and
    will report leaking statistics as safe.
    """

    def __init__(self, sequences: Mapping[Tuple[str, str], object],
                 min_trades: int = 50):
        self.cells: Dict[Tuple[str, str], list] = {}
        for key, val in sequences.items():
            arrs = val if isinstance(val, (list, tuple)) else [val]
            good = [np.asarray(a, float) for a in arrs
                    if len(np.asarray(a)) >= min_trades]
            if good:
                self.cells[key] = good
        if not self.cells:
            raise ValueError("no cell has enough trades")
        self.signals = sorted({k[0] for k in self.cells})
        self.architectures = sorted({k[1] for k in self.cells})

    def __repr__(self):
        n = sum(len(v) for v in self.cells.values())
        return (f"<Design {len(self.signals)} signals x "
                f"{len(self.architectures)} architectures, {n} sequences>")

    def evaluate(self, statistics: Mapping[str, Callable]) -> dict:
        """Compute every statistic on every sequence."""
        out = {name: {} for name in statistics}
        for key, arrs in self.cells.items():
            for name, fn in statistics.items():
                vals = []
                for a in arrs:
                    try:
                        v = float(fn(a))
                    except Exception:
                        v = np.nan
                    vals.append(v)
                out[name][key] = vals
        return out


# --------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------
def capacity_bound(delta: float, sigma: float) -> float:
    """Upper bound on mutual information, in nats.

    An adversary reading a statistic is decoding a channel whose signal-to-noise
    ratio is delta^2 / sigma^2, where delta is the spread across signals and
    sigma the sampling variability at fixed signal. Gaussian channel capacity
    bounds what any decoder can extract.
    """
    if sigma <= 1e-12:
        return 0.0 if delta <= 1e-12 else np.inf
    return 0.5 * np.log1p((delta / sigma) ** 2)


def fano_accuracy(info_nats: float, n_classes: int) -> float:
    """Maximum accuracy of any decoder, via Fano's inequality.

    The bound is valid but not tight at small ``n_classes``: with zero
    information and ten classes it permits 26.8 percent where the truth is 10.
    Read it as a guarantee that no decoder exceeds the value, not as an estimate
    of what one achieves. For the delta = 0 case the invariance argument is
    exact and should be preferred.
    """
    if not np.isfinite(info_nats):
        return 1.0
    if n_classes < 2:
        return 1.0
    pe = (np.log(n_classes) - info_nats - np.log(2)) / np.log(n_classes - 1)
    return float(min(1.0, max(1.0 / n_classes, 1.0 - max(pe, 0.0))))


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
@dataclass
class StatResult:
    name: str
    signal_spread: float
    architecture_spread: float
    sampling_sd: float
    info_nats: float
    bound: float
    attacker: Optional[float] = None

    @property
    def invariant(self) -> bool:
        return self.signal_spread < SAFE_SPREAD

    @property
    def useful(self) -> bool:
        return self.architecture_spread > 1e-6

    @property
    def verdict(self) -> str:
        if self.invariant:
            return "publishable" if self.useful else "invariant but uninformative"
        return "leaks"


class InvarianceReport:
    def __init__(self, results: Sequence[StatResult], n_signals: int,
                 n_architectures: int, n_sequences: int):
        self.results = list(results)
        self.n_signals = n_signals
        self.n_architectures = n_architectures
        self.n_sequences = n_sequences

    @property
    def publishable(self):
        return [r.name for r in self.results if r.verdict == "publishable"]

    @property
    def leaking(self):
        return [r.name for r in self.results if r.verdict == "leaks"]

    def to_dict(self):
        return {
            "design": {"signals": self.n_signals,
                       "architectures": self.n_architectures,
                       "sequences": self.n_sequences},
            "statistics": [r.__dict__ for r in self.results],
            "publishable": self.publishable,
            "leaking": self.leaking,
        }

    def __str__(self):
        w = max(len(r.name) for r in self.results) + 2
        head = (f"{'statistic':<{w}}{'signal':>10}{'architecture':>14}"
                f"{'bound':>9}{'attacker':>10}   verdict")
        lines = [f"Design: {self.n_signals} signals x {self.n_architectures} "
                 f"architectures, {self.n_sequences} sequences", "", head,
                 "=" * (len(head) + 4)]
        for r in sorted(self.results, key=lambda x: x.signal_spread):
            att = f"{r.attacker*100:.1f}%" if r.attacker is not None else "--"
            lines.append(f"{r.name:<{w}}{r.signal_spread:>10.6f}"
                         f"{r.architecture_spread:>14.4f}{r.bound*100:>8.1f}%"
                         f"{att:>10}   {r.verdict}")
        lines += ["", f"publishable: {', '.join(self.publishable) or 'none'}",
                  f"leaking:     {', '.join(self.leaking) or 'none'}"]
        return "\n".join(lines)

    __repr__ = __str__


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------
def measure(design: Design,
            statistics: Optional[Mapping[str, Callable]] = None,
            *, attackers: bool = True, seed: int = 0) -> InvarianceReport:
    """Measure departure from invariance for each statistic.

    Two quantities per statistic. The *signal spread* is the dispersion across
    signals at fixed architecture: this is the leak. The *architecture spread*
    is the dispersion across architectures at fixed signal: this is the utility.
    A statistic is publishable when the first is zero and the second is not.

    When ``attackers`` is set and scikit-learn is available, classifiers are
    trained to identify the signal from each statistic, validated on held-out
    architectures. This validates the bound rather than establishing safety:
    the guarantee for a zero-spread statistic comes from the argument, not from
    an attacker failing.
    """
    stats = dict(statistics or DEFAULT_STATISTICS)
    values = design.evaluate(stats)
    n_seq = sum(len(v) for v in design.cells.values())
    results = []

    for name in stats:
        cell = values[name]

        # leak: spread across signals, at fixed architecture
        leaks = []
        for arch in design.architectures:
            v = [np.nanmean(cell[(s, arch)]) for s in design.signals
                 if (s, arch) in cell]
            v = [x for x in v if np.isfinite(x)]
            if len(v) >= 2:                      # ddof=1 est défini dès 2
                leaks.append(np.std(v, ddof=1))
        # utility: spread across architectures, at fixed signal
        utils = []
        for sig in design.signals:
            v = [np.nanmean(cell[(sig, a)]) for a in design.architectures
                 if (sig, a) in cell]
            v = [x for x in v if np.isfinite(x)]
            if len(v) >= 2:
                utils.append(np.std(v, ddof=1))
        # sampling noise: spread across replicates within a cell
        sds = [np.std(v, ddof=1) for v in cell.values()
               if len(v) > 1 and np.all(np.isfinite(v))]

        delta = float(np.mean(leaks)) if leaks else np.nan
        util = float(np.mean(utils)) if utils else np.nan
        sd = float(np.mean(sds)) if sds else 0.0
        info = capacity_bound(delta if np.isfinite(delta) else 0.0, sd)
        bound = fano_accuracy(info, len(design.signals))

        acc = None
        if attackers:
            acc = _attack(design, cell, seed=seed)
        results.append(StatResult(name, delta, util, sd, info, bound, acc))

    return InvarianceReport(results, len(design.signals),
                            len(design.architectures), n_seq)


def _attack(design: Design, cell: dict, *, seed: int = 0) -> Optional[float]:
    """Best identification accuracy over several classifiers.

    Validation holds out entire architectures, so a model is tested on
    configurations never seen in training. Without this it memorises
    signal-architecture pairs instead of learning to discriminate.
    """
    X, ysig, yarch = [], [], []
    for (s, a), vals in cell.items():
        for v in vals:
            if np.isfinite(v):
                X.append([v]); ysig.append(s); yarch.append(a)
    if len(X) < 40:
        return None
    X = np.array(X); ysig = np.array(ysig); yarch = np.array(yarch)
    groups = {a: i for i, a in enumerate(sorted(set(yarch)))}
    g = np.array([groups[a] for a in yarch])

    models = [None]
    try:
        from sklearn.ensemble import (RandomForestClassifier,
                                      GradientBoostingClassifier)
        from sklearn.neighbors import KNeighborsClassifier
        models += [lambda: KNeighborsClassifier(5),
                   lambda: RandomForestClassifier(300, random_state=seed,
                                                  n_jobs=-1),
                   lambda: GradientBoostingClassifier(n_estimators=150,
                                                      max_depth=3,
                                                      random_state=seed)]
    except ImportError:
        pass

    best = 0.0
    for mk in models:
        ok = tot = 0
        for fold in range(min(4, len(groups))):
            te = g % min(4, len(groups)) == fold
            tr = ~te
            if te.sum() == 0 or tr.sum() == 0 or len(set(ysig[tr])) < 2:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            A = (X[tr] - mu) / sd
            B = (X[te] - mu) / sd
            if mk is None:
                pred = [ysig[tr][int(np.argmin(((A - b) ** 2).sum(1)))] for b in B]
            else:
                m = mk(); m.fit(A, ysig[tr]); pred = m.predict(B)
            ok += int((np.array(pred) == ysig[te]).sum()); tot += int(te.sum())
        if tot:
            best = max(best, ok / tot)
    return best
