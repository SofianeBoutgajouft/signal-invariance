"""Original descriptive signal/architecture spreads; no privacy verdict.

The same 12 statistic definitions and ddof=1 spreads as version 1 are retained,
except continuous_share counts a union rather than double-counting close atoms.
Missing cells are reported, not silently converted into a zero spread.
"""
from pathlib import Path
import importlib.util
import sys
import numpy as np
from .core import stat_continuous_share

_path = Path(__file__).resolve().parent / 'reference_v1.py'
_spec = importlib.util.spec_from_file_location('sic._reference_v1', _path)
_old = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _old
_spec.loader.exec_module(_old)
ORIGINAL_STATISTICS = dict(_old.DEFAULT_STATISTICS)
ORIGINAL_STATISTICS['continuous_share'] = stat_continuous_share

def evaluate_history(history, statistics=None, *, unit):
    """Evaluate one history without requiring alternative signals.

    Default barrier statistics require caller-supplied initial-risk R-multiples.
    Other units require explicit custom statistics; units cannot be inferred.
    """
    r = np.asarray(history, float)
    if r.ndim != 1 or len(r) < 2 or not np.all(np.isfinite(r)):
        raise ValueError('finite history of at least two outcomes required')
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError('state input unit')
    if statistics is None and unit != 'initial-risk R-multiple':
        raise ValueError('default geometry statistics require initial-risk R-multiples')
    stats = ORIGINAL_STATISTICS if statistics is None else statistics
    values = {}
    for name, fn in stats.items():
        v = float(fn(r))
        if np.isinf(v): raise ValueError('infinite statistic')
        values[name] = v if np.isfinite(v) else None
    return {'unit': unit, 'n': len(r), 'statistics': values,
            'scope': 'single-history readings; no signal-invariance conclusion'}

def measure_spreads(design, statistics=None, *, attackers=False, seed=0):
    """Restore v1 descriptive dimensions and optional held-out classifiers.

    Input is a validated complete crossed Design. Classifier accuracy is empirical
    evidence on finite observed statistics, never an adversary-universal bound.
    As in v1, optional scikit-learn adds three models to the built-in 1-NN.
    Missing outputs invalidate spread summaries; attacker uses finite values only
    and therefore does not assess leakage carried by missingness.
    """
    stats = ORIGINAL_STATISTICS if statistics is None else dict(statistics)
    rows = []
    for name, fn in stats.items():
        cells = {}
        for key, histories in design.cells.items():
            vals = [float(fn(r)) for r in histories]
            if any(np.isinf(v) for v in vals): raise ValueError('infinite statistic')
            cells[key] = vals
        missing = sum(not np.isfinite(v) for vs in cells.values() for v in vs)
        means = {k: float(np.mean(v)) for k,v in cells.items()}
        signal = architecture = sampling = None
        if not missing:
            signal = float(np.mean([np.std([means[s,a] for s in design.signals],ddof=1) for a in design.architectures]))
            if len(design.architectures)>1:
                architecture = float(np.mean([np.std([means[s,a] for a in design.architectures],ddof=1) for s in design.signals]))
            if all(len(v)>1 for v in cells.values()):
                sampling = float(np.mean([np.std(v,ddof=1) for v in cells.values()]))
        finite_count = sum(np.isfinite(v) for vs in cells.values() for v in vs)
        finite_signals = {s for (s,a), vs in cells.items() if any(np.isfinite(v) for v in vs)}
        finite_arches = {a for (s,a), vs in cells.items() if any(np.isfinite(v) for v in vs)}
        eligible = finite_count>=40 and len(finite_signals)==len(design.signals) and len(finite_arches)>1
        # Missing-value filtering can invalidate held-out folds. Keep the optional
        # attack unavailable in that case, while distribution diagnostics retain it.
        acc = _old._attack(design,cells,seed=seed) if attackers and eligible and not missing else None
        rows.append({'name':name,'signal_spread':signal,'architecture_spread':architecture,
                     'sampling_sd':sampling,'missing_histories':int(missing),
                     'attacker_accuracy':acc,'attacker_requested':attackers,
                     'status':'missing_estimates' if missing else 'descriptive_only'})
    return {'signals':len(design.signals),'architectures':len(design.architectures),
            'statistics':rows,'scope':'original descriptive measurements; no publishable/leaks verdict or fitted information bound'}
