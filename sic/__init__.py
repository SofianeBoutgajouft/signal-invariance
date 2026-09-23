"""Finite-history diagnostics. No empirical result certifies non-disclosure."""
from .core import (Design, measure, DEFAULT_STATISTICS, detected_atoms,
                   gaussian_information_bound, capacity_bound, fano_accuracy,
                   randomized_response_channel, posterior_accuracy_bound,
                   audit_concurrency, audit_holding)
__version__ = '2.1.0'

from .original_metrics import evaluate_history, measure_spreads, ORIGINAL_STATISTICS
