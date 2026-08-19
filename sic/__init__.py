# Signal-Invariance Criterion
# Copyright (C) 2026 Sofiane Boutgajouft
# Licensed under the GNU Affero General Public License v3 or later.

"""Signal-Invariance Criterion.

Measure whether a statistic computed on a trade sequence can be published
without revealing the rule that generated the trades.

    import sic
    design = sic.Design(sequences)
    print(sic.measure(design))
"""

from .core import (
    Design,
    InvarianceReport,
    StatResult,
    capacity_bound,
    fano_accuracy,
    measure,
    DEFAULT_STATISTICS,
    SAFE_SPREAD,
)

__version__ = "1.0.0"
__all__ = ["Design", "measure", "InvarianceReport", "StatResult",
           "capacity_bound", "fano_accuracy", "DEFAULT_STATISTICS",
           "SAFE_SPREAD"]
