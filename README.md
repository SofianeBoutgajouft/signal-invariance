# Signal-Invariance: audit and disclosure measurements

Code accompanying **Auditing a Black-Box Trading Strategy Without Exposing It**.

This package separates application of an audit to a supplied strategy history
from evaluation of disclosure statistics across a controlled crossed design.
Auditing an individual candidate does not require new entry variants or an
Object Store export. A historical reading is not a universal privacy guarantee.

## Run from the repository root

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python experiments/audit_candidates.py
python examples/quickstart.py
python experiments/run_all.py
```

Python >=3.10 and NumPy >=1.24 are required. The verified environment used
Python 3.12.14 and NumPy 2.3.5. The suite contains 41 tests. Optional original
classifier families require `python -m pip install -e ".[attackers]"`.
The local run tested only the built-in nearest-neighbor classifier.

## Single-history audit

`inputs/candidates/N1` through `N5` contain the supplied reference JSON, source
and earlier CSV for each case. `experiments/audit_candidates.py` regenerates
`results/candidates/`. All inputs retain hashes. Supplied source and executed
source identity has not been authenticated; the backtests were not rerun here.
Trade rows can be matched lots or partial exits, not separate positions.

`sic.evaluate_history(history, unit="initial-risk R-multiple")` exposes all
twelve original statistics for an independently justified R series. Other units
require explicit custom statistics. The candidate audit applies the original
mean, t-ratio and skewness formulas to gross entry-notional returns and records
positive gross share separately. It does not substitute these returns for R.
Its t-ratio is descriptive, not an independence-based significance test.

## Original descriptive signal-invariance measurements

```python
import sic
design = sic.Design(sequences)  # {(signal, architecture): histories}
report = sic.measure_spreads(design, attackers=True)
```

This restores the original `signal_spread`, `architecture_spread`, `sampling_sd`
and optional held-out-architecture attackers. The twelve statistic definitions
are in `sic.ORIGINAL_STATISTICS`; continuous share uses a union to avoid counting
nearby detected levels twice. Both spread axes use ddof=1 as in version 1.
Missing estimates make the affected summaries unavailable; they are not deleted
to produce an apparently invariant result. Insufficient architecture/history
coverage makes attack accuracy unavailable.

These are descriptive measurements, not a publishable/leaks decision or an
automatic information upper bound. `reference_v1.py` and `legacy/` preserve
original code for comparison and failure reproduction; use the documented
interfaces, not their old privacy verdicts.

## Complementary distribution diagnostic

`sic.measure(design, statistics=..., independent_replicates=False)` reports
descriptive distribution distances. Inferential permutation p-values require
a justified joint exchangeability design and independent replicate histories.
It preserves missing outputs and includes a joint test with within-call Holm
adjustment. Its descriptive mean spread uses ddof=0, unlike measure_spreads.
Shared-price histories or paired architectures require appropriate dependence
handling and must not be declared independent merely to obtain p-values.

## Reproduce the detailed ATR checks

```sh
python experiments/audit_n2_json.py inputs/N2_reference.json --output results/n2_reference
python experiments/n2_signal_invariance.py inputs/N2_reference.json --output results/n2_reference/signal_invariance.json
```

The first performs 24 record-level checks. The second reports ineligibility for
the distribution test on that one-signal design; it does not prevent the
single-history audit or establish leakage. No Object Store is required.

## Changes from version 1

Version 2.1 preserves the original measurement axes through measure_spreads and
provides a single-history interface. Reports are dictionaries rather than the
old InvarianceReport object; code using report.publishable must be changed.
Gaussian/Fano tools require explicit valid assumptions, not fitted spread alone.
The synthetic results include a reproducible counterexample to the former
automatic safety verdict. The original ten-signal/twelve-architecture market
experiment is not reproduced by this package.

The public software manual is in `docs/`. Manuscript text and editorial correspondence are distributed privately and are not included in this repository archive.
No prospective entry variants are required for the five-case audit or included
as completed results. Independent specialist review has not been obtained.
Preparing this archive does not update the remote repository or submit a paper.

## Provenance and license

The core software retains AGPL-3.0-or-later. The supplied case sources and exports
are reference research inputs; their original attribution and redistribution
rights have not been independently established by the software license.
Hashes identify files, not authenticated executions. See `CITATION.cff`.
