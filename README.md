# Signal-Invariance Criterion

Measure whether a statistic computed on a trade sequence can be published
without revealing the rule that generated the trades.

A statistic is **signal-invariant** if, holding the exit architecture fixed, its
value does not depend on which signal produced the entries. Such a statistic
carries no information about that signal, so no adversary extracts any, whatever
its resources or methods. This is a structural guarantee, not the usual empirical
one in which a defence is called safe because the attacks its designer imagined
happened to fail.

## Install

```bash
pip install -e .
pip install -e ".[attackers]"   # adds scikit-learn for the validation models
```

## Use

```python
import sic

design = sic.Design(sequences)      # {(signal, architecture): r_multiples}
print(sic.measure(design))
```

```
statistic              signal  architecture    bound  attacker   verdict
========================================================================
target               0.000000        0.8165    36.9%     25.0%   publishable
reward_risk          0.000000        0.8165    36.9%     25.0%   publishable
n_atoms              0.000000        0.5000    36.9%     25.0%   publishable
atom_at_zero         0.000000        0.5000    36.9%     25.0%   publishable
win_rate             0.157938        0.0318   100.0%     91.7%   leaks
t                    6.976060        4.6899   100.0%     47.9%   leaks
```

## The two numbers

| Column | Meaning |
|--------|---------|
| `signal` | dispersion across signals at fixed architecture. This is the leak. |
| `architecture` | dispersion across architectures at fixed signal. This is the utility. |

A statistic is publishable when the first is zero and the second is not. Zero is
the meaningful threshold, not "small": a quantity determined by the architecture
alone takes identical values across signals, and any positive dispersion means
an adversary with enough data can exploit it.

## Which statistics pass, and why

The exit architecture fixes the **structure of the support** of the R-multiple
distribution, that is, where outcomes can land. The signal fixes the
**probabilities** on that support. Statistics reading the structure are
invariant; statistics reading the mass are not.

The reward-to-risk ratio is the ratio of two barrier distances, both set when the
position opens, before any outcome exists. No entry decision can move them. The
win rate, by contrast, is a measure of predictive quality, so it reports on the
signal by construction. It cannot be made safe by aggregation or by noise: it is
the leak.

## The bound

An adversary reading a statistic is decoding a noisy channel whose
signal-to-noise ratio is the ratio of between-signal spread to sampling
variability. Gaussian channel capacity bounds the information available, and
Fano's inequality converts it into a bound on identification accuracy that holds
for any decoder.

```python
info = sic.capacity_bound(delta, sigma)
sic.fano_accuracy(info, n_signals)
```

Two caveats. Fano is valid but loose at small class counts: with zero information
and ten signals it permits 26.8 percent where the truth is 10. Read it as a
guarantee that no decoder exceeds the value, not as an estimate of what one
achieves. And for the zero-spread case the invariance argument is exact, so it
should be preferred over the bound.

## The attackers

`measure` trains classifiers to identify the signal from each statistic,
validated on held-out architectures. They are here to **validate the bound**, not
to establish safety. A zero-spread statistic is safe because there is nothing in
it to find, not because these particular models failed.

Their other role is as a positive control. If they cannot identify the signal
even from statistics known to leak, the design is inadequate and no conclusion
about safety can be drawn from their failure elsewhere.

## Designing the experiment

The signal set must span genuinely different predictive quality. A design of
similar strategies understates how much outcome statistics vary and will report
leaking statistics as safe. We found this the hard way: an earlier design with
five architectures and fifty points reported five statistics indistinguishable at
exactly chance, three of which leak badly under a larger design.

Include a random-entry rule with no edge and, if you can construct one, an oracle
with a large edge. They bracket the range.

## Scope

This measures disclosure of *summary statistics*. A counterparty holding a full
trade record, with instruments and dates, has considerably more to work with; a
statistic being safe to publish does not make a track record safe to hand over.

Reading barrier geometry in units of risk requires the strategy to size positions
by risk. Where sizing is a fixed fraction of the portfolio, only a
dispersion-normalised reading is available and absolute levels are not
identifiable.

Signal invariance protects the signal. It says nothing about whether the strategy
is any good.

## Tests

```bash
python tests/test_core.py
```

## Citation

Boutgajouft, S. (2026). Auditing a Black-Box Trading Strategy Without Exposing
It. Working paper.

## License

GNU Affero General Public License v3 or later. Free for academic and research
use. Any modified version that is distributed, or run as a networked service,
must itself be released under the AGPL.
