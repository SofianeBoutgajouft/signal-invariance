"""Tests. Run: python tests/test_core.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, sic

def synth(rr, win, n=400, seed=0, breakeven=False, continuous=0.0):
    rng = np.random.default_rng(seed)
    r = np.where(rng.random(n) < win, rr, -1.0)
    if breakeven:
        m = rng.random(n) < 0.15
        r[m] = 0.0
    if continuous:
        m = rng.random(n) < continuous
        r[m] = rng.normal(0, 0.5, m.sum())
    return r

def build(rr_values=(1.0, 2.0, 3.0), win_values=(0.25, 0.35, 0.45, 0.55)):
    seqs = {}
    for i, w in enumerate(win_values):
        for rr in rr_values:
            seqs[(f"sig{i}", f"rr{rr}")] = [
                synth(rr, w, seed=100*i + int(rr*10) + k) for k in range(3)]
    return sic.Design(seqs)

def test_design_shape():
    d = build()
    assert len(d.signals) == 4 and len(d.architectures) == 3

def test_reward_risk_is_invariant():
    rep = sic.measure(build(), attackers=False)
    rr = next(r for r in rep.results if r.name == "reward_risk")
    assert rr.signal_spread < sic.SAFE_SPREAD, rr.signal_spread
    assert rr.architecture_spread > 0.1, rr.architecture_spread
    assert rr.verdict == "publishable"

def test_win_rate_leaks():
    rep = sic.measure(build(), attackers=False)
    w = next(r for r in rep.results if r.name == "win_rate")
    assert w.signal_spread > 0.01, w.signal_spread
    assert w.verdict == "leaks"

def test_partition_is_not_trivial():
    rep = sic.measure(build(), attackers=False)
    assert len(rep.publishable) >= 2, rep.publishable
    assert len(rep.leaking) >= 2, rep.leaking

def test_breakeven_detected_and_invariant():
    seqs = {}
    for i, w in enumerate((0.3, 0.4, 0.5)):
        for be in (False, True):
            seqs[(f"sig{i}", f"be{int(be)}")] = [
                synth(2.0, w, seed=7*i+k, breakeven=be) for k in range(3)]
    rep = sic.measure(sic.Design(seqs), attackers=False)
    z = next(r for r in rep.results if r.name == "atom_at_zero")
    assert z.signal_spread < sic.SAFE_SPREAD
    assert z.architecture_spread > 0.1

def test_capacity_bound_monotone():
    prev = -1
    for snr in (0, 0.1, 1, 4, 25):
        i = sic.capacity_bound(np.sqrt(snr), 1.0)
        assert i >= prev; prev = i
    assert sic.capacity_bound(0.0, 1.0) == 0.0
    assert sic.capacity_bound(0.0, 0.0) == 0.0

def test_fano_at_zero_information():
    a = sic.fano_accuracy(0.0, 10)
    assert a >= 0.10 and a < 0.40

def test_fano_monotone():
    prev = -1
    for i in (0.0, 0.2, 0.5, 1.0, 2.0):
        a = sic.fano_accuracy(i, 10)
        assert a >= prev; prev = a

def test_bound_dominates_attacker():
    rep = sic.measure(build())
    for r in rep.results:
        if r.attacker is not None and np.isfinite(r.bound):
            assert r.attacker <= r.bound + 0.02, (r.name, r.attacker, r.bound)

def test_invariant_statistic_defeats_attackers():
    rep = sic.measure(build())
    rr = next(r for r in rep.results if r.name == "reward_risk")
    if rr.attacker is not None:
        assert rr.attacker <= 1.0/rep.n_signals + 0.05, rr.attacker

def test_report_serialises():
    d = sic.measure(build(), attackers=False).to_dict()
    assert "publishable" in d and d["design"]["signals"] == 4

def test_rejects_short_sequences():
    try:
        sic.Design({("a", "b"): np.zeros(5)}); assert False
    except ValueError:
        pass

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for f in fns:
        try:
            f(); print(f"  PASS  {f.__name__}"); ok += 1
        except Exception as e:
            print(f"  FAIL  {f.__name__}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
