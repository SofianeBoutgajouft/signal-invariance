import unittest
import numpy as np
from sic import Design, evaluate_history, measure_spreads, ORIGINAL_STATISTICS

class OriginalMetricsTests(unittest.TestCase):
    def test_original_dimensions_match_reference(self):
        from sic.original_metrics import _old
        cells={(s,a):[np.array([float(i+j),float(i+j+1)]) for _ in range(3)]
               for i,s in enumerate(['s0','s1']) for j,a in enumerate(['a0','a1'])}
        old=_old.measure(_old.Design(cells,min_trades=2),{'mean':np.mean},attackers=False).results[0]
        new=measure_spreads(Design(cells),{'mean':np.mean})['statistics'][0]
        self.assertAlmostEqual(old.signal_spread,new['signal_spread'])
        self.assertAlmostEqual(old.architecture_spread,new['architecture_spread'])
        self.assertNotIn('publishable',new)

    def test_single_history_allowed_without_invariance_claim(self):
        r=evaluate_history([-1,2,-1,2],unit='initial-risk R-multiple')
        self.assertEqual(r['statistics']['reward_risk'],2)
        self.assertEqual(len(r['statistics']),12)

    def test_money_cannot_be_silently_used_as_r(self):
        with self.assertRaises(ValueError):evaluate_history([-100,200],unit='USD')

    def test_missing_target_not_removed_from_comparison(self):
        cells={('s0','a'):[np.full(100,-1.)],('s1','a'):[np.r_[np.full(80,-1.),np.full(20,2.)]]}
        r=measure_spreads(Design(cells),{'target':ORIGINAL_STATISTICS['target']},attackers=True)['statistics'][0]
        self.assertIsNone(r['signal_spread']);self.assertEqual(r['missing_histories'],1)
        self.assertIsNone(r['attacker_accuracy'])

    def test_attack_not_reported_with_only_one_architecture(self):
        cells={(s,'a'):[np.full(5,i) for _ in range(40)] for i,s in enumerate(['s0','s1'])}
        r=measure_spreads(Design(cells),{'mean':np.mean},attackers=True)['statistics'][0]
        self.assertIsNone(r['architecture_spread']);self.assertIsNone(r['attacker_accuracy'])

    def test_clear_signal_attack_and_architecture_utility(self):
        cells={(str(s),str(a)):[np.full(5,10*s+.01*a) for _ in range(12)] for s in (0,1) for a in (0,1)}
        r=measure_spreads(Design(cells),{'mean':np.mean},attackers=True)['statistics'][0]
        self.assertEqual(r['attacker_accuracy'],1.)
        self.assertGreater(r['architecture_spread'],0)

if __name__=='__main__':unittest.main()
