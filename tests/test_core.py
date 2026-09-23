import math
import unittest
import numpy as np
from sic import *
from sic.core import stat_target, stat_continuous_share


class RevisionTests(unittest.TestCase):
    def design(self, values=(0.,1.), reps=8):
        return Design({(str(s),'a'): [np.full(50,v) for _ in range(reps)] for s,v in enumerate(values)})

    def test_plain_lists_are_histories(self):
        d=Design({('s0','a'):[1.,2.,3.],('s1','a'):[2.,3.,4.]})
        self.assertEqual(len(d.cells[('s0','a')]),1)

    def test_incomplete_design_rejected(self):
        with self.assertRaises(ValueError):
            Design({('s0','a'):np.zeros(50),('s1','b'):np.zeros(50)})

    def test_raw_missing_rejected(self):
        with self.assertRaises(ValueError): self.design((np.nan,1.))

    def test_short_history_rejected(self):
        with self.assertRaises(ValueError): Design({('s0','a'):[1.],('s1','a'):[1.,2.]})

    def test_no_privacy_verdict(self):
        r=measure(self.design((1.,1.)),{'constant':lambda r:r[0]}, independent_replicates=True, permutations=39)
        self.assertEqual(r['statistics'][0]['status'],'no_difference_detected_not_a_guarantee')
        self.assertNotIn('publishable',r)

    def test_independence_not_assumed(self):
        r=measure(self.design(),{'x':lambda r:r[0]})
        self.assertIsNone(r['statistics'][0]['p_value'])
        self.assertEqual(r['statistics'][0]['status'],'not_tested')

    def test_missingness_detected(self):
        r=measure(self.design(), {'x':lambda r: np.nan if r[0]==0 else 2.}, independent_replicates=True, permutations=99)
        self.assertEqual(r['statistics'][0]['status'],'distribution_difference_detected')

    def test_exceptions_not_swallowed(self):
        def bad(r): raise RuntimeError('bug')
        with self.assertRaises(RuntimeError): measure(self.design(),{'bad':bad})

    def test_infinity_rejected(self):
        with self.assertRaises(ValueError): measure(self.design(),{'bad':lambda r:np.inf})

    def test_atom_frequency_threshold(self):
        low=np.r_[np.full(980,-1.),np.full(20,2.)]
        high=np.r_[np.full(960,-1.),np.full(40,2.)]
        self.assertTrue(np.isnan(stat_target(low)))
        self.assertEqual(stat_target(high),2.)

    def test_continuous_share_no_double_count(self):
        self.assertGreaterEqual(stat_continuous_share(np.r_[np.zeros(50),np.full(50,.01)]),0.)

    def test_gaussian_requires_assumption(self):
        with self.assertRaises(ValueError): capacity_bound(1.,1.)

    def test_gaussian_formula(self):
        self.assertAlmostEqual(gaussian_information_bound(1.,1.,assume_gaussian_additive_independent=True),.5*math.log(2))

    def test_invalid_bound_arguments(self):
        with self.assertRaises(ValueError): fano_accuracy(float('nan'),4)
        with self.assertRaises(ValueError): fano_accuracy(-1.,4)

    def test_fano_zero_and_binary(self):
        for k in (2,4,10): self.assertEqual(fano_accuracy(0.,k),1/k)
        self.assertTrue(.5<fano_accuracy(.1,2)<1)

    def test_fano_monotone(self):
        v=[fano_accuracy(i,4) for i in (0.,.01,.1,.5,1.,2.)]
        self.assertEqual(v,sorted(v))

    def test_fano_bounds_known_channels(self):
        for p in (.5,.6,.75,.9,1.):
            h=0 if p==1 else -p*math.log(p)-(1-p)*math.log(1-p)
            self.assertGreaterEqual(fano_accuracy(math.log(2)-h,2)+1e-12,p)

    def test_randomized_response_likelihood_ratio(self):
        for eps in (0.,.5,1.,2.):
            for m in (2,3,5):
                c=randomized_response_channel(eps,m)
                np.testing.assert_allclose(c.sum(axis=1),1.)
                self.assertLessEqual(float((c.max(axis=0)/c.min(axis=0)).max()),math.exp(eps)+1e-12)

    def test_posterior_bound(self):
        self.assertEqual(posterior_accuracy_bound(0.,.25),.25)
        self.assertAlmostEqual(posterior_accuracy_bound(math.log(3),.25),.5)
        self.assertGreater(posterior_accuracy_bound(1.,.8),.8)

    def test_randomized_response_rejects_underflow(self):
        with self.assertRaises(ValueError): randomized_response_channel(1000.)

    def test_concurrency_is_not_configuration(self):
        r=audit_concurrency([0,0,0,0,0],[1,1,1,1,1],10)
        self.assertEqual(r['observed_maximum'],5)
        self.assertFalse(r['configured_limit_identified'])

    def test_concurrency_detects_violation(self):
        self.assertEqual(audit_concurrency([0,0],[1,1],1)['status'],'contradicted_on_observed_history')

    def test_concurrency_exit_before_entry(self):
        self.assertEqual(audit_concurrency([0,1],[1,2],1)['observed_maximum'],1)

    def test_holding_clock_and_violation(self):
        r=audit_holding([2,8,11],8,unit='calendar days')
        self.assertEqual(r['breaches'],1)
        self.assertFalse(r['configured_limit_identified'])

    def test_joint_test_retains_dependence(self):
        rng=np.random.default_rng(73); seqs={}
        for s in (0,1):
            a=rng.choice([-1.,1.],size=40)
            seqs[(str(s),'a')]=[np.array([v,v if s==0 else -v]) for v in a]
        r=measure(Design(seqs),{'x':lambda r:r[0],'y':lambda r:r[1]}, independent_replicates=True,permutations=99)
        self.assertEqual(r['statistics'][-1]['status'],'distribution_difference_detected')


if __name__=='__main__': unittest.main(verbosity=2)
