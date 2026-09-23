import importlib.util
import math
import unittest
from pathlib import Path
import numpy as np
from sic import fano_accuracy, randomized_response_channel, posterior_accuracy_bound

spec=importlib.util.spec_from_file_location('experiments',Path(__file__).resolve().parents[1]/'experiments/run_all.py')
exp=importlib.util.module_from_spec(spec);spec.loader.exec_module(exp)


class ExperimentTests(unittest.TestCase):
    def test_binomial_known_probabilities(self):
        np.testing.assert_allclose(exp.binomial(2,.5),[.25,.5,.25])
        self.assertAlmostEqual(exp.binomial(200,.02)[0],.98**200)

    def test_information_independent_and_disjoint(self):
        self.assertAlmostEqual(exp.information(np.full((4,2),.5)),0.)
        self.assertAlmostEqual(exp.information(np.eye(4)),math.log(4))
        self.assertAlmostEqual(exp.accuracy(np.eye(4)),1.)

    def test_exact_channel_fano_bounds(self):
        for n in (50,200):
            c=np.array([exp.binomial(n,p) for p in (.2,.35,.5,.65)])
            self.assertLessEqual(exp.accuracy(c),fano_accuracy(exp.information(c),4)+1e-12)

    def test_randomized_bound_for_arbitrary_category_mixtures(self):
        rng=np.random.default_rng(42)
        for k in (2,4,10):
            for m in (2,3,5):
                p=rng.dirichlet(np.ones(m),size=k)
                for eps in (0.,.5,1.,2.):
                    channel=p@randomized_response_channel(eps,m)
                    self.assertLessEqual(exp.accuracy(channel),posterior_accuracy_bound(eps,1/k)+1e-12)

    def test_coarsening_cannot_increase_information(self):
        c=np.array([exp.binomial(50,p) for p in (.2,.35,.5,.65)])
        bit=np.c_[c[:,:20].sum(axis=1),c[:,20:].sum(axis=1)]
        self.assertLessEqual(exp.information(bit),exp.information(c))

    def test_rare_level_threshold_can_worsen(self):
        p50=exp.binomial(50,.02)[2:].sum()
        p1000=exp.binomial(1000,.02)[30:].sum()
        self.assertLess(p1000,p50)


if __name__=='__main__':unittest.main(verbosity=2)
