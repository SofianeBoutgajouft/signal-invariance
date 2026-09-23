"""Numerical stress checks of conditional claims; not a proof or peer review."""
import itertools
import math
import unittest
import numpy as np
from sic import fano_accuracy, randomized_response_channel, posterior_accuracy_bound, capacity_bound


class FormalChecks(unittest.TestCase):
    def test_fano_dominates_exact_bayes_on_200_random_channels(self):
        rng = np.random.default_rng(20260922)
        for k in (2,3,4,10):
            for m in (2,3,5,9,15):
                for _ in range(10):
                    channel = rng.dirichlet(np.full(m,.3), size=k)
                    marginal = channel.mean(axis=0)
                    info = np.sum(channel*np.log(channel/marginal))/k
                    bayes = channel.max(axis=0).sum()/k
                    self.assertLessEqual(bayes, fano_accuracy(float(info),k)+1e-12)

    def test_nonuniform_posterior_and_composed_response(self):
        rng = np.random.default_rng(23092026)
        for k in (2,4,10):
            for m in (2,3,5):
                for eps in (0.,.1,1.,5.):
                    prior = rng.dirichlet(np.full(k,.5))
                    distributions = rng.dirichlet(np.full(m,.5),size=k)
                    channel = distributions @ randomized_response_channel(eps,m)
                    joint = prior[:,None]*channel
                    posterior = joint/joint.sum(axis=0)
                    bound = posterior_accuracy_bound(eps,float(prior.max()))
                    self.assertLessEqual(float(posterior.max()),bound+1e-12)
                    # Two conditionally independent releases, total budget 2 eps.
                    pair = (channel[:,:,None]*channel[:,None,:]).reshape(k,-1)
                    joint2 = prior[:,None]*pair
                    posterior2 = joint2/joint2.sum(axis=0)
                    self.assertLessEqual(float(posterior2.max()),posterior_accuracy_bound(2*eps,float(prior.max()))+1e-12)

    def test_markov_coverage_against_exhaustive_path_probabilities(self):
        n=6
        for p in (.02,.3,.8):
            for rho in (0.,.5,.9):
                total=hit=0.
                for path in itertools.product((0,1),repeat=n):
                    prob = p if path[0] else 1-p
                    for prev,current in zip(path,path[1:]):
                        activation=rho*prev+(1-rho)*p
                        prob*=activation if current else 1-activation
                    total+=prob
                    if any(path): hit+=prob
                self.assertAlmostEqual(total,1.,places=12)
                self.assertAlmostEqual(hit,1-(1-p)*(1-(1-rho)*p)**(n-1),places=12)

    def test_gaussian_mixture_information_by_quadrature(self):
        nodes,weights=np.polynomial.hermite.hermgauss(100)
        means=np.array([-1.,.2,2.])
        prior=np.array([.2,.5,.3])
        for sigma in (.5,1.,3.):
            info=0.
            for i,mu in enumerate(means):
                y=mu+math.sqrt(2)*sigma*nodes
                logs=-(y[:,None]-means[None,:])**2/(2*sigma*sigma)+np.log(prior)
                log_marginal=np.logaddexp.reduce(logs,axis=1)
                log_conditional=-(y-mu)**2/(2*sigma*sigma)
                info+=prior[i]*np.sum(weights*(log_conditional-log_marginal))/math.sqrt(math.pi)
            mean=np.dot(prior,means)
            delta=math.sqrt(float(np.dot(prior,(means-mean)**2)))
            bound=capacity_bound(delta,sigma,assume_gaussian_additive_independent=True)
            self.assertGreaterEqual(info,-1e-10)
            self.assertLessEqual(info,bound+1e-8)


if __name__=='__main__':
    unittest.main()
