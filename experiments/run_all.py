"""Reproduce the new manuscript experiments with Python + NumPy only.

Run from repository root: python experiments/run_all.py
Exact calculations use known synthetic probability laws, not estimated privacy
bounds. Monte Carlo histories are independent across replicates; trades in the
Markov sensitivity experiment are deliberately dependent within a history.
"""
import sys, json, math, csv, platform, hashlib, importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sic import *
from sic.core import stat_target
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SEED=20260921


def binomial(n,p):
    if p==0: return np.r_[1.,np.zeros(n)]
    if p==1: return np.r_[np.zeros(n),1.]
    logp=np.array([math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p) for k in range(n+1)])
    v=np.exp(logp-logp.max()); return v/v.sum()


def accuracy(channel):
    return float(np.max(channel,axis=0).sum()/len(channel))


def information(channel):
    channel=np.asarray(channel,float)
    channel=channel/channel.sum(axis=1,keepdims=True)
    marginal=channel.mean(axis=0)
    mask=channel>0
    ratio=np.divide(channel,marginal[None,:],out=np.ones_like(channel),where=marginal[None,:]>0)
    value=float(np.sum(np.where(mask,channel*np.log(ratio,where=mask,out=np.zeros_like(channel)),0))/len(channel))
    if value < -1e-12: raise ArithmeticError('negative mutual information')
    return max(0.,value)


def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run():
    rng=np.random.default_rng(SEED)
    detection=[]
    for n in (50,200,1000):
        for p in (0.,.005,.01,.02,.04,.15):
            law=binomial(n,p); cutoff=math.ceil(.03*n)
            counts=rng.binomial(n,p,size=10000)
            detection.append(dict(n=n,p=p,cutoff=cutoff,any_exact=float(1-law[0]),
                                  threshold_exact=float(law[cutoff:].sum()),
                                  any_mc=float(np.mean(counts>0)),threshold_mc=float(np.mean(counts>=cutoff)),replicates=10000))
    save('detection',detection)
    dependence=[]
    for rho in (0.,.5,.9):
        n=200; p=.02; b=10000
        state=rng.random(b)<p; count=state.astype(int)
        for _ in range(1,n):
            state=rng.random(b)<(rho*state+(1-rho)*p)
            count+=state
        # Exact no-hit probability for stationary two-state chain.
        exact_any=1-(1-p)*(1-(1-rho)*p)**(n-1)
        dependence.append(dict(rho=rho,n=n,p=p,replicates=b,any_exact=exact_any,any_mc=float(np.mean(count>0)),threshold_mc=float(np.mean(count>=math.ceil(.03*n)))))
    save('dependence',dependence)
    performance=[]
    for n in (50,200):
        probs=(.2,.35,.5,.65)
        channel=np.array([binomial(n,p) for p in probs])
        threshold=math.ceil(n*.4)
        bit=np.array([[v[:threshold].sum(),v[threshold:].sum()] for v in channel])
        for mechanism in ('exact_count','threshold','rr_0','rr_0.5','rr_1','rr_2'):
            if mechanism=='exact_count':
                ch=channel; fidelity=1.; bound=None; eps=None
            elif mechanism=='threshold':
                ch=bit; fidelity=1.; bound=None; eps=None
            else:
                eps=float(mechanism[3:]); rr=randomized_response_channel(eps)
                ch=bit@rr; fidelity=float(rr[0,0]); bound=posterior_accuracy_bound(eps,.25)
            info=information(ch)
            performance.append(dict(n=n,mechanism=mechanism,accuracy=accuracy(ch),mutual_information_nats=info,
                                    decision_fidelity=fidelity,epsilon=eps,proved_rr_bound=bound,fano_from_exact_information=fano_accuracy(info,4)))
    save('performance',performance)
    # Equal moments, disjoint supports. Empirical frequencies match a known law.
    supports=[[-1.,1.]*4,[-2.,2.,0.,0.,0.,0.,0.,0.],
              [-math.sqrt(.1),math.sqrt(.1),-math.sqrt(1.9),math.sqrt(1.9)]*2,
              [-math.sqrt(.2),math.sqrt(.2),-math.sqrt(1.8),math.sqrt(1.8)]*2]
    spec=importlib.util.spec_from_file_location('sic_legacy',ROOT/'legacy/core_v1.py')
    legacy=importlib.util.module_from_spec(spec);sys.modules['sic_legacy']=legacy;spec.loader.exec_module(legacy)
    seqs={(str(s),str(a)):[np.full(50,x+.01*a) for x in v] for s,v in enumerate(supports) for a in range(4)}
    # Freeze attack model to bundled v1 1-NN, even if sklearn is installed.
    prior_module=sys.modules.get('sklearn'); sys.modules['sklearn']=None
    try: old=legacy.measure(legacy.Design(seqs),{'example_stat':lambda r:r[0]})
    finally:
        if prior_module is None: del sys.modules['sklearn']
        else: sys.modules['sklearn']=prior_module
    counter=dict(known_optimal_accuracy=1.,known_information_nats=math.log(4),legacy=old.to_dict(),moments=[{'mean':float(np.mean(v)),'variance':float(np.var(v))} for v in supports])
    # Independent draws for diagnostic tests, unlike deterministic v1 reproducer.
    independent={(str(s),'a'):[np.full(50,rng.choice(v)) for _ in range(80)] for s,v in enumerate(supports)}
    equal_moments=measure(Design(independent),{'example_stat':lambda r:r[0]},independent_replicates=True,permutations=499,seed=SEED)
    missing={(str(s),str(a)):[np.r_[np.full(80,-1.),np.full(20,a+1.)] if s<2 else np.full(100,-1.) for _ in range(12)] for s in range(3) for a in range(2)}
    missing_report=measure(Design(missing),{'target':stat_target},independent_replicates=True,permutations=499,seed=SEED)
    # These degenerate, deterministic conditional laws are independent draws.
    same=measure(Design({(str(s),'a'):[np.full(50,2.) for _ in range(20)] for s in range(3)}),{'x':lambda r:r[0]},independent_replicates=True,permutations=499,seed=SEED)
    # Explicit non-identification example and real observed violation.
    concurrency=[audit_concurrency([0]*5,[1]*5,c) for c in (5,10,4)]
    result=dict(seed=SEED,detection=detection,dependence=dependence,performance=performance,
                counterexample=counter,equal_moments_diagnostic=equal_moments,missingness_diagnostic=missing_report,
                negative_control=same,concurrency=concurrency,
                environment={'python':platform.python_version(),'numpy':np.__version__, 'platform':platform.platform()})
    (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    checks={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.rglob('*.py'))}
    (OUT/'source_hashes.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps({'legacy':counter['legacy'],'diagnostics':[equal_moments,missing_report,same],'performance':performance,'dependence':dependence},indent=2))


if __name__=='__main__':run()
