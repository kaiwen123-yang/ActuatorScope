"""Finite family conditional event-rate and activation tests on independent parents."""
import itertools
import numpy as np
from scipy.special import logsumexp
from core38 import write
from latent_data38 import N

RISK=.20
COVER=.10
ALTERNATIVES=np.array([.01,.04,.08,.12,.16])
LEVELS=(.03,.08,.15,.25)
LEARNERS=("mean_features","ordinary","both","reconsider")
OPTIONS=("mean","reserve","strict",*(f"{m}_{int(a*100):02d}" for m in LEARNERS for a in LEVELS))
assert len(OPTIONS)==19 and len(set(OPTIONS))==19
CAL=.05/(2*len(OPTIONS)*2*2)
CHECK=.05/(2*2*2)


def certificate(n,count,bad,level):
    assert 0<=bad<=count<=n and n>0 and 0<level<1
    beta=ALTERNATIVES
    ll=bad*np.log(beta/RISK)+(count-bad)*np.log((1-beta)/(1-RISK))
    loge=float(logsumexp(ll)-np.log(len(beta)))
    lower=max(0.,count/n-np.sqrt(np.log(1./level)/(2*n)))
    return dict(parents=n,triggers=int(count),failures=int(bad),risk=bad/count if count else "",
            coverage=count/n,lower=lower,log_e=loge,level=level,required=np.log(1./level),
            accepted=int(loge>=np.log(1./level) and lower>COVER))


def test():
    cases=0
    # Explicitly enumerate unequal independent parents; sum E is one exactly at equal boundary means.
    menus=([(.1,.2),(.4,.2),(.8,.2)],[(.65,.4),(.1,.02),(.3,.18)],[(.4,.03),(.4,.37)])
    for menu in menus:
        assert sum(p*(b-RISK)for p,b in menu)>=-1.e-12
        mean=0.
        for path in itertools.product(range(3),repeat=len(menu)):
            prob=np.prod([[1-p,p*(1-b),p*b][j]for j,(p,b) in zip(path,menu)])
            cert=certificate(len(menu),len(path)-path.count(0),path.count(2),CAL)
            factors=[]
            for alt in ALTERNATIVES:
                lam=(RISK-alt)/(RISK*(1-RISK))
                factors.append(np.prod([1.-lam*((j==2)-RISK*(j!=0))for j in path]))
            np.testing.assert_allclose(np.log(np.mean(factors)),cert["log_e"],atol=1.e-13,rtol=0.)
            mean+=prob*np.mean(factors)
            cases+=1
        assert mean<=1.+1.e-12
    thresholds={}
    for k in (0,100,200,400,600,800,1024):
        vals=[certificate(1024,k,j,CAL)for j in range(k+1)]
        assert np.all(np.diff([v["log_e"]for v in vals])<0.)
        thresholds[k]=max([v["failures"]for v in vals if v["accepted"]],default=None)
    assert certificate(1024,0,0,CAL)["accepted"]==0
    assert certificate(1024,1024,0,CAL)["accepted"]==1
    assert certificate(1024,1024,205,CAL)["accepted"]==0
    result=dict(paths=cases,cal_level=CAL,check_level=CHECK,n=1024,maximum_bad=thresholds)
    write(N/"results/risk_formula.json",result)
    print(result)


if __name__=="__main__":
    test()
