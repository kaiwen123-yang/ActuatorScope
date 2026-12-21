"""Audit action flips and sensitivity to numerical indifference. All cost units are mrad."""
import json,argparse
import numpy as np
from p29_prices_score import receipt,RES,ROOT,put,sha,PANELS,summary,paired


def audit(write=False):
    artifacts=json.loads((RES/"p29_cases.json").read_text())
    assert artifacts["code"]==sha(ROOT/"tools/p29_predict.py") and not artifacts["hardware"]
    assert artifacts["source"]==sha(RES/"p29_recheck.npz")
    m,z=receipt("recheck")
    v=z["actual"];p=z["picks"]
    def val(plans):
        return v[np.arange(4)[:,None,None],np.arange(2048),plans]
    rows=[];cases=[]
    for name,new,base in (("P28_cost_vs_mean",p[:,:,1,1],p[:,:,1,0]),
                           ("vote_value_cost_vs_mean",p[:,:,2,1],p[:,:,2,0]),
                           ("control_cost_vs_mean",p[:,:,3,1],p[:,:,3,0]),
                           ("control_vs_vote_value",p[:,:,3,1],p[:,:,2,1])):
        d=val(new)-val(base)
        assert np.all(d[new==base]==0)
        change=int((new!=base).sum());harm=int((d>1.e-6).sum());helped=int((d< -1.e-6).sum())
        rows.append(dict(comparison=name,parents=1024,decisions=d.size,changed=change,worse=harm,
             better=helped,ties=change-harm-helped,harm1=int((d>1.).sum()),help1=int((d< -1.).sum()),
             worst=d.max(),best=d.min(),mean_changed=d[new!=base].mean(),mean_all=d.mean()))
    for r in artifacts["examples"]:
        ix=(r["root"]-29122105,m["seeds"].index(r["seed"]),r["history"])
        a,b=r["vote_value"],r["control"]
        k,l=a["choice"],b["choice"]
        assert k==int(base[ix]) and l==int(new[ix])
        assert k==np.argmin(a["expected"]) and l==np.argmin(b["expected"])
        np.testing.assert_array_equal(r["actual_mrad"],v[ix[0],ix[2]])
        assert r["gap"]==float(d[ix])==float(d.max() if r["kind"]=="worst" else d.min())
        cases.append(dict(kind=r["kind"],root=r["root"],seed=r["seed"],history=r["history"],parent=r["parent"],
               vote=k,control=l,vote_gap=a["expected"][l]-a["expected"][k],
               control_gap=b["expected"][l]-b["expected"][k],actual_gap=r["gap"],best=int(np.argmin(r["actual_mrad"]))))
    put("switches",rows,write);put("extremes",cases,write)
    m,z=receipt("prices")
    prices=z["actual"];p=z["choices"];benefit=z["audit"][...,0]
    test=[]
    for i,k in enumerate(PANELS):
        cost=prices[i//2]-prices[i//2].min(1,keepdims=True)
        old=p[i,:,2,0];new=p[i,:,2,1]
        for cutoff in (0.,1.e-6,.05,.5):
            switch=new if cutoff==0. else np.where(benefit[i,:,2]>cutoff,new,old)
            base=cost[np.arange(2048),old].mean(0)
            r=cost[np.arange(2048),switch].mean(0)
            ci=paired(k,"switch","original","regret",r,base)
            test.append(dict(panel=k,cutoff=cutoff,**{key:ci[key] for key in ("difference","lo","hi","improvement_pct")},
                       changed=int((old!=switch).sum()),regret=r.mean(),tail13=np.sort(r.reshape(256,8).mean(1))[-13:].mean()))
    put("ties",test,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--write",action="store_true")
    audit(cli.parse_args().write)
