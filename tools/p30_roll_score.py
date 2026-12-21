"""Public verification of the receding comparisons and trade-offs."""
import argparse
import numpy as np
from p30_score import checked,pair,RES,sha,put


def score(key,write=False):
    m,z=checked(key)
    which=key=="effort"
    assert m["seeds"]==[5101,5102,5103] and len(set(m["source"]))==8
    assert m["seed"]==(30122106 if which else 30122105)
    if which:assert m["plan"]==sha(RES.parent/"experiments/phase1/p30_effort_plan.md")
    arms=[k[0] for k in m["arms"]]
    assert arms==(["reference","once","fixed","iq2","cost2","iq8","cost20","sat10","sat40","both"] if which
       else ["reference","once","fixed","mean2","cost2","mean20","cost20","joint2","joint20"])
    fields=m["fields"]
    assert fields==["tracking_mrad","max_mrad","peak_iq_A","peak_shaft_Nm","saturation","nonzero","switches"]
    assert m["holds"]==([17] if which else [17,34])
    x=z["values"].astype(float);p=z["picks"]
    assert x.shape==(3,len(m["holds"]),len(arms),2048,7) and p.shape==(*x.shape[:-1],12)
    assert np.isfinite(x).all() and x.min()>=0 and x[...,4].max()<=1. and (x[...,0]<=x[...,1]+1.e-5).all()
    rows=[];pairs=[];seeds=[];trade=[]
    for i,h in enumerate(m["holds"]):
        n=(200+h-1)//h
        v=x[:,i].mean(0);pick=p[:,i,:,:,:n]
        assert pick.max()<7 and (p[:,i,:,:,n:]==255).all()
        assert (pick[:,0]==0).all() and (pick[:,1,:,1:]==0).all()
        for k in (2,4,6):np.testing.assert_array_equal(pick[:,k,:,0],pick[:,1,:,0])
        np.testing.assert_array_equal((pick!=0).sum(-1),x[:,i,:,:,-2])
        np.testing.assert_array_equal((pick[...,1:]!=pick[...,:-1]).sum(-1),x[:,i,:,:,-1])
        np.testing.assert_array_equal(x[0,i,0],x[1,i,0])
        np.testing.assert_array_equal(x[0,i,0],x[2,i,0])
        for j,name in enumerate(arms):
            parents=v[j].reshape(256,8,7).mean(1)
            rows.append(dict(hold_ms=h,mode=name,parents=256,slots=n,**dict(zip(fields,v[j].mean(0))),
                tracking_tail=np.sort(parents[:,0])[-13:].mean(),worst_parent=parents[:,0].max(),
                peak_iq95=np.quantile(v[j,:,2],.95),max_iq=x[:,i,j,:,2].max(),
                any_saturation=(x[:,i,j,:,4]>0).mean()))
            for l,s in enumerate(m["seeds"]):
                seeds.append(dict(hold_ms=h,mode=name,seed=s,**dict(zip(fields,x[l,i,j].mean(0)))))
        checks=[(4,0),(4,1),(4,2),(6,4)]
        checks+=([(j,4) for j in (3,5,7,8,9)]+[(9,1),(5,1)] if which else
                 [(4,3),(6,5),(7,4),(8,6),(2,1),(3,1),(8,7)])
        for j,k in checks:
            for col,field in enumerate(fields[:5]):
                s=pair(str(h),arms[j],arms[k],field,v[j,:,col],v[k,:,col])
                pairs.append(s)
            hgap=(v[j]-v[k]).reshape(256,8,7).mean(1)
            trade.append(dict(hold_ms=h,mode=arms[j],reference=arms[k],parents=256,
                  better_track=int((hgap[:,0]<0).sum()),lower_peak=int((hgap[:,2]<0).sum()),
                  better_both=int(((hgap[:,0]<0)&(hgap[:,2]<0)).sum()),
                  worse_both=int(((hgap[:,0]>0)&(hgap[:,2]>0)).sum()),
                  worst_track_increase=hgap[:,0].max(),worst_peak_increase=hgap[:,2].max(),
                  worst_saturation_increase=hgap[:,4].max()))
    if not which:
        for j in (0,1,2,4,6,7):
            for k in (0,2,3,4):
                pairs.append(pair("period",arms[j]+"_17",arms[j]+"_34",fields[k],
                        x[:,0,j,:,k].mean(0),x[:,1,j,:,k].mean(0)))
    for a,b in (("summary",rows),("pairs",pairs),("seeds",seeds),("trade",trade)):
        put(key+"_"+a,b,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    a=p.parse_args()
    for k in ("roll","effort"):score(k,a.write)
