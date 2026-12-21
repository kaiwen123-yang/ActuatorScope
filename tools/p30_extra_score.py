"""P30 supplementary comparisons, shared subjects but different experiments and estimands."""
import argparse
import numpy as np
from p30_score import checked,pair,put,RES,sha


def check_pair(write=False):
    m,z=checked("pair")
    assert m["protocol"]==sha(RES.parent/"experiments/phase1/p30_pair_plan.md")
    assert m["roots"]==dict(check1=30122107,check2=30122108) and m["seeds"]==[5101,5102,5103]
    assert m["train"]==["main_dense","fresh1_dense","fresh2_dense","fresh3_dense"] and m["cal"]==["rep_dense","fresh4_dense"]
    a=z["alpha"];s=z["sweep"];p=z["picks"];e=z["ensemble"];c=z["actual"]
    assert a.shape==(3,3) and s.shape==(3,3,2,6) and c.shape==(2,2048,7) and np.isfinite(c).all()
    assert p.shape==(2,3,7,2048) and e.shape==(2,2,2048) and p.max()<7 and e.max()<7
    valid=np.all(s<=0.,axis=2)
    np.testing.assert_array_equal(a,np.array(m["alpha"])[np.where(valid,s.mean(2),np.inf).argmin(2)])
    for j in range(3):
        if a[j,0]==0.:np.testing.assert_array_equal(p[:,j,1],p[:,j,0])
    rows=[];pairs=[]
    for i,panel in enumerate(m["roots"]):
        y=c[i]-c[i].min(1,keepdims=True)
        for names,plans in ((m["names"],p[i]),(["ensemble","ensemble_selected"],e[i:i+1])):
            cost=y[np.arange(2048),plans];means=cost.mean(0)
            for j,name in enumerate(names):
                diff=cost[:,j]-cost[:,0]
                v=means[j].reshape(256,8).mean(1)
                rows.append(dict(panel=panel,rule=name,parents=256,regret=v.mean(),delta=diff.mean(),
                     changed=int((plans[:,j]!=plans[:,0]).sum()),worse=int((diff>1.e-6).sum()),
                     better=int((diff< -1.e-6).sum()),tail13=np.sort(v)[-13:].mean(),worst=v.max()))
                if j:pairs.append(pair(panel,name,names[0],"regret",means[j],means[0]))
    put("pair_summary",rows,write);put("pair_pairs",pairs,write)


def repeat(write=False):
    m,z=checked("repeat")
    assert m["plan"]==sha(RES.parent/"experiments/phase1/p30_effort_repeat_plan.md")
    assert m["roots"]==dict(check1=30122107,check2=30122108) and m["seeds"]==[5101,5102,5103]
    assert m["arms"]==["track2","combo2","track20","combo20"]
    a=z["values"].astype(float);p=z["picks"]
    assert a.shape==(2,3,4,2048,7) and p.shape==(2,3,4,2048,12)
    assert np.isfinite(a).all() and a.min()>=0. and a[...,4].max()<=1. and p.max()<7
    np.testing.assert_array_equal(a[...,5],(p!=0).sum(-1))
    np.testing.assert_array_equal(a[...,6],(p[...,1:]!=p[...,:-1]).sum(-1))
    np.testing.assert_array_equal(p[:,:,0,:,0],p[:,:,2,:,0])
    np.testing.assert_array_equal(p[:,:,1,:,0],p[:,:,3,:,0])
    rows=[];pairs=[];trade=[]
    for i,panel in enumerate(m["roots"]):
        v=a[i].mean(0)
        for j,arm in enumerate(m["arms"]):
            rows.append(dict(panel=panel,rule=arm,parents=256,**dict(zip(m["fields"],v[j].mean(0))),
               track_tail13=np.sort(v[j,:,0].reshape(256,8).mean(1))[-13:].mean(),
               peak95=np.quantile(v[j,:,2],.95)))
        for j,k in ((1,0),(3,2),(3,1)):
            diff=(v[j]-v[k]).reshape(256,8,7).mean(1)
            for col,field in enumerate(m["fields"][:5]):
                pairs.append(pair(panel,m["arms"][j],m["arms"][k],field,v[j,:,col],v[k,:,col]))
            trade.append(dict(panel=panel,rule=m["arms"][j],reference=m["arms"][k],
               lower_iq=int((diff[:,2]<0.).sum()),lower_sat=int((diff[:,4]<0.).sum()),
               win_both=int(((diff[:,0]<0)&(diff[:,2]<0)).sum()),
               lose_both=int(((diff[:,0]>0)&(diff[:,2]>0)).sum()),
               worst_track=diff[:,0].max(),worst_peak=diff[:,2].max(),worst_sat=diff[:,4].max()))
    put("repeat_summary",rows,write);put("repeat_pairs",pairs,write);put("repeat_trade",trade,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true");p.add_argument("--pair-only",action="store_true")
    a=p.parse_args();check_pair(a.write)
    if not a.pair_only:repeat(a.write)
