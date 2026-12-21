"""Split waiting, scheduled response and catch-up costs, in milliseconds."""
import argparse
import numpy as np
from p32_tables import receipt,put,RES,ROOT,sha


def summary(phase,h,key,values):
    x=values.reshape(-1)
    assert len(x)>0 and np.isfinite(x).all() and x.min()>=0
    return dict(phase=phase,period=h,test=key,n=len(x),median=np.median(x),p95=np.quantile(x,.95),
                p99=np.quantile(x,.99),maximum=x.max(),over_period=int((x>h).sum()))


def score(write=False):
    m,f=receipt("timing");r,g=receipt("handoff")
    assert r["plan"]==sha(ROOT/"experiments/phase1/p32_extra_plan.md")
    assert r["timing"]==sha(RES/"p32_timing.json")
    assert m["seed"]==r["seed"]==5101 and m["rule"]=="joint_whole"
    assert m["inputs"]=={k:sha(RES/f"p32_{k}.json") for k in ("world","fork")}
    assert f["serial"].shape==(16,3)
    rows=[summary("primary",17,"serial",f["serial"][:,2])];clocks=[];catch=[]
    for h in (17,20):
        n=199//h+1
        _,ref=receipt("due"+str(h))
        for phase,rec,data in (("primary",m,f),("repeat",r,g)):
            src=data[f"src{h}"]
            np.testing.assert_array_equal(src,ref["source"])
            np.testing.assert_array_equal(data[f"ids{h}"],ref["choices"][0,0,9,:72])
            fresh=np.diff(src,axis=1,prepend=-1)>0
            assert src.shape==(72,n) and not fresh[:,0].any()
            hot=data[f"paced{h}"]
            slow=data[f"slow{h}"]
            assert hot.shape==(2,72,n,4) and slow.shape==(72,5)
            assert (np.isin(slow[:,2],[0.,1.])).all()
            np.testing.assert_allclose(hot[...,0]+hot[...,1],hot[...,2],atol=1.e-8)
            for i,name in enumerate(("alone","overlap")):
                for k,label in enumerate(("lag","execution","response","open")):
                    x=hot[i,:,:,k] if k<3 else hot[i,:,0,k]
                    rows.append(summary(phase,h,name+"_"+label,x))
            for i,name in ((0,"slow_compute"),(1,"slow_to_finish"),(4,"poll_and_check")):
                rows.append(summary(phase,h,name,slow[:,i]))
            t=rec["before_after"]
            clocks.append(dict(phase=phase,period=h,epochs=72,ready=int(slow[:,2].sum()),
                 finished_over_200=int((slow[:,1]>200.).sum()),late_poll_max=slow[:,3].max()-200.,
                 after_first=72*(n-1),no_update=int((~fresh[:,1:]).sum()),quota_periods=t["nr_periods"],
                 throttled=t["nr_throttled"]))
        q=g[f"catch{h}"]
        assert q.shape==(72,8) and np.isfinite(q).all()
        keep=q[:,0]>0;u=q[keep]
        assert (u[:,0]<n).all() and (u[:,3:6]>=0).all() and (u[:,6:]>=0).all() and (u[:,6:]<7).all()
        np.testing.assert_array_equal(u[:,7],ref["choices"][0,0,3,np.flatnonzero(keep),u[:,0].astype(int)])
        assert (q[~keep,0]==-1).all() and (q[~keep,3:]==-1.).all()
        if len(u):
            for i,label in ((3,"prefix"),(4,"take_and_choose"),(5,"release_to_switch")):
                rows.append(summary("same_history",h,label,u[:,i]))
        catch.append(dict(period=h,total=72,admitted=int(keep.sum()),no_result=int((~keep).sum()),
               median_tick=np.median(u[:,0]) if len(u) else "",changed=int((u[:,6]!=u[:,7]).sum()),
               overdue=int((u[:,5]>h).sum()),producer_over200=int((q[:,2]>200.).sum())))
    for k,v in (("latency",rows),("clock",clocks),("switch",catch)):put(k,v,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
