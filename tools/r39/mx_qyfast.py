"""Parallel nonlinear step-size validation; identical QX proposals, horizon and late readout."""
import os,numpy as np,time
import mx_qxclock as c
from mx_qxclock import (worlds,linearise,slopes,common,Geometry,motion_scales,basis,direction,
    solve_grid,policy_trace,load_control,weigh,sw_sample,ThreadPoolExecutor,loop,all_steps)
from of_policy import FD_RATIOS,extend,qualifies,replay
from mx_qxmenu import history
from mx_flow import Task,result,DIR,verify
from pathlib import Path
def parallel(pkt,K,rate,q0,qr,extra,pool):
    start=time.perf_counter();pref=pkt[1]
    ws=worlds(pkt,(None,{"fuse":K},None,rate))
    eye=np.ascontiguousarray(np.eye(44)[:,4:])
    ids=(0,1,2,3,6)
    jobs={j:[pool.submit(linearise,dict(ws[j],basis=np.ascontiguousarray(eye[:,q:q+8])))
             for q in range(0,40,8)]for j in ids}
    ds={j:pool.submit(slopes,[dict(estimate=ws[j])])for j in ids}
    b=[None]*9
    for j in ids:
        z=[v.result()for v in jobs[j]]
        b[j]=dict(z[0],G=np.concatenate([v["G"]for v in z],-1),feedback=ds[j].result()[0]["feedback"])
    s=motion_scales(dict(y=b[0]["output"]))[:6];p=basis(Geometry(q0),qr,s)
    ctx=common(b,0);t1=time.perf_counter()
    rows=[("full",ctx),("local",b[:3])]
    if extra:rows.append(("nr",ctx))
    def ray(k,w):
        if k=="nr":return solve_grid(w,pref,"smooth"),np.zeros(2)
        v,t,f=direction(w,pref,p,s,k,3.,1.,1.65)
        z=np.zeros((44,6));z[5:]=v+t
        return z,f
    dirs=[pool.submit(ray,*row)for row in rows]
    def evaluate(q,z,f):
        y=extend(replay(q["estimate"],z,f)["y"],pref)
        ref=extend(q["output"],pref)
        return float(ref[1]-y[1])if qualifies(y,ref)else 0.
    work=[]
    for (_,w),job in zip(rows,dirs):
        z,f=job.result()
        tries=[]
        if max(abs(z).max(),abs(f).max())>1.e-10:
            for t in FD_RATIOS:
                u=z*t;v=f*t
                tries.append((u,v,[pool.submit(evaluate,q,u,v)for q in w]))
        work.append(tries)
    zero=(np.zeros((44,6)),np.zeros(2),0.)
    moves=[zero]
    for trials in work:
        best=zero
        for u,v,group in trials:
            g=min(t.result()for t in group)
            if g>best[2]:best=(u,v,g)
        moves.append(best)
    t2=time.perf_counter()
    qs=[pool.submit(policy_trace,ws[j],z,f)for j in (0,3,6)for z,f,g in moves]
    tr=np.stack([q.result()[1]for q in qs]).reshape(1,3,len(moves),44,49)
    data=dict(trace=tr,prior=pref[0][None],past=pref[1][None],gain=np.array([[v[2]for v in moves]]))
    end=time.perf_counter()
    return data,moves,np.diff([start,t1,t2,end])*1000,end
def check(n):
    loop();all_steps()
    from mx_qxmenu import scene
    m=load_control(["fuse"]);w=weigh()[0][0];gap=[]
    with ThreadPoolExecutor(12)as pool:
        for i in range(n):
            r=4060032;s=sw_sample(r,i);geo,qr=scene(s,m,w,r,i)
            pkt=history(s,m,w,r,i)[0]
            args=(pkt,m[1]["fuse"],m[3],geo.q0.copy(),qr,True,pool)
            old=c.first(*args);new=parallel(*args)
            for k in old[0]:gap.append(abs(old[0][k]-new[0][k]).max())
            for a,b in zip(old[1],new[1],strict=True):
                for x,y in zip(a,b,strict=True):gap.append(float(np.max(np.abs(x-y))))
            print(i,old[2],new[2],max(gap),flush=True)
    assert max(gap)<1.e-10
    return dict(parents=n,compared=len(gap),gap=float(max(gap)))
def plan():
    old=c.plan()["clock"]
    return {"clock":Task("mx_qyfast.py",files=old.files+("mx_qxclock.py",DIR/"qxclock/clock/done.json"))}
if __name__=="__main__":
    info=check(8)
    out=Path(os.environ["MX_OUT"])
    c.first=parallel
    c.bench(out)
    import json
    meta=json.loads((out/"result.json").read_text())
    result(dict(**meta,parity=info))
