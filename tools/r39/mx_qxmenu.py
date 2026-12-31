"""QX: reserve only target rows. No scorer or hidden signs passed to the policy."""
from of_menu import (all_steps,UNIT,DRY,PEAK,shape_matrix,search,common,origin,basis,
    evaluate_ray,solve_grid,scene,slopes,derivatives,worlds,loop,motion_scales,
    direction,policy_trace,HYPOTHESES,sw_sample,load_control,weigh,plant,CINPUT)
from kv_bank import seal,controller
from jx_episode import init_world
from mx_flow import Task,dep,DIR,result
from dx_duet import pack,save
from pathlib import Path
import os,sys,time,json,numpy as np
ROOTS=(4070031,4070032)
SLOTS=("hold","nr","full","weak","wide","local","blind","pre")
ACTIVE=(1,2,3,4,5)
SEEDS=(43201,43202,43203)
def name(r,i):return f"p{r}_{i}"
def ids():return [(r,i) for i in range(72) for r in ROOTS]
def relaxed(info,pref,proj,scale,width=3.,bal=1.65):
    N,T,_=proj
    M=shape_matrix(width)
    P=scale[:,None]*(bal*N+T)
    rows=[];goals=[];floor=[]
    for w in info:
        g=w["G"][:,6:].reshape(30,39,6)
        j=np.einsum("ntj,tjk->ntk",g,P)
        A=np.zeros((30,240));A[:,:234]=np.einsum("ntj,tk->nkj",j,M).reshape(30,-1)
        A[:,234:236]=w["feedback"]*UNIT
        lengths=np.linalg.norm(A,axis=1)
        use=lengths>1.e-10;use[PEAK[w["output"][PEAK]+DRY<pref[1]]]=False
        assert use[:4].all()
        W=A[use]/lengths[use,None]
        rows.append(W);goals.append(.1*W[0]+.9*W[1])
        # Kernel solves A x <= rhs - .16. Preserve target margin, zero for constraints.
        floor.append(np.r_[0.,0.,np.full(len(W)-2,.16)])
    A=np.ascontiguousarray(np.vstack(rows));b=np.concatenate(floor)
    x=np.zeros(240);meta=np.zeros(4);d=np.mean(goals,0)
    rc=all_steps()(len(A),A.ctypes.data,b.ctypes.data,d.ctypes.data,.16,1.,384,x.ctypes.data,meta.ctypes.data)
    if rc or np.max(A@x+.16-b)>1.e-6:x.fill(0.)
    path=M@x[:234].reshape(39,6)
    p=bal*scale*np.einsum("tjk,tk->tj",N,path)
    t=scale*np.einsum("tjk,tk->tj",T,path)
    f=UNIT*x[234:236]
    amp=max(1.,abs(p+t).max()/.00125,abs(f/UNIT).max())
    return p/amp,t/amp,f/amp
def history(s,m,w,r,i,pulse=False):
    a=controller(s,m,w,pulse=pulse)
    env=init_world(s,r,i,2)
    cmd=[]
    try:
        for k in range(25):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k<20:a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            u=a.step(k,y)[0];cmd.append(u)
            if k==19:pkt=seal(a)
            if k==23:
                from dx_switch import select_shift
                h0=int(select_shift(np.vstack([*a.signals,a.signals[-1]])[...,:52],m[2]))
            if k<24:env.advance(k,u)
        return pkt,h0,a.infer(m[2]),np.stack(a.sensor.raw),np.stack(a.sensor.memory),np.stack(cmd)
    finally:env.reset_parameters()
def menu(pkt,h,h0,b,geo,qr):
    pref=pkt[1];scale=motion_scales(dict(y=b[0]["output"]))[:6]
    proj=basis(geo,qr,scale);five=common(b,h)
    old,g=evaluate_ray(five,pref,solve_grid(five,pref,"smooth"))
    mv=[np.zeros_like(old),old];fb=[np.zeros(2),np.zeros(2)];gain=[0.,g]
    for tag in SLOTS[2:]:
        ctx=five
        if tag=="local":ctx=b[3*h:3*h+3]
        if tag=="blind":ctx=common(b,h0)
        if tag=="pre":ctx=[b[t]for t in (0,3,6,1,2)]
        if tag in ("full","local","blind"):
            ray=direction(ctx,pref,proj,scale,"full",3.,1.,1.65)
        else:ray=relaxed(ctx,pref,proj,scale,1. if tag=="wide" else 3.)
        z,f,g,_=search(ctx,pref,ray)
        mv.append(z);fb.append(f);gain.append(g)
    assert not np.stack(mv)[:,:5].any()
    return np.stack(mv),np.stack(fb),np.array(gain)
def one(s,m,w,r,i,geo,qr):
    pkt,h0,h,obs,hid,cmd=history(s,m,w,r,i)
    b=slopes(derivatives(worlds(pkt,m)))
    mv,fb,g=menu(pkt,h,h0,b,geo,qr)
    stack=[]
    for j in range(3):
        W=b[3*j]["estimate"]
        stack.append(np.stack([policy_trace(W,z,f)[1]for z,f in zip(mv,fb)]))
    return dict(moves=mv,feedback=fb,gain=g,obs=obs,hidden=hid,cmd=cmd,
                hyp=h,early=h0,trace=np.stack(stack),prior=pkt[1][0],past=pkt[1][1])
def build(r,i,m,w):
    s=sw_sample(r,i);geo,qr=scene(s,m,w[0][0],r,i)
    try:return pack([one(s,m,v[0],r,i,geo,qr)for v in w])
    finally:plant.robot.cache_clear()
def plan():
    return {name(r,i):Task("mx_qxmenu.py",(r,i),files=CINPUT+("kv_bank.py","mx_kvmatch.py",
            DIR/"ofmenu/summary/done.json"))for r,i in ids()}
if __name__=="__main__":
    r,i=map(int,sys.argv[1:]);t=time.time();m=load_control(["fuse"]);w=weigh()
    x=build(r,i,m,w);assert all(np.isfinite(z).all()for z in x.values())
    save(Path(os.environ["MX_OUT"])/"legal.npz",**x)
    result(dict(root=r,parent=i,active=(x["gain"]>0).sum(0).tolist(),seconds=time.time()-t))
