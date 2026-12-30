"""Closed-loop environment boundary and exact paired decompositions.
Only the scoring and training side can see the returned simulated millisecond samples.
"""
from mx_lhconfirm import (SIGNATURE,origin,sufficient,solve_grid,evaluate_ray,controller,init_world,
        apply_now,evaluate_contact,sw_sample,load_control,weigh,plant,pack,save,DIR,verify,
        Task,dep,result,verify_graph,joint_contact,DRY,export,Path,np,rms)
from mx_lhstress import source
from mx_lhgrid import GRID_NAMES
from kv_bank import bundles
import os,sys,json

SRC_NR=SIGNATURE+("mx_lhconfirm.py","mx_lhstress.py","nr_energy.py",DIR/"lhstress/summary/done.json",
                  DIR/"lhconfirm/summary/done.json",DIR/"lhgrid/summary/done.json")
AXES=("J1","J2","J3","J4","J5","J6")
QTY=("current","shaft")
CASES=((4040031,27),(4040052,0))
def capture(s,m,w,seed,i,move,repeat=0,sub=2):
    agent=controller(s,m,w,geometry=False);env=init_world(s,seed,i,sub,repeat)
    flags=[];sig=[];cmd=[];v=[];est=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:agent.start_step(y,s[0]["d"]["m0"],s[3])
            u,f,reported,flag=agent.step(k,y)
            if k==24 and abs(move).max()>1.e-10:flag=apply_now(agent,u,move,y)
            flags.append(flag);cmd.append(u);sig.append(reported);est.append(f)
            v.append(env.advance(k,u))
    finally:env.reset_parameters()
    v=np.vstack(v);cmd=np.stack(cmd)
    assert abs(np.diff(cmd,axis=0)).max()<.02500001 and abs(cmd-agent.ref["q"]).max()<.12000001
    out=evaluate_contact(agent.ref,(v,np.array(sig),np.r_[False,flags[:-1]],np.zeros(64),cmd))
    return dict(wave=v[:,np.r_[24:30,32:38]],peak=v[:,59:71],cmd=cmd,
            proof=agent.evidence(),scores=np.r_[out,rms(np.array(est)-v[::50,50])])

def decompose(x0,x,p0,p,n=3200):
    # Shapes are (..., samples, 12). p carries substep peaks; x is the protocol's 1 ms signal.
    dx=x-x0;axis=-2
    cross=2.*(x0*dx).sum(axis)/n
    energy=(dx*dx).sum(axis)/n
    def pool(a):return a.reshape(*a.shape[:-2],-1,50,12).mean(-2)
    coarse=2.*(pool(x0)*pool(dx)).sum(axis)*50/n
    pooled=(pool(dx)**2).sum(axis)*50/n
    old=p0.max(axis);new=p.max(axis)
    time0=p0.argmax(axis);time1=p.argmax(axis)
    at=np.take_along_axis(p,time0[...,None,:],axis=axis)[...,0,:]
    incumbent=at-old;switch=new-at
    return np.stack((cross,energy,incumbent,switch,coarse,pooled,old,new,time0,time1),-1)
def paired(base,alt):
    for q in ("proof",):np.testing.assert_array_equal(base[q],alt[q])
    np.testing.assert_array_equal(base["cmd"][:25],alt["cmd"][:25])
    for q in ("wave","peak"):np.testing.assert_array_equal(base[q][:1250],alt[q][:1250])
    detail=decompose(base["wave"],alt["wave"],base["peak"],alt["peak"])
    a,b=base["scores"],alt["scores"]
    gap1=abs(detail[:,0]+detail[:,1]-(b[16:28]**2-a[16:28]**2)).max()
    gap2=abs(detail[:,2]+detail[:,3]-(b[28:40]-a[28:40])).max()
    assert gap1<1.e-10 and gap2<1.e-10 and (detail[:,[1,3]]>=-1.e-12).all()
    return detail,np.array([gap1,gap2])

def diagnostic(d,y0,y):
    # Equivalent RMS sign threshold without division close to zero.
    t=y[...,16:28]+y0[...,16:28]
    ref=y[...,16:28]-y0[...,16:28]
    peak=y[...,28:40]-y0[...,28:40]
    return dict(rms_up=ref>DRY,peak_up=peak>DRY,only_cross=d[...,0]>DRY*t,
         pooled=d[...,4]+d[...,5]>DRY*t,miss_energy=(ref>DRY)&(d[...,0]<=DRY*t),
         switch_miss=(peak>DRY)&(d[...,2]<=DRY),relocate=abs(d[...,9]-d[...,8])>=50,
         sub_switch=d[...,3]>DRY)
def case_menu(root,i):
    p=verify(source(root,i))
    x=dict(np.load(p/("legal.npz"if root==4040031 else"plans.npz")))
    names=("stay","smooth","smooth7","margin","free")if root==4040031 else("stay","free","margin","smooth","wide")
    labels=GRID_NAMES if root==4040031 else ("stay","margin","wide","free","smooth")
    idx=[labels.index(k)for k in names]
    return names,x["moves"][:,idx],x["cmd"],x["picks"]
