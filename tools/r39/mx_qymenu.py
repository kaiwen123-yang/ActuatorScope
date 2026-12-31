"""Lock five existing proposals and two NR rescalings under identical branch screens."""
import os,sys,numpy as np
from pathlib import Path
from mx_qxmenu import (history,menu,slopes,derivatives,worlds,policy_trace,scene,common,
    name,pack,save,load_control,weigh,sw_sample,plant,CINPUT)
from lh_space import extend,replay_horizon,qualifies
from mx_flow import Task,DIR,result
ROOTS=(4070051,4070052)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
SLOTS=("hold","nr","full","weak","wide","local","half","extra")
def screen(mv,b,pref):
    if abs(mv).max()<=1.e-10 or abs(mv).max()>.005:return np.zeros_like(mv),0.
    gain=np.inf
    for q in b:
        y=extend(replay_horizon(q["estimate"],mv)["y"],pref)
        z=extend(q["output"],pref)
        if not qualifies(y,z):return np.zeros_like(mv),0.
        gain=min(gain,z[1]-y[1])
    return mv,gain
def one(s,m,w,r,i,geo,qr):
    pkt,h0,h,obs,hid,cmd=history(s,m,w,r,i)
    b=slopes(derivatives(worlds(pkt,m)))
    mv,fb,g=menu(pkt,h,h0,b,geo,qr)
    for ix,alpha in ((6,.5),(7,1.5)):
        mv[ix],g[ix]=screen(mv[1]*alpha,common(b,h),pkt[1]);fb[ix]=0.
    stack=[]
    for j in range(3):
        W=b[3*j]["estimate"]
        stack.append(np.stack([policy_trace(W,z,f)[1]for z,f in zip(mv,fb)]))
    return dict(moves=mv,feedback=fb,gain=g,obs=obs,hidden=hid,cmd=cmd,
                hyp=h,early=h0,trace=np.stack(stack),prior=pkt[1][0],past=pkt[1][1])
def collect(r,i):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    geo,qr=scene(s,m,ws[0][0],r,i)
    try:return pack([one(s,m,w[0],r,i,geo,qr)for w in ws])
    finally:plant.robot.cache_clear()
def plan():
    return {name(r,i):Task("mx_qymenu.py",(r,i),files=CINPUT+("mx_qxmenu.py","kv_bank.py","mx_kvmatch.py"))for r,i in GRID}
if __name__=="__main__":
    r,i=map(int,sys.argv[1:]);d=collect(r,i)
    assert all(np.isfinite(z).all()for z in d.values())
    save(Path(os.environ["MX_OUT"])/"legal.npz",**d)
    result(dict(root=r,parent=i,active=(d["gain"]>0).sum(0).tolist()))
