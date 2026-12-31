"""QY controller-to-command diagnostics. Inputs and execution scores are in separate signed nodes."""
from mx_qymenu import GRID,SLOTS,name
from mx_qyfit import torch,tensors,load_qy,KINDS,INIT,encode,SOURCE,label
from mx_qxarena import (forecast,metrics,choose,ensemble,setup,execute_now,load_control,weigh,sw_sample,plant,FILES)
from mx_flow import DIR,verify,Task,dep,result,verify_graph
from dx_duet import pack,save
from pathlib import Path
import sys,os,json,numpy as np
FORE=("physical","coupled","gru",*KINDS)
POL=("gain5","gain7",*[k+str(n)for k in FORE for n in (5,7)],"robust","reject")
def key(r,i):return "pred"+name(r,6*(i//6))
def legal(r,i):
    with np.load(verify(DIR/"qymenu"/name(r,i))/"legal.npz")as a:return dict(a)
@torch.no_grad()
def predict(d,k,device):
    tr=d["trace"];n=len(tr)
    j=np.broadcast_to(np.arange(3),(n,3))
    p,h=(np.repeat(d[t][:,None],3,axis=1)for t in ("obs","hidden"))
    y=cmd=0.
    for v in INIT:
        net,s=load_qy(k,v)
        args=encode(p,h,j,tr[...,5:,:],s)
        z,st,u=net.to(device)(*tensors(args,device))
        y=y+z.cpu().numpy()/3.
        cmd=cmd+u.cpu().numpy()/3.
    return y,cmd
def seal(d,device="cuda"):
    h=d["hyp"];ix=np.arange(len(h));x=d["trace"][...,5:,:];g=d["gain"]
    wave=[];commands=[];pick=[]
    for n in (5,7):pick.append(g[:,:n+1].argmax(1))
    for k in FORE:
        if k=="physical":v=x[...,:43];u=0.
        elif k in ("coupled","gru"):v,_=forecast(d,ensemble(k),device);u=0.
        else:v,u=predict(d,k,device)
        q=metrics(d,v);wave.append(v[ix,h]);commands.append((x[...,43:49]+u)[ix,h])
        for n in (5,7):pick.append(choose(q,g,h,tuple(range(1,n+1))))
        if k=="returning":
            guarded=[choose(q,g,h,tuple(range(1,8)),True,b)for b in (False,True)]
    pick.extend(guarded)
    return dict(wave=np.stack(wave,1).astype("f"),command=np.stack(commands,1).astype("f"),pick=np.stack(pick,1))
def prep(r,i,out):
    setup(47143)
    a=[legal(r,v)for v in range(i,i+6)]
    x=seal({k:np.concatenate([z[k]for z in a])for k in a[0]})
    assert all(np.isfinite(v).all()for v in x.values())
    save(out/"sealed.npz",**{k:v.reshape(6,3,*v.shape[1:])for k,v in x.items()})
    result(dict(root=r,parent=i,fore=FORE,policies=POL))
def roll(r,i,out):
    with np.load(dep(key(r,i))/"sealed.npz")as a:pick=a["pick"][i%6]
    d=legal(r,i)
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i);a=[];calls=0
    for j,w in enumerate(ws):
        b=[]
        for rep in (0,1):
            for sub in (2,4):
                cache={};items=[]
                for mv,fb in zip(d["moves"][j],d["feedback"][j]):
                    token=mv.tobytes()+fb.tobytes()
                    if token not in cache:
                        v=execute_now(s,m,w[0],r,i,mv,fb,rep,sub);calls+=1
                        if sub==2:np.testing.assert_array_equal(v["cmd"][:25],d["cmd"][j])
                        if not cache:common=v["cmd"][:25]
                        else:np.testing.assert_array_equal(v["cmd"][:25],common)
                        cache[token]=dict(cmd=v["cmd"][25:],wave=v["wave"],y=v["y"])
                    items.append(cache[token])
                b.append(pack(items))
        a.append(pack(b))
    v=pack(a);assert all(np.isfinite(z).all()for z in v.values())
    save(out/"truth.npz",**v,pick=pick)
    result(dict(root=r,parent=i,calls=calls,logical=96))
def plan():
    for stage in ("qymenu","qyfit","qxfit"):verify_graph(stage,True)
    src=FILES+SOURCE+("mx_qymenu.py","mx_qyfit.py","mx_qxarena.py")
    src+=tuple(DIR/b/label(k,j)/"done.json"for b,items in (("qyfit",KINDS),("qxfit",("coupled","gru")))for k in items for j in INIT)
    jobs={key(r,i):Task("mx_qyarena.py",("pred",r,i),files=src+tuple(DIR/"qymenu"/name(r,a)/"done.json"for a in range(i,i+6)),gpu=4500)for r,i in GRID if i%6==0}
    for r,i in GRID:jobs[name(r,i)]=Task("mx_qyarena.py",("roll",r,i),(key(r,i),))
    return jobs
if __name__=="__main__":
    fn,r,i=sys.argv[1:]
    dict(pred=prep,roll=roll)[fn](int(r),int(i),Path(os.environ["MX_OUT"]))
