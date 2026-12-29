"""PiPER-H development folds. Predict q from issued references, then recurse on own output.

Only the first command is known on line. Later commands are conditional
replay of a logged reference sequence, not a forecast of a different policy.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from arm_stopping39 import Kinematics, rig, sha, table

METHODS=("local","geometry","permuted","other_goals","nonlinear_features")
SEEDS=(39161,39162,39163)
D=26
H=4
PROBE=("short","velocity","local","play","spline")


def planned(g,kin):
    """Features of known reference only, including the new command. No measured future."""
    grav=np.empty_like(g)
    inert=np.empty_like(g)
    d=kin.d
    for i in range(len(g)):
        d.qpos[:]=g[i]
        d.qvel[:]=0.
        rig.mj.mj_forward(kin.model,d)
        grav[i]=d.qfrc_bias
        M=np.empty((6,6))
        rig.mj.mj_fullM(kin.model,M,d.qM)
        a=(g[i]-2*g[i-1]+g[i-2])/.05**2 if i>=2 else np.zeros(6)
        inert[i]=(M-np.diag(np.diag(M)))@a
    prev=np.vstack([grav[0],grav[:-1]])
    dgoal=np.diff(g,axis=0,prepend=g[:1])
    return np.stack((prev,grav-prev,inert,dgoal),axis=-1)


def read(data,kin):
    folder=data/"dev108"
    assert sha(folder/"SHA256SUMS")=="a470742b3e67e587d5ee6bbf9c51a4bc34c742e296ba96b84747a61ae49b5198"
    checks={s.split()[1]:s.split()[0] for s in (folder/"SHA256SUMS").read_text().splitlines()}
    with (data/"metrics.tsv").open()as f:
        labels={r["id"]:r["family"] for r in csv.DictReader(f,delimiter="\t")}
    buf=[]
    counts=[]
    for part,n in (("train",96),("validation",12)):
        paths=sorted((folder/part).glob("*/command.npz"))
        assert len(paths)==n
        for fn in paths:
            assert sha(fn)==checks[fn.relative_to(folder).as_posix()]
            with np.load(fn,allow_pickle=False) as d:
                g=d["goal_rad"]
                q=d["q_rad"]
                t=d["t_ns"];s=d["submitted_ns"]
                valid=d["valid"].astype(bool)
                segment=d["segment"]
                assert not d["force_valid"].any()
                i=np.flatnonzero(np.linalg.norm(np.diff(g,axis=0),axis=1)>1e-6)+1
                proposed=len(i)
                i=i[(i>=4)&(i+H<=len(t))]
                idx=i[:,None]+np.arange(-4,H)
                gaps=np.diff(t[idx],axis=1)
                ok=valid[idx].all(1)&(segment[idx[:,0]]==segment[idx[:,-1]])
                ok&=(gaps>0).all(1)&(gaps<=75_000_000).all(1)
                ok&=(t[i-1]<=s[i])&(s[i]<t[i])
                idx=idx[ok]; i=i[ok]
                assert np.all(d["source_ns"][i-1]<=s[i,None])
                name=fn.parent.name
                family=labels[name]
                counts.append(dict(part=part,record=name,family=family,proposed=proposed,
                                   windows=len(i)))
                if not len(i):
                    continue
                z=planned(g,kin)
                buf.append(dict(part=np.repeat(part,len(i)),label=np.repeat(name,len(i)),
                                family=np.repeat(family,len(i)),old=q[idx[:,:4]],
                                goal=g[idx],features=z[idx[:,4:]],truth=q[idx[:,4:]],
                                dt=(t[idx[:,4:]]-s[i,None])*1e-6))
    return {k:np.concatenate([b[k]for b in buf]) for k in buf[0]},counts


def inputs(q,plan,geom):
    # Shapes [window,4,6], [window,5,6], [window,6,4].
    x=np.zeros((len(METHODS),len(q),6,D),dtype=np.float32)
    dq=np.diff(q,axis=1)
    du=np.diff(plan,axis=1)
    a=np.concatenate((q-plan[:,:4],dq,du,q[:,-1:],
                      plan[:,4:5]-q[:,-1:],np.sign(du[:,-1:])),axis=1)
    assert a.shape[1]==14
    x[:,:,:,:14]=a.transpose(0,2,1)[None]
    x[1,:,:,14:17]=geom[:,:,:3]
    x[2,:,:,14:17]=np.roll(geom[:,:,:3],1,axis=1)
    x[3,:,:,14:20]=du[:,-1,None,:]
    x[3,:,:,20:]=du[:,-2,None,:]
    extra=np.concatenate((abs(du[:,-2:]),abs(dq[:,-2:]),abs(q[:,-2:]-plan[:,2:4]),
                          np.sign(dq[:,-2:]),np.sign(q[:,-2:]-plan[:,2:4]),
                          du[:,-1:]**2,dq[:,-1:]**2),1)
    x[4,:,:,14:]=extra.transpose(0,2,1)
    if METHODS==PROBE:
        # Same width, weights, shuffle and normalization as the first pass.
        x[:,:,:,14:]=0.
        x[0,:,:,:10]=0.  # restore current and most recent commanded/observed state
        x[0,:,:,3]=q[:,-1]-plan[:,3]
        x[1]=x[0]
        x[1,:,:,6]=dq[:,-1]
        for j,h in enumerate((.0005,.001,.002,.004)):
            z=np.zeros_like(du[:,0])
            for k in range(4):
                z=np.clip(z+du[:,k],-h,h)
            x[3,:,:,14+j]=z
            x[3,:,:,18+j]=np.clip(du[:,-1],-h,h)
            x[3,:,:,22+j]=np.clip(q[:,-1]-plan[:,3],-h,h)
        for j,h in enumerate((.0005,.001,.002,.004)):
            for m,w in enumerate((du[:,-1],dq[:,-1],plan[:,4]-q[:,-1])):
                x[4,:,:,14+4*m+j]=np.clip(w,-h,h)
    return np.ascontiguousarray(x.transpose(0,2,1,3).reshape(-1,len(q),D))


def normalize(t,z,mean,scale):
    return t.where(scale>1e-7, ((z-mean)/scale.clamp_min(1e-7)).clamp(-6.,6.), 0.)


def learn(t,X,Y,seed):
    # Independent axis and method weights. Identical initialization and window order per seed.
    rng=t.Generator(device=X.device).manual_seed(seed)
    B,N,D0=X.shape
    def weight(i,o):
        v=t.randn(6,i,o,device=X.device,generator=rng)*(1./i)**.5
        return t.nn.Parameter(v.repeat(len(METHODS),1,1))
    def bias(n):
        return t.nn.Parameter(t.zeros(B,1,n,device=X.device))
    a,b,c,d,e,f=weight(D0,32),bias(32),weight(32,32),bias(32),weight(32,1),bias(1)
    def forward(z):
        h=t.nn.functional.silu(t.bmm(z,a)+b)
        h=t.nn.functional.silu(t.bmm(h,c)+d)
        return (t.bmm(h,e)+f).squeeze(-1)
    opt=t.optim.AdamW((a,b,c,d,e,f),lr=.004,weight_decay=.0001)
    for n in range(640):
        if n==480:
            opt.param_groups[0]["lr"]=.001
        ix=t.randint(N,(768,),generator=rng,device=X.device)
        value=forward(X.index_select(1,ix))
        loss=((value-Y.index_select(1,ix))**2).mean(1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert bool(t.isfinite(loss))
    return forward,[v.detach().cpu().numpy() for v in [a,b,c,d,e,f]]


def predict(t,fn,mean,scale,bias,old,plans,geom,device):
    n=len(old); h=len(METHODS)
    q=np.broadcast_to(old,(h,*old.shape)).copy()
    seq=[]
    with t.no_grad():
        for r in range(H):
            a=np.stack([inputs(q[k],plans[:,r:r+5],geom[:,r])[k*6:k*6+6] for k in range(h)])
            z=t.as_tensor(a.reshape(h*6,n,D),device=device)
            out=fn(normalize(t,z,mean,scale))+bias
            y=plans[None,:,4+r]+out.cpu().numpy().reshape(h,6,n).transpose(0,2,1)/1000.
            q=np.concatenate((q[:,:,1:],y[:,:,None,:]),2)
            seq.append(y)
    return np.stack(seq,2)

def score(kin,group,label,method,seed,pred,true,dt):
    assert pred.shape==true.shape and np.isfinite(pred).all()
    n=len(pred)
    xyz,rot=kin.xyz(pred.reshape(-1,6))
    tx,tr=kin.xyz(true.reshape(-1,6))
    angle=Rotation.from_matrix(rot@tr.transpose(0,2,1)).magnitude().reshape(n,H)*1000
    delta=(xyz-tx).reshape(n,H,3)*1000
    dist=np.linalg.norm(delta,axis=2)
    rms=lambda z:np.sqrt((z*z).mean())
    for name,ix in (("one",slice(0,1)),("four",slice(3,4)),("path",slice(0,4))):
        yield dict(family=group,record=label,model=method,seed=seed,window=name,n=n,
                   dt_ms=np.median(dt[:,ix.stop-1]),joint_rms_mrad=rms(pred[:,ix]-true[:,ix])*1000,
                   tcp_rms_mm=rms(dist[:,ix]),tcp_mae_mm=dist[:,ix].mean(),
                   tcp_p95_mm=np.percentile(dist[:,ix],95),z_rms_mm=rms(delta[:,ix,2]),
                   rotation_rms_mrad=rms(angle[:,ix]))


def run(data,out,device):
    import torch as t
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    kin=Kinematics(data)
    a,counts=read(data,kin)
    table(out,"wholearm_counts.csv",counts)
    vf=(a["part"]=="validation")
    raw=inputs(a["old"],a["goal"][:,:5],a["features"][:,0])
    y=(a["truth"][:,0]-a["goal"][:,4])*1000.
    rows=[]
    for group in sorted(set(a["family"][vf])):
        train=~vf & (a["family"]!=group)
        test=vf & (a["family"]==group)
        assert train.sum() and test.sum() and len(set(a["label"][test]))==1
        assert not (set(a["label"][train])&set(a["label"][test]))
        assert len(set(a["label"][train]))==80
        X=t.as_tensor(raw[:,train],device=device)
        Y=t.as_tensor(np.tile(y[train].T.astype("f"),(len(METHODS),1)),device=device)
        mean=X.mean(1,keepdim=True)
        scale=X.std(1,keepdim=True,unbiased=False)
        bias=Y.mean(1,keepdim=True)
        X=normalize(t,X,mean,scale)
        old,plan,geom=(a[k][test] for k in ("old","goal","features"))
        def store(tag,seed,p):
            rows.extend(score(kin,group,a["label"][test][0],tag,seed,p,
                              a["truth"][test],a["dt"][test]))
        store("target",0,plan[:,4:])
        store("hold",0,np.repeat(old[:,-1:],H,1))
        z=X.double()
        A=z.transpose(1,2)
        w=t.linalg.solve(A@z+z.shape[1]*.01*t.eye(D,device=device),
                         A@(Y-bias).double().unsqueeze(-1)).float()
        for seed in (0,*SEEDS):
            if seed==0:
                fn=lambda v:t.bmm(v,w).squeeze(-1)
                tag="ridge"
                weights=[w.cpu().numpy()]
            else:
                fn,weights=learn(t,X,Y-bias,seed)
                tag="mlp"
            pred=predict(t,fn,mean,scale,bias,old,plan,geom,device)
            # Future reference values may not change the first output.
            alt=plan.copy()
            alt[:,5:]+=0.1
            gx=geom.copy()
            gx[:,1:]+=1
            yp=predict(t,fn,mean,scale,bias,old,alt,gx,device)
            np.testing.assert_array_equal(pred[:,:,0],yp[:,:,0])
            for k,m in enumerate(METHODS):
                store(tag+"_"+m,seed,pred[k])
            np.savez(out/f"{group}_{seed}.npz",*weights,mean=mean.cpu().numpy(),
                     scale=scale.cpu().numpy(),bias=bias.cpu().numpy(),pred=pred)
        print(group,train.sum(),test.sum(),flush=True)
    assert len(rows)==11*22*3
    table(out,"wholearm_scores.csv",rows)
    print("verified",len(rows),"scores, timing checked; torch",t.__version__,device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    p.add_argument("--probe",action="store_true")
    a=p.parse_args()
    if a.probe:
        METHODS=PROBE
    if not __debug__:
        raise RuntimeError("checks required")
    run(a.data,a.output,a.device)
