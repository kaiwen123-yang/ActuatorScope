"""Paired loads with identical devices. The observer reads no true dynamics."""
from zk_io import controller,probe,init_world,load_control,weigh,sw_sample,plant,snapshot,ZFILES
from zs_basis import GROUP,person,keys
from vb_signal import sense,prepose,amend
from mx_flow import DIR,TOP,Task,verify,dep,result
from pathlib import Path
import numpy as np,os,sys,json
F=tuple(dict.fromkeys(ZFILES+("mx_vbdata.py","vb_signal.py","zs_basis.py","mx_zldata.py","dx_contactctl.py","dx_phase.py","jx_episode.py",
    "dx_switch.py","dx_duet.py","vc_queue.py","mx_tmux.sh",TOP/"experiments/r39/vb_model.md")))
def trace(s,m,w,r,arm,prep):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,arm,2,0)
    X=[];Y=[];p=[];U=[];raw=[];peak=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==4:move=prepose(a.geom,y[:6])
            if k==19 and prep==1:probe(a,2)
            u=a.step(k,y)[0]
            if prep==2 and 5<=k<24:amend(a,u,move[k+1])
            X.append(sense(a,k,y,u));U.append(u);raw.append(y)
            obs=a.obs.filter.obs.device.o
            anchor=snapshot(obs);truth=snapshot(env.o)
            nominal=obs.args[0][30:36].copy()
            mat=env.c["env"][k*50,2:9].copy()
            z=a.sensor.estimate[-1]
            v=env.advance(k,u)
            gain=env.o.args[0][30:36]/nominal-1.
            g=np.r_[1000.*(mat[0]-a.ref["nominal"]),np.log(mat[1]/900.),(mat[2]-10.)/6.,mat[3:5]]
            base=np.r_[z[0],z[1:7],z[7:13]]
            true=v[0,np.r_[50,18:24,32:38]]
            Y.append(np.r_[gain,g,truth-anchor,true-base])
            p.append(base);peak.append(np.r_[v[:,57].max(),v[:,59:71].max(0),np.sqrt((v[:,np.r_[24:30,32:38]]**2).mean(0))])
    finally:env.reset_parameters()
    return dict(x=np.stack(X),y=np.stack(Y),prior=np.stack(p),raw=np.stack(raw),wire=np.stack(U),peaks=np.stack(peak))
def stack(a):return {k:np.stack([v[k]for v in a])for k in a[0]}
def sample(split,i,m,w):
    r=GROUP[split][0];j=person(split,i);s=sw_sample(r,j)
    d=stack([stack([trace(s,m,w,r,arm,k)for k in range(3)])for arm in keys(j)])
    for k in ("x","raw","wire"):
        np.testing.assert_array_equal(d[k][0,:,:20],d[k][1,:,:20])
        for q,t in ((1,20),(2,6)):np.testing.assert_array_equal(d[k][:,0,:t],d[k][:,q,:t])
    assert d["y"].shape==(2,3,64,66)and all(np.isfinite(v).all()for v in d.values())
    plant.robot.cache_clear();return d
def groups():return [(s,i)for s,(_,n)in GROUP.items()for i in range(0,n,6)]
def key(s,i):return s+str(i)
def plan():
    q={key(s,i):Task("mx_vbdata.py",(s,i),files=F)for s,i in groups()}
    q["summary"]=Task("mx_vbdata.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(key(s,i))/"result.json").read_text())for s,i in groups()]
        result(dict(count={s:sum(v["n"]for v in a if v["split"]==s)for s in GROUP},calls=len(a)*36))
    else:
        s=sys.argv[1];i=int(sys.argv[2]);m=load_control(["fuse"]);w=weigh()[0][0]
        a=stack([sample(s,j,m,w)for j in range(i,i+6)])
        np.savez(out/"train.npz",**a);result(dict(split=s,i=i,n=6,width=a["x"].shape[-1]))
