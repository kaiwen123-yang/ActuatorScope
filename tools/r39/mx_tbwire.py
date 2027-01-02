"""Score-only intervention on issued wires. Every hybrid starts at the same physical state and queue.
The replay is never used to initialize a real controller or to supply any sensor value to a network."""
from mx_ubbranch import (BFILES,POP,DIR,TOP,Task,dep,verify,tag,pairs,TYPES,sw_sample,plant,init_world,
                         observer,act,actual,packseq,result,export)
from mx_ukall import item
from zk_io import load_control,weigh
import os,sys,json
import numpy as np
from pathlib import Path
GRAPHS=("ubbranch","ublate")
SIGNALS=np.r_[24:30,32:38]
WFILES=BFILES+(
        "mx_tbwire.py","mx_ukall.py","mx_ublate.py","zk_io.py","mx_flow.py","mx_step.cpp","dx_plant.py","dx_hidden.py",
        "qx_queue.py","zk_pool.py","mx_tmux.sh",TOP/"experiments/r39/tb_design.md",DIR/"ukall/summary/done.json")
def point(mask):
    flat=np.flatnonzero(mask)
    return int(flat[0])if len(flat)else -1
def reduce(v):
    a=v[:,SIGNALS]
    y=np.r_[np.sqrt(np.mean(a*a,0)),v[:,59:71].max(0)]
    t=v.reshape(-1,50,v.shape[-1]);z=t[:,:,SIGNALS]
    # Signed time averages plus resolved RMS and the integrator peak envelope.
    bins=np.column_stack((z.mean(1),np.sqrt((z*z).mean(1)),t[:,:,59:71].max(1),
                          t[:,0,18:24],t[:,0,50],t[:,:,50].mean(1)))
    return y,bins
def run(j,models,stages=(0,1),limit=None):
    r,i=POP[j];sysid=tag(r,i);s=sw_sample(r,i)
    m,weights=models
    uk=verify(DIR/"ukall"/item(j//2*2))
    with np.load(verify(DIR/"vdmain"/sysid)/"live.npz")as f:wire=f["wire"]
    originals=[];counts=np.zeros(6,int);gap=0.;active=0;replayed=0;rows=[]
    for stage in stages:
        g=GRAPHS[stage];d,link=pairs(verify(DIR/g/sysid))
        path=uk/(g+str(j)+".npz");extra={}
        if path.is_file():
            with np.load(path)as f:extra=dict(f)
        for idx in np.flatnonzero(d["role"]==0):
            h=int(d["h"][idx]);rep=int(d["rep"][idx]);w=weights[h][0]
            issued=wire[h,2*rep,stage*2+1,:33]
            env=init_world(s,r,i,2,rep)
            try:
                obs=[];hist=[]
                for k,u in enumerate(issued):
                    obs.append(env.sensed(k));hist.append(env.advance(k,u))
                prefix=np.vstack(hist);origin=env.o.state()
                def roll(u):
                    env.o.restore(origin)
                    return np.vstack([env.advance(a+33,b)for a,b in enumerate(u)])
                def execute(z):
                    env.o.restore(origin)
                    a=observer(s,m,w,obs,issued)
                    return act(a,z,lambda t:env.sensed(33+t),lambda t,q:env.advance(33+t,q))
                u0=d["wire"][idx];tail0=roll(u0)
                old=np.vstack((prefix,tail0));ref,base=reduce(old)
                goal=s[0]["ref"]["request"]
                gap=max(gap,float(abs(actual(old,goal)-d["true"][idx]).max()))
                context=len(originals)
                originals.append(dict(stage=stage,h=h,rep=rep,ref=ref,trace=base.astype("f"),cmd=u0))
                work=[(int(d["role"][k]),d["cmd"][k],d["wire"][k],d["true"][k])for k in np.where((link==idx)&(d["role"]>0))[0]]
                if extra:
                    work.extend((2,extra["cmd"][k],None,extra["true"][k])for k in np.where(extra["reference"]==idx)[0])
                if limit:work=work[:limit]
                for role,z,saved,truth in work:
                    if saved is None:
                        u,tail=execute(z);active+=1
                    else:
                        u=saved;tail=roll(u)
                    replayed+=1
                    actual_path=np.vstack((prefix,tail))
                    gap=max(gap,float(abs(actual(actual_path,goal)-truth).max()))
                    y,bins=reduce(actual_path)
                    a=u0.copy();a[:,0]=u[:,0]
                    b=u.copy();b[:,0]=u0[:,0]
                    def hybrid(q):
                        if np.array_equal(q,u0):return ref
                        if np.array_equal(q,u):return y
                        return reduce(np.vstack((prefix,roll(q))))[0]
                    by1=hybrid(a);by5=hybrid(b)
                    # 00=ref; 10=by1; 01=by5; 11=y. The interaction is signed.
                    diff=tail-tail0;cmd=u-u0
                    torque=tail[:,32];baseline=tail0[:,32]
                    cross=2*baseline*diff[:,32];quad=diff[:,32]**2
                    e=(cross+quad).sum()/3200
                    assert abs(e-(y[6]**2-ref[6]**2))<2.e-13
                    signal=tail[:,6]
                    def changed(idx):return point(abs(diff[:,idx])>1.e-10)
                    onset=point((abs(cmd)>1.e-12).any(1))
                    direct=point(abs(cmd[:,0])>1.e-12)
                    tm=lambda m:1650+m if m>=0 else -1
                    timing=[tm(onset*50),tm(direct*50),tm(changed(75)),tm(changed(24)),tm(changed(32)),
                        tm(point(signal[1:]*signal[:-1]<0)+1)if (signal[1:]*signal[:-1]<0).any()else -1,
                        tm(point(tail[:,71]>0)),int(actual_path[:,65].argmax()),int(old[:,65].argmax())]
                    counts[role]+=1
                    rows.append(dict(ctx=context,role=role,output=y,by1=by1,by5=by5,
                         times=np.array(timing,dtype=np.int16),trace_delta=(bins-base).astype("f")[33:],
                         cmd_delta=cmd.astype("f"),cross=float(cross.sum()/3200),quad=float(quad.sum()/3200),
                         max_tau=float(abs(torque-baseline).max()),max_current=float(abs(diff[:,24]).max())))
            finally:env.reset_parameters()
    plant.robot.cache_clear()
    assert gap<1.e-7 and len(originals)==6*len(stages)
    values={("old_"+k):v for k,v in packseq(originals).items()}
    if rows:values.update(packseq(rows))
    return values,dict(root=r,parent=i,counts=counts.tolist(),n=len(rows),independent=active,
                       replayed=replayed,gap=gap)
def plan():
    d={}
    for j,(r,i)in enumerate(POP):
        f=tuple(DIR/k/tag(r,i)/"done.json"for k in ("vdmain",*GRAPHS))
        d[tag(r,i)]=Task("mx_tbwire.py",(j,),files=WFILES+f+(DIR/"ukall"/item(j//2*2)/"done.json",))
    d["summary"]=Task("mx_tbwire.py",("summary",),tuple(d))
    return d
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(*x))/"result.json").read_text())for x in POP]
        counts=np.sum([q["counts"]for q in a],0).tolist()
        assert counts[1:4]==[1667,5138,1678]and sum(counts)==11817
        export(out/"counts.csv",[dict(root=q["root"],parent=q["parent"],extra=q["independent"],gap=q["gap"],
              **dict(zip(TYPES[1:],q["counts"][1:])))for q in a])
        result(dict(n=len(a),counts=counts,independent=sum(q["independent"]for q in a),gap=max(q["gap"]for q in a)))
    else:
        v,b=run(int(sys.argv[1]),(load_control(["fuse"]),weigh()))
        np.savez(out/"cross.npz",**v);result(b)
