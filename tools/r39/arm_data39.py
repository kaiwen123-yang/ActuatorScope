"""Causal PiPER-H geometry on existing development records. No control or data download."""
from base39 import *
import records38 as rec
import coupling38 as prior
sys.path.insert(0,str(RUN/"mj"))
import sixplant as robot

mj=robot.mj
R=OUT/"arm"
R.mkdir(exist_ok=True)
ORDER=("train","validation")
NAMES=("q","gravity","gravity_change","inertial","command","cross_bias",
       "previous_mass","wrong_kinetic","wrong_command","wrong_bias","wrong_gravity",
       "speed","accel","effective_command")


def raw(which):
    assert which in ORDER
    folder=rec.DATA/"h/dev108"
    checks={line.split()[1]:line.split()[0]for line in (folder/"SHA256SUMS").read_text().splitlines()}
    files=sorted((folder/which).glob("*/command.npz"))
    assert len(files)==(96 if which=="train"else 12)
    loaded=[]
    rows=[]
    time_info=[]
    for i,f in enumerate(files):
        assert sha(f)==checks[f.relative_to(folder).as_posix()]
        d=load(f)
        stamp=d["t_ns"]
        submit=d["submitted_ns"]
        q=d["q_rad"]
        g=d["goal_rad"]
        a,b,c,idx=rec.original.windows(stamp*1.e-9,q,d["current_A_sdk"],g,d["valid"],d["segment"],.075,submit*1.e-9,.05)
        loaded.append((a,b,c,idx))
        assert np.all(stamp[idx-1]<=submit[idx]) and np.all(submit[idx]<stamp[idx])
        assert not d["force_valid"].any()
        on=(d["source_ns"][idx]-submit[idx,None])*1.e-6
        assert np.all(d["source_ns"][idx-1]<=submit[idx,None])
        for m,can in enumerate(d["source_ids"]):
            offset=on[:,m]
            time_info.append(dict(part=which,rec=i,source=hex(int(can)),windows=len(idx),prior_or_equal=int((offset<=0).sum()),
                    min_ms=offset.min(),median_ms=np.median(offset),max_ms=offset.max()))
        keep=np.r_[False,(np.diff(idx)==1)&(d["segment"][idx[:-1]]==d["segment"][idx[1:]])]
        def causal(q0,g0):
            now=idx-1
            t1=(stamp[now]-stamp[now-2])[:,None]*1.e-9
            t0=(stamp[now-2]-stamp[now-4])[:,None]*1.e-9
            v=(q0[now]-q0[now-2])/t1
            w=(q0[now-2]-q0[now-4])/t0
            acc=2.*(v-w)/(t1+t0)
            command=(g0[idx]-q0[now]-.05*v)/(.05**2)
            return np.stack([q0[now],v,acc,command,g0[idx]-g0[now]],1)
        fields=causal(q,g)
        pivot=len(idx)//2
        changed=q.copy()
        changed[idx[pivot]:]+=2.
        altered=g.copy()
        altered[idx[pivot]+1:]-=2.
        np.testing.assert_array_equal(causal(changed,altered)[:pivot+1],fields[:pivot+1])
        rows.append(dict(inp=fields,rec=np.full(len(idx),i),continuation=keep,index=idx))
    verified=rec.verify("H_"+which,loaded)
    total={k:np.concatenate([x[k]for x in rows])for k in rows[0]}
    return total,time_info,verified


def projected(inp):
    m=robot.robot(0.)
    state=mj.MjData(m)
    assert m.nv==6 and m.nq==6 and mj.__version__=="3.3.0"
    inertia=np.empty((6,6))
    result=np.empty((len(inp),6,len(NAMES)))
    # Joint positions are the most recent measured coordinates. No unobserved force enters.
    worst=0.
    lowest=1.e10
    perm=np.roll(np.arange(6),1)
    for j,(q,v,a,cmd,delta) in enumerate(inp):
        state.qpos[:]=q
        state.qvel[:]=v
        mj.mj_forward(m,state)
        mj.mj_fullM(m,inertia,state.qM)
        total=state.qfrc_bias.copy()
        if j%97==0:
            state.qacc[:]=a
            check=np.zeros(6)
            mj.mj_rne(m,state,1,check)
            worst=max(worst,float(abs(check-total-inertia@a).max()))
            lowest=min(lowest,float(np.linalg.eigvalsh(inertia).min()))
            np.testing.assert_allclose(inertia,inertia.T,rtol=0.,atol=1.e-11)
        bias=np.empty(6)
        local=np.zeros(6)
        for i in range(6):
            state.qvel[:]=0.
            state.qvel[i]=v[i]
            mj.mj_comVel(m,state)
            mj.mj_rne(m,state,0,bias)
            local[i]=bias[i]
        state.qvel[:]=0.
        mj.mj_comVel(m,state)
        gravity=np.zeros(6)
        mj.mj_rne(m,state,0,gravity)
        state.qpos[:]=q+delta
        mj.mj_forward(m,state)
        dg=state.qfrc_bias-gravity
        own=np.diag(inertia).copy()
        cross=inertia-np.diag(own)
        other=total-local
        wrong=cross[perm][:,perm]
        result[j]=np.stack([q,gravity,dg,cross@a,cross@cmd,other,own,wrong@a,
                            wrong@cmd,other[perm],gravity[perm],v,a,cmd],1)
    assert worst<1.e-8 and lowest>0. and np.isfinite(result).all()
    return result,worst,lowest


def prepare():
    time=[]
    manifest={}
    for part in ORDER:
        a,rows,v=raw(part)
        time+=rows
        data,worst,floor=projected(a["inp"])
        dst=R/(part+".npz")
        save(dst,derived=data.astype("f"),**a)
        manifest[part]=dict(output=sha(dst),raw=v,rne_residual_Nm=worst,smallest_eigen=floor,
                 omitted=int((~a["continuation"]).sum()),check_sources=sum(r["prior_or_equal"]for r in rows))
        print(part,manifest[part],flush=True)
    export(R/"source_times.csv",time)
    write(R/"geometry.json",dict(records=manifest,signals=NAMES,mujoco=mj.__version__,
         assets=robot.rig.SOURCES,code=signed(__file__,robot.rig.__file__,robot.__file__,prior.__file__,rec.__file__),
         old=prior.signature(),times=sha(R/"source_times.csv")))


if __name__=="__main__":
    prepare()
