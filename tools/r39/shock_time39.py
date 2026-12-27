"""Correct trace-index and jump audit. Supersedes the timing/curves of the first shock_tail39 pass."""
from base39 import *
import shock_tail39 as old
from shock_tail39 import KINDS,LOOP,u,sim,replay,repeated
from jobs39 import job,run

BASE=old.ROOT/"corrected"
BASE.mkdir(exist_ok=True,parents=True)
# The raw trace has a command, six endpoint values and six within-frame summaries.
RAW_I,RAW_S=7,9
COST_I,COST_S=9,11
assert sim.COST_NAMES[COST_S]=="grid_peak_Nm"and sim.COST_NAMES[COST_I]=="grid_peak_A"


def mesh(z,x,after):
    a,v,q,w=x[:,:4].T
    k=z[:,19 if after else 1]
    b=z[:,20 if after else 2]
    c=z[:,3]
    asym,hard=z[:,9],z[:,10]
    gap=a-q
    e=gap-np.clip(gap,-b*(1.-asym),b*(1.+asym))
    torque=k*e*(1.+hard*np.minimum(4.,e**2*1.e4))+c*np.minimum(1.,abs(e)/.0006)*(v-w)
    stored=k*(.5*e**2+hard*(2500.*np.minimum(abs(e),.02)**4+2.*np.maximum(e**2-.02**2,0.)))
    kinetic=.5*z[:,15 if after else 0]*w**2
    return torque,stored,kinetic


def run():
    ledger=table(old.ROOT/"shock_points.csv")
    oldpaths=table(old.ROOT/"shock_paths.csv")
    assert len(ledger)==88 and len(oldpaths)==1760
    output=[]
    paths=[]
    summary=[]
    for tag in LOOP:
        if not any(a["group"]==tag for a in ledger):
            continue
        v0,h0=repeated.data(tag),repeated.data(tag,True)
        m=repeated.get(tag,"main")
        b=repeated.get(tag,"dev")
        for j,kind in enumerate(KINDS):
            records=[x for x in ledger if x["group"]==tag and x["program"]==kind]
            if not records:
                continue
            indexes=np.array([int(a["parent"])*2+int(a["arm"])for a in records])
            rr=np.array([int(a["noise"])for a in records])
            select=(j,rr,indexes)
            v={k:x[j,indexes]for k,x in v0.items()}
            h={k:x[j,indexes]for k,x in h0.items()}
            ns=np.stack([h0["noise"][j,:,:20]]+[repeated.repeat_noise(tag,r)for r in range(1,8)])
            h["noise"]=ns[rr,indexes]
            z=h["z"]
            full=m["applied"][select]
            group=np.stack([np.zeros_like(full),full],1)
            y=replay.replay(kind,v,h,group)
            a,c=old.account(y,z,h,v)
            np.testing.assert_array_equal(y[:,0,:,0],b["command"][select])
            np.testing.assert_array_equal(y[:,1,:,0],m["command"][select])
            np.testing.assert_allclose(a[:,1,COST_S],[float(q["rise"])for q in records],atol=2.e-10,rtol=0.)
            for raw,price in ((RAW_S,COST_S),(RAW_I,COST_I)):
                np.testing.assert_array_equal(y[...,raw].max(2),c[...,price])
            assert (y[...,RAW_S]+1.e-10>=abs(y[...,5])).all()
            assert (y[...,RAW_I]+1.e-10>=abs(y[...,6])).all()
            n=len(records)
            iq=np.arange(n)
            tick=z[:,16].astype(int)-160
            assert (tick>0).all()
            fields=[{}for _ in records]
            gap=maxgap=0.
            for side,prefix in ((0,"default"),(1,"policy")):
                _,raw,g,states=u.simulate(kind,z,y[:,side,:,0],h["x"],v["cmd"][:,-1],160,4,True,True)
                np.testing.assert_array_equal(y[:,side,:,1:7],raw[:,:,:6])
                np.testing.assert_array_equal(y[:,side,:,7:],g)
                prev=states[iq,tick-1]
                before,oldV,oldK=mesh(z,prev,False)
                after,newV,newK=mesh(z,prev,True)
                gap=float(abs(before-y[iq,side,tick-1,5]).max())
                maxgap=max(maxgap,gap)
                assert gap<1.e-10
                assert (abs(after)<=y[iq,side,tick,RAW_S]+1.e-10).all()
                values=dict(before=before,after=after,storage_jump=newV-oldV,inertia_jump=newK-oldK,
                    peak_step=y[:,side,:,RAW_S].argmax(-1),
                    at_boundary=abs(abs(after)-c[:,side,COST_S])<=1.e-9)
                for i in range(n):
                    fields[i].update({prefix+"_"+k:(int(x[i])if k in ("peak_step","at_boundary")else x[i])for k,x in values.items()})
            # Check whether removing the unknown change affects the strategy or the reference maximum.
            clean=dict(h,z=old.variation(z,0))
            _,cc=old.account(replay.replay(kind,v,clean,group),clean["z"],clean,v)
            for i,q in enumerate(records):
                label={k:q[k]for k in ("group","program","parent","arm","noise")}
                key=dict(**{k:x for k,x in q.items()if k!="peak_tick"},
                       **fields[i],default_unshifted=cc[i,0,COST_S],policy_unshifted=cc[i,1,COST_S],
                       default_shift=c[i,0,COST_S]-cc[i,0,COST_S],policy_shift=c[i,1,COST_S]-cc[i,1,COST_S])
                assert abs(key["policy_shift"]-key["default_shift"]-float(q["rise"])+float(q["no_change"]))<1.e-9
                output.append(key)
                for r in range(20):
                    path=dict(**label,tick=r,onset=tick[i],reference=v["ref"][i,r],offset=full[i,r],
                         default_u=y[i,0,r,0],issued=y[i,1,r,0],default_tau=y[i,0,r,5],tau=y[i,1,r,5],
                         default_peak=y[i,0,r,RAW_S],peak=y[i,1,r,RAW_S],
                         default_current_peak_A=y[i,0,r,RAW_I],current_peak_A=y[i,1,r,RAW_I])
                    paths.append(path)
            summary.append(dict(tag=tag,program=kind,count=n,history_error=maxgap,
                       boundary=sum(v["policy_at_boundary"]for v in fields)))
    assert len(output)==88 and len(paths)==1760
    for q in output:
        chosen=[p for p in paths if all(q[k]==p[k] for k in ("group","program","parent","arm","noise"))]
        assert len(chosen)==20
        for k,j in (("peak","actual_peak"),("default_peak","base_peak")):
            assert abs(max(a[k]for a in chosen)-float(q[j]))<1.e-9
        assert abs(max(a["current_peak_A"]for a in chosen)-max(a["default_current_peak_A"]for a in chosen)
                   -float(q["current_rise"]))<1.e-9
    export(BASE/"shock_points.csv",output)
    export(BASE/"shock_paths.csv",paths)
    write(BASE/"shock_time.json",dict(cases=summary,trajectories=88,frame_records=len(paths),
          previous=sha(old.CHECK),source={**old.source(),**signed(__file__)},
          maxgap=max(v["history_error"]for v in summary),boundary=sum(v["boundary"]for v in summary)))
    print(len(output),len(paths),read(BASE/"shock_time.json")["boundary"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="compute":
        run()
    else:
        items=[job("time",["shock_time39.py","compute"],[BASE/k for k in
              ("shock_points.csv","shock_paths.csv","shock_time.json")],sources=[Path(old.__file__),*old.STATIC],
              inputs=[old.CHECK,old.ROOT/"shock_points.csv",OUT/"state/shocktail.report.json"])]
        from jobs39 import run as drive
        drive("shocktime",items,dict(cpu=1,gpu=1),check="--check"in sys.argv)
