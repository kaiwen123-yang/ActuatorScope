"""Real process and transport for cached identification. Both early and delayed plans are recomputed live."""
import ts_clock as clock
import mx_tsrun as timing
from mx_yadirect import bound
from tt_repair import prior,infer,geometry,optimize,recovery,NAMES,init
from mx_tsrun import DIR,verify,tag,SPEC,np,ALL
from ts_clock import STAMP,ThreadPoolExecutor,Geometry,prepare,traceback,SimpleNamespace,START
from tn_kin import backend
MODES=(("neural",True),("classic",True),("direct",True))
def worker(pipe):
    try:
        nets=init();backend()
        pool=ThreadPoolExecutor(max_workers=2);pipe.send("ready")
        while True:
            record=pipe.recv()
            if record is None:break
            if record[0]=="configure":
                _,initial,ref,goal,span=record
                t=STAMP();geo=Geometry(initial);co=prepare(initial,ref,knots=4)
                cache=None;action=None
                pipe.send(("configured",STAMP()-t));continue
            slot,rule,pair,H,base,delta,mass=record
            t=STAMP()
            d=SimpleNamespace(q=initial,geo=geo,obs=H["obs"],cmd=base+delta,x=H["x"],pri=H["pri"],
                   geometry=H["physics"],span=span,cut=START[slot],mass=mass,ref=ref,goal=goal)
            assert len(d.obs)==d.cut+1 and not delta[:24].any()and pair
            update=slot==1 and cache is not None and np.array_equal(delta,action)
            est=prior(d,nets,rule)
            def one(j):
                p,v=infer(d,co,est,(0,2)[j],cache[j]if update else None,1 if update else 4)
                return p,geometry(d,p,co,24 if slot==0 else 38),v["z"]
            pars,worlds,Z=map(list,zip(*pool.map(one,range(2))))
            if not slot:
                cache=Z
                act,log=optimize(d,co,worlds)
                action=act.copy()
            else:
                table={id(p):v for p,v in zip(pars,worlds)}
                law=bound(recovery,geometry=lambda obj,q,*_:table[id(q)])
                act,log=law(d,base,co,pars)
            end=STAMP()
            pipe.send((slot,act,log,end-t,end))
        pool.shutdown()
    except BaseException:pipe.send(("error",traceback.format_exc()))
    finally:pipe.close()
def expected(r,i,h,rep,den,rule,mask):
    j=SPEC.index((h,rep,den))
    key=tag(r,i)
    with np.load(verify(DIR/"tqplan"/key)/"choice.npz")as f:
        base=f["cmd"][j]
        once=f["delta"][j,ALL.index(rule+"_once")]
        late=f["delta"][j,ALL.index(rule+"_late")]
    if mask[1]and(mask[0]or not once.any()):
        t="ttexec";label=rule+"_warm";index=NAMES.index(label)
        with np.load(verify(DIR/"ttplan"/key)/"update.npz")as f:
            x=f["delta"][j,2+3*("classic","neural","direct").index(rule)]
    else:
        t="tqexec"
        if mask[1]:label=rule+"_late";x=late
        elif mask[0]:label=rule+"_once";x=once
        else:label="hold";x=base*0.
        index=ALL.index(label)
    with np.load(verify(DIR/t/key)/"actual.npz")as f:y=f["y"][j,index]
    return label,base+x,y
def episode(pipe,r,i,h,rep,den,rule,use_pair,timed=True,group="dev",inspect=True):
    a,z=clock.episode(pipe,r,i,h,rep,den,rule,use_pair,timed,group,False)
    if inspect:
        z,cmd,y=expected(r,i,h,rep,den,rule,tuple(a["accepted"]))
        a["gap"]=float(abs(cmd-a["cmd"]).max());a["scoregap"]=float(abs(y-a["score"]).max())
        assert a["gap"]<1.e-9 and a["scoregap"]<1.e-6,(r,i,z,a["gap"],a["scoregap"])
    return a,z
launch=bound(clock.launch,worker=worker)
def baseline(r,i,h,rep,den):
    with np.load(verify(DIR/"ttexec"/tag(r,i))/"actual.npz")as f:
        return f["y"][SPEC.index((h,rep,den))]
warm=bound(timing.warm,episode=episode,MODES=MODES)
# In the reused timing reporter, the ideal two-cut treatment is the one-step update.
names=tuple(k.replace("_twice","_cold").replace("_warm","_twice")for k in NAMES)
measure=bound(timing.measure,episode=episode,launch=launch,warm=warm,MODES=MODES,baseline=baseline,ALL=names)
