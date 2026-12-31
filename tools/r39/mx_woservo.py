"""Actual 20 Hz feedback replacement. A real controller never sees another plan's observation or any truth."""
from wo_live import Stream,S
from mx_wopackets import request
from mx_wjcontrol import F,GRID,NAMES,sw_sample,tag,verify,Task,DIR,dep,result,export,Path,os,sys,json,np
from mx_wdtrial import load_control,weigh,wrap,tables,adjust
from zk_io import controller,init_world,probe,report,intervene
from qx_stats import compare
from mx_wograde import ITEMS
BASE=("hold","previous","joint")
# Every entry references an already signed plan, a causal readout, a feedback choice and a blend.
MODES=(("hold","hold","original","old",0.),("previous","previous","original","old",0.),
     ("joint","joint","original","old",0.),("hold_instant","hold","joint","current",.5),
     ("hold_interval","hold","joint","interval",.5),("hold_direct","hold","direct","interval",.5),
     ("previous_interval","previous","joint","interval",.5),
     ("instant","joint","joint","current",.5),("primary","joint","joint","interval",.5),
     ("light","joint","joint","interval",.1),("full","joint","joint","interval",1.),
     ("direct","joint","direct","interval",.5),("noaction","joint","noaction","interval",.5),
     ("no_command","joint","nocommand","interval",.5),("raw_mix","joint","joint","unfiltered",.1),
     ("delta_now","joint","joint","current_change",.5),("delta_mean","joint","joint","mean_change",.5),
     ("delta_direct","joint","direct","mean_change",.5))
LABELS=tuple(v[0]for v in MODES)
SENSORS=("joint","direct","noaction","nocommand")
SOURCES=tuple(dict.fromkeys(F+S+("mx_woservo.py","mx_wjcontrol.py","mx_wograde.py","dx_switch.py",
             "jx_control.py","kv_bank.py",DIR/"wograde/check/done.json",DIR/"wjcontrol/summary/done.json",
             DIR.parents[1]/"work/experiments/r39/wo_servo.md")))
def observers():return {k:Stream(k)for k in SENSORS}
def servo(a,stream,mode,portion):
    old=a.sensor.step
    stream.reset();bias=0.;change=0.;seq=[];r=request()
    def tick(packet):
        nonlocal bias,change
        k=stream.t
        frozen=a.ctrl.pi.committed.copy()
        f,v=old(packet)
        z=stream.tick(a.sensor.raw[-1],a.sensor.memory[-1],frozen).mean(0)
        sample=z[0]if mode in ("current","current_change")else z[13]-r[k,1]
        l=float(packet["aux"][23])
        bias=.8*bias+.2*(sample-l)
        target=sample if mode=="unfiltered"else l+max(0.,bias)
        change=.8*change+.2*(sample-f)
        if mode.endswith("_change"):target=v+np.clip(change,-.04,.04)
        next_signal=v+portion*(target-v)if k>=29 else v
        seq.append((float(next_signal-v),float(sample),frozen))
        return f,float(next_signal)
    a.sensor.step=tick
    return seq
def truth(log):
    z=np.vstack(log);step=z.reshape(64,50,-1)
    return np.column_stack((z[::50,50],z[::50,18:24],z[::50,32:38],
           step[:,:,50].mean(1),step[:,:,24:30].mean(1),step[:,:,32:38].mean(1)))
def current(a,wire,log,nets):
    x=np.stack(a.sensor.raw);h=np.stack(a.sensor.memory);v=np.stack(a.sensor.estimate)
    measured=x[:,6:].reshape(64,6,10)[:,:,0]
    pre=np.column_stack((v,v[:,:1],measured,v[:,7:13]))
    readings=[pre]+[net.play(x,h,wire).mean(0)for net in nets.values()]
    assert all(z.shape==(64,26)for z in readings)
    return np.stack(readings)-truth(log)[None]
def execute(s,m,w,r,i,rep,sub,tap,z,nets,kind,mode,portion):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,sub,rep)
    log=[];masks=[];sig=[];sent=[]
    extra=servo(a,nets[kind],mode,portion)if portion else None
    try:
        for k in range(64):
            p=env.sensed(k)
            if not k:a.start_step(p,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            if k==24:intervene(a,wrap(z),np.zeros(2))
            u,_,v,mask=a.step(k,p)
            if extra is not None:np.testing.assert_array_equal(extra[-1][2],u)
            log.append(env.advance(k,u));masks.append(mask);sent.append(u);sig.append(v)
    finally:env.reset_parameters()
    cmd=np.stack(sent)
    y,_=report(a,log,sig,masks,cmd)
    if extra is not None:
        assert len(extra)==64 and not any(x[0]for x in extra[:29])
        return y,cmd,None,max(abs(x[0])for x in extra)
    return y,cmd,current(a,cmd,log,nets),0.
def task(r,i,short=False):
    p=verify(DIR/"wjcontrol"/tag(r,i));t=verify(DIR/"wjcontrol"/("x"+tag(r,i)))
    d=dict(np.load(p/"sealed.npz"));old=np.load(t/"actual.npz")["y"]
    nets=observers();s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    values=[];est=[];cost=[];checks=[]
    for h,w in enumerate(ws[:1]if short else ws):
        Y=[];D=[];M=[]
        for j,(a,b)in enumerate(((0,2),(0,4),(1,2),(1,4))[:1 if short else 4]):
            earlier={};q=[];sensor=[];stats=[]
            for label,rule,kind,mode,weight in MODES:
                k=NAMES.index(rule);z=d["actions"][h,k];tap=int(d["tap"][h,k])
                y,v,err,increment=execute(s,m,w[0],r,i,a,b,tap,z,nets,kind,mode,weight)
                if label in BASE:
                    checks.append(abs(y-old[h,j,k]).max());earlier[rule]=v;sensor.append(err)
                reference=earlier[rule]
                np.testing.assert_array_equal(v[:30],reference[:30])
                q.append(y);stats.append((abs(v-reference).max(),increment,np.sqrt(np.mean((v[30:]-reference[30:])**2))))
            Y.append(q);D.append(sensor);M.append(stats)
        values.append(Y);est.append(D);cost.append(M)
    raw=np.array(est)
    assert raw.shape[2:]==(3,len(nets)+1,64,26)
    assert max(checks)<1.e-9 and np.isfinite(raw).all()and np.isfinite(values).all()
    label=[];diag=[]
    for period,x in (("all",raw),("late",raw[...,29:,:]),("contact",raw[...,20:46,:])):
        for key,axis in ITEMS:
            v=x[...,axis]**2
            diag.append(np.sqrt(v.mean((0,1,2,4,5))));label.append(period+"_"+key)
            u=x[:,:,1:,...,axis]-x[:,:,:1,...,axis]
            diag.append(np.sqrt((u**2).mean((0,1,2,4,5))));label.append(period+"_action_"+key)
    return dict(y=np.array(values),state=np.stack(diag,1),control=np.array(cost)),dict(root=r,parent=i,
         simulations=len(LABELS)*len(ws)*4,checks=len(checks),maxerr=max(checks),metrics=label)
def close(out):
    values=[];stats=[];updates=[];records=[]
    for r,i in GRID:
        p=dep(tag(r,i))
        with np.load(p/"servo.npz")as f:
            values.append(f["y"]);stats.append(f["state"]);updates.append(f["control"])
        records.append(json.loads((p/"result.json").read_text()))
    y=np.stack(values);d=np.stack(updates)
    pairs=[("primary",k)for k in LABELS[1:]if k!="primary"]+[("hold_interval","hold_instant"),("previous_interval","previous")]
    s=tables(out,"servo",y,LABELS,pairs,{"all":list(range(1,len(LABELS)))})
    estimators=("previous",*SENSORS)
    a,b=compare(estimators,np.stack(stats),records[0]["metrics"],[("joint",k)for k in estimators if k!="joint"])
    info=[]
    for j,(label,base,*_)in enumerate(MODES):
        c=d[:,:,:,j]
        u=s["joint"][:,j];f=s["joint"][:,LABELS.index(base)]
        info.append(dict(method=label,base=base,n=len(u),changed=(c[...,0]>1.e-10).sum(),max_rad=c[...,0].max(),
             sensor_N=c[...,1].max(),rms_mrad=c[...,2].mean()*1000.,won=(u&~f).sum(),lost=(~u&f).sum()))
    export(out/"state.csv",a);export(out/"state_pairs.csv",b);export(out/"effect.csv",info)
    adjust(out,"o3")
    result(dict(n=len(y),methods=len(LABELS),simulations=sum(v["simulations"]for v in records),
        same_history=sum(v["checks"]for v in records),gap=max(v["maxerr"]for v in records),ticks=64*int(np.prod(y.shape[:-1]))))
def plan():
    a={}
    for r,i in GRID:
        key=tag(r,i);pins=tuple(DIR/"wjcontrol"/(q+key)/"done.json"for q in ("","x"))
        a[key]=Task("mx_woservo.py",(r,i),files=SOURCES+pins)
    a["summary"]=Task("mx_woservo.py",("summary",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:
        d,h=task(*map(int,sys.argv[1:]));np.savez(out/"servo.npz",**d);result(h)
