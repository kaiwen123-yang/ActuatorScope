"""Only the incremental estimate enters the live integrator. Both feedback streams advance causally."""
from mx_wocenter import S,ROOTS,PEOPLE,label,tag,N,Path,os,sys,json,np,DIR,Task,dep,result,verify,packseq,export,sw_sample
from mx_woservo import SOURCES,Stream,request,controller,init_world,probe,report,intervene,wrap,load_control,weigh,tables,adjust
from qx_stats import compare
from copy import copy
# reference index: -1 unchanged, 0 previous, 1 common projected.
# forecast: physical / learned / GRU / reanchored / omit predicted sensor change.
METHODS=(("hold",-1,0,"old",0.),("same",-1,1,"joint",.5),("previous",0,0,"old",0.),("projected",1,0,"old",0.),
        ("plain",0,1,"plain",.5),("plain_projected",1,1,"plain",.5),
        ("primary",0,1,"joint",.5),("strong",0,1,"joint",1.),("physical",0,0,"joint",.5),
        ("gru",0,2,"joint",.5),("level",0,3,"joint",.5),("direct",0,1,"direct",.5),
        ("blind",0,-1,"joint",.5),("instant",0,1,"instant",.5),
        ("center_projected",1,1,"joint",.5),("strong_projected",1,1,"joint",1.),
        ("physical_projected",1,0,"joint",.5))
NAMES=tuple(v[0]for v in METHODS)
F=tuple(dict.fromkeys(S+SOURCES+("mx_wocenter.py","mx_wocorrect.py","mx_woservo.py",DIR/"wocenter/summary/done.json")))
REF=request()
def reader(a,source,kind="none",gain=0.,shadow=None):
    stream=copy(source);stream.reset()
    old=a.sensor.step;history=[];bias=0.
    def function(msg):
        nonlocal bias
        j=stream.t
        u=a.ctrl.pi.committed.copy()
        f,signal=old(msg)
        forecast=stream.tick(a.sensor.raw[-1],a.sensor.memory[-1],u).mean(0)
        estimate=forecast[0]if kind=="instant"else forecast[13]-REF[j,1]
        diff=estimate-signal
        local=float(msg["aux"][23]);bias=.8*bias+.2*(estimate-local)
        change=0.
        if j>=29 and gain:
            if kind=="plain":change=gain*(local+max(0.,bias)-signal)
            else:
                assert shadow is not None and len(shadow)==j+1
                change=gain*float(np.clip(diff-shadow[j][0],-.04,.04))
        history.append((diff,change,u))
        return f,float(signal+change)
    a.sensor.step=function
    return history
def run(s,r,i,m,w,t,b,tap,z,H,sensor,gain,method):
    a=controller(s,m,w,geometry=False)
    use=bool(gain and method!="plain")
    shadow=controller(s,m,w,geometry=False)if use else None
    ref=reader(shadow,sensor,method)if use else None
    applied=reader(a,sensor,method,gain,ref)if gain else None
    env=init_world(s,r,i,b,t);logs=[];command=[];obs=[];flags=[];values=[];virtual=[]
    try:
        for k in range(64):
            y=env.sensed(k);obs.append(y)
            if k==0:
                a.start_step(y,s[0]["d"]["m0"],s[3])
                if use:shadow.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:
                probe(a,tap)
                if use:probe(shadow,tap)
            if use:
                packet=y if k<25 else y-H[k-25]
                q=shadow.step(k,packet)[0];virtual.append(q)
            if k==24:intervene(a,wrap(z),np.zeros(2))
            u,_,f,flag=a.step(k,y)
            if use and k<30:np.testing.assert_array_equal(q,u)
            if applied is not None:np.testing.assert_array_equal(u,applied[-1][2])
            command.append(u);flags.append(flag);values.append(f);logs.append(env.advance(k,u))
    finally:env.reset_parameters()
    y,_=report(a,logs,values,flags,command)
    delta=0. if applied is None else max(abs(v[1])for v in applied)
    if use:assert delta<.020000001*2
    return y,np.stack(command),np.stack(obs),np.stack(virtual)if use else None,delta
def inputs(j):
    p=verify(DIR/"wocenter"/label(j//N*N))
    return {k:v[j%N]for k,v in dict(np.load(p/"plans.npz")).items()}
def trial(r,i,d,short=False):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    models={k:Stream(k)for k in ("joint","direct")}
    rows=[];calls=0;gap=0.
    for h,w in enumerate(ws[:1]if short else ws):
        cells=[]
        for t,b in (((0,2),)if short else ((0,2),(0,4),(1,2),(1,4))):
            z=d["z"][h];H=d["H"][h];U=d["U"][h]
            tap=int(d["tap"][h]);blank=z[0]*0.;zero=H[0,0]*0.
            values=[];logs=[];live={}
            baseline=None
            if tap:
                _,X,M,_,_=run(s,r,i,m,w[0],t,b,tap,blank,zero,None,0.,"old")
                baseline=(X,M);calls+=1
            for k,origin,model,method,gain in METHODS:
                command=blank if origin<0 else z[origin]
                obs=zero if origin<0 or model<0 else H[origin,model]
                sensor=models["direct"if method=="direct"else"joint"]
                y,x,q,v,e=run(s,r,i,m,w[0],t,b,0 if origin<0 else tap,command,obs,sensor,gain,method);calls+=1
                if k=="hold":
                    if not tap:baseline=(x,q)
                    held=(y.copy(),x.copy(),q.copy())
                if k=="same":
                    gap=max(gap,abs(held[0]-y).max(),abs(held[1]-x).max(),abs(held[2]-q).max(),e)
                if not gain:live[origin]=x
                np.testing.assert_array_equal(live[origin][:30],x[:30])
                if b==2 and origin>=0:np.testing.assert_array_equal(x[:25],d["cmd"][h])
                u0,h0=baseline if origin>=0 else held[1:]
                target=blank if origin<0 else U[origin,1]
                delta=x[25:]-u0[25:]-target
                observed=q[25:]-h0[25:]-(zero if origin<0 else H[origin,1])
                rms=lambda a:np.sqrt(np.mean(a*a))
                logs.append([e,rms(x-live[origin]),rms(delta),rms(observed[:,:6]),rms(observed[:,6:]),
                     rms(v-u0)if v is not None else 0.])
                values.append(y)
            cells.append(dict(y=np.stack(values),scores=np.array(logs)))
        rows.append(packseq(cells))
    out=packseq(rows)
    assert gap<1.e-9 and np.isfinite(out["y"]).all()and np.isfinite(out["scores"]).all()
    return out,dict(root=r,parent=i,calls=calls,gap=float(gap),taps=int((d["tap"]>0).sum()))
def work(j,out):
    data,q=trial(*PEOPLE[j],inputs(j));np.savez(out/"test.npz",**data);result(q)
def close(out):
    rows=[];tests=[];d=[]
    for r,i in PEOPLE:
        p=dep(tag(r,i));rows.append(json.loads((p/"result.json").read_text()))
        a=np.load(p/"test.npz");d.append(a["y"]);tests.append(a["scores"])
    y=np.stack(d);v=np.stack(tests);I=NAMES.index
    pair=[("primary",k)for k in ("previous","plain","physical","strong","direct","blind","gru","instant","level")]
    pair.extend([("center_projected","projected"),("center_projected","plain_projected"),("strong_projected","projected")])
    res=tables(out,"center",y,NAMES,pair,{"all":list(range(2,len(NAMES)))})
    measures=("max_input_N","live_urad","target_urad","angle_urad","current_mA","shadow_urad")
    metrics=v.mean((1,2))*[1.,1.e6,1.e6,1.e6,1.e3,1.e6]
    a,b=compare(NAMES,metrics,measures,pair)
    export(out/"response.csv",a);export(out/"paired.csv",b);adjust(out,"z3")
    assert not res["task"][:,I("same")].any()
    result(dict(roots=ROOTS,n=len(rows),calls=sum(t["calls"]for t in rows),zero_gap=max(t["gap"]for t in rows),
         probes=sum(v["taps"]for v in rows),methods=len(NAMES),identities=len(rows)*12))
def plan():
    q={}
    for j,(r,i)in enumerate(PEOPLE):
        p=DIR/"wocenter"/label(j//N*N)/"done.json"
        q[tag(r,i)]=Task("mx_wocorrect.py",(j,),files=F+(p,))
    q["summary"]=Task("mx_wocorrect.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),out)
