"""One synchronized GPU call for all unchanged actuator candidates on a single input history."""
from base39 import *
import torch as t
import captured39 as previous
from captured39 import api,test,pred,host,d,train,routing,R
from jobs39 import job,run

CHECK=R/"pinned_pilot.json"
FINAL=R/"pinned_summary.json"
STATIC=[Path(q.__file__)for q in (previous,api,test,host,pred,d,routing,train)]


def source():
    return {**previous.source(),**signed(__file__,*STATIC)}


class Pinned(previous.Expansion):
    """One object per sequential stream. Host outputs are copied before the input slot is reused."""
    @t.inference_mode()
    def __init__(self,model):
        self.actor=model.actor
        self.offsets=model.offsets
        self.commands=model.commands
        self.gpu=[q.clone()for q in model.gpu]
        self.start=[q.cpu().pin_memory()for q in self.gpu]
        self.output={k:t.empty(v.shape,dtype=v.dtype,pin_memory=True)for k,v in model.fields.items()}
        self.stream=t.cuda.Stream()
        t.cuda.synchronize()
        self.graph=t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph,stream=self.stream):
            for to,src in zip(self.gpu,self.start,strict=True):
                to.copy_(src,non_blocking=True)
            self.captured=self.run()
            for k,out in self.output.items():
                out.copy_(self.captured[k],non_blocking=True)
        self.graph.replay()
        t.cuda.synchronize()

    @t.inference_mode()
    def __call__(self,bundle,x,options):
        for a,b in zip(self.start,self.inputs(bundle,x,options),strict=True):
            a.copy_(b)
        self.graph.replay()
        t.cuda.current_stream().synchronize()
        out={k:q.numpy().copy()for k,q in self.output.items()}
        out["current"]=x[0].numpy()
        return out


def provision(s):
    bundle=previous.build(s)
    baseline=bundle.graph
    compute=Pinned(baseline)
    return bundle,(baseline,compute)


def pair(v,c,labels,i,nets,order):
    s=int(labels[i])
    b,engines=nets[s]
    trials={}
    for place in order:
        stream=test.history(b,v,c,i)
        b.graph=engines[place]
        t0=test.clock()
        result=previous.dispatch(stream,v,i)
        dt=test.clock()-t0
        trials[place]=(stream,result,dt)
    a,b=trials[0][0],trials[1][0]
    for k in a.physical:
        np.testing.assert_array_equal(a.physical[k],b.physical[k],err_msg=k)
    np.testing.assert_array_equal(a.price,b.price)
    for k in a.plan:
        np.testing.assert_array_equal(a.plan[k],b.plan[k])
    assert a.route==b.route
    return a.route,trials[0][2],trials[1][2]


def pilot():
    models={6101:provision(6101)}
    k=d.PILOT
    v=d.get(k)
    c=d.calibrated(k)
    rows=[]
    for j,i in enumerate((0,1,0,2,3,2,0)):
        p,a,b=pair(v,c,np.full(64,6101),i,models,(j%2,1-j%2))
        rows.append(dict(row=i,prefix=p,prior=a,pinned=b))
    print(rows,flush=True)
    write(CHECK,dict(source=source(),cases=rows,identical=True))


def check():
    bundles={s:provision(s)for s in SEEDS}
    seed=np.random.default_rng(393811)
    rows=[]
    for s in SEEDS:
        pair(d.get(d.PILOT),d.calibrated(d.PILOT),np.full(64,s),1,bundles,[1,0])
    for k in d.TEST:
        v=d.get(k)
        cal=d.calibrated(k)
        ids=d.u.assign(k)[::2]
        choices=routing.before(k)["arrival"]["choice"]
        cases=np.union1d(np.arange(test.WIDTH),np.flatnonzero(choices[:,0]!=choices[:,1]))
        order=seed.permutation(len(cases))%2
        for i,flag in zip(cases,order,strict=True):
            route,a,b=pair(v,cal,ids,i,bundles,[flag,1-flag])
            rows.append(dict(group=k,driver=d.KINDS[k],parent=int(i),primary=int(i<test.WIDTH),
                 seed=ids[i],pinned_first=int(flag),route=route,batch=choices[i,0],
                 difference=int(route!=choices[i,0]),previous_ms=a,pinned_ms=b,
                 previous_late=int(a>20.),pinned_late=int(b>20.)))
        print(k,len(cases),flush=True)
    assert len(rows)==298
    summary=[]
    for stage in ("primary","all","pinned_first","previous_first"):
        v=[a for a in rows if stage=="all"or a["primary"] and (stage=="primary"or
                    (stage=="pinned_first")==bool(a["pinned_first"]))]
        for method in ("previous","pinned"):
            x=np.asarray([q[method+"_ms"]for q in v])
            y=np.asarray([q["previous_ms"]-q["pinned_ms"]for q in v])
            summary.append(dict(panel=stage,mode=method,samples=len(v),p50=np.median(x),
                     p95=np.quantile(x,.95),p99=np.quantile(x,.99),maximum=x.max(),late=int((x>20.).sum()),
                     median_saved=np.median(y),improved=int((y>0.).sum())))
    export(R/"pinned_trace.csv",rows)
    export(R/"pinned_timing.csv",summary)
    write(FINAL,dict(source=source(),test=sha(CHECK),reference=sha(previous.LOCK),
                same=298,against_batch=sum(v["difference"]for v in rows),times=summary[:2]))
    print(summary[:2],flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="pilot":
        pilot()
    elif cmd=="run":
        check()
    else:
        assert cmd=="queue"and read(CHECK)["source"]==source()
        tasks=[job("matched",["pinned39.py","run"],[FINAL,R/"pinned_trace.csv",R/"pinned_timing.csv"],
            sources=STATIC,pool="gpu",inputs=[previous.LOCK,CHECK])]
        run("pinned",tasks,dict(cpu=1,gpu=1),reserve=15500,check="--check"in sys.argv)
