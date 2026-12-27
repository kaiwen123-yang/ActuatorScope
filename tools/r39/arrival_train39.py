"""Fixed-clock ablations. Preserve the Z training parents, paired minibatches, objective and budget."""
from base39 import *
import time
import io
import torch as t
import branch_train39 as prev
import branch_queue39 as oldqueue
import arrival39 as model
from arrival39 import ROOT,R,MODES
from branch_train39 import TRAIN,VALID,BATCH,STEPS,EPOCHS,FIELDS
from latent_train38 import save_torch
from jobs39 import job,run

PILOTS=ROOT/"pilot/locked.json"
LOCK=ROOT/"model/locked.json"
BOUND=OUT/"state/arrivalcheck.report.json"
STATIC=[*oldqueue.STATIC,Path(__file__),Path(model.__file__),Path(model.split.__file__)]


def source():
    return {**prev.source(),**model.source(),**signed(*STATIC)}


def pilotfile(m):
    return ROOT/"pilot"/(m+".json")


def spec(m,s):
    return dict(mode=m,seed=s,history=prev.spec("inside",s),timing=sha(BOUND),pilot=sha(pilotfile(m)))


def create(m,s):
    t.set_num_threads(1)
    t.manual_seed(s)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.135)
    network=model.Branch(m).cuda()
    opt=t.optim.AdamW(network.parameters(),lr=.001,weight_decay=.003,fused=True)
    actions=t.tensor(prev.labels.menu(),dtype=t.float32,device="cuda")
    return network,opt,actions


def pilot(m):
    net,opt,actions=create(m,6101)
    x=prev.dataset([TRAIN[0]],6101)
    i,a=prev.old.draw(6101,0,len(x[0])//6)
    batch=prev.table_batch(x,actions,i[:BATCH*6],a[:BATCH*6])
    init=hashlib.sha256(b"".join(q.detach().cpu().numpy().tobytes()for q in net.parameters())).hexdigest()
    assert init==read(prev.pilotfile("inside"))["initial"]
    pairs=prev.check(net,batch)
    x=prev.Graph(net,batch,True)
    tic=time.monotonic()
    for j in range(8):
        if j==2:
            state=io.BytesIO()
            t.save([net.state_dict(),opt.state_dict()],state)
        result=x.apply(batch,opt,j)
        assert result[-1]>0. and t.isfinite(result).all()
        if j==2:
            check=[v.detach().clone()for v in net.parameters()]
            state.seek(0)
            weight,optim=t.load(state,weights_only=True,map_location="cpu")
            net.load_state_dict(weight)
            opt.load_state_dict(optim)
            replay=x.apply(batch,opt,j)
            t.testing.assert_close(replay,result,rtol=.001,atol=1.e-5)
            gap=max(float(abs(v-w.detach()).max())for v,w in zip(check,net.parameters(),strict=True))
            assert gap<1.e-5
    latter=prev.check(net,batch)
    assert pairs[1]==latter[1]>0
    write(pilotfile(m),dict(source=source(),initial=init,mode=m,seed=6101,updates=8,
          perturbed=latter[0],shared=latter[1],checks=x.checks,resume=gap,used=x.active,
          parameters=sum(q.numel()for q in net.parameters()),memory=round(t.cuda.max_memory_reserved()/2**20),
          seconds=time.monotonic()-tic))
    print(m,x.active,x.checks,gap,flush=True)


def compare():
    records=[]
    for m in MODES:
        q=read(pilotfile(m))
        assert q.pop("source")==source()
        assert q["mode"]==m and q["resume"]<1.e-5 and q["updates"]==8
        check=q.pop("checks")
        records.append(dict(**q,gradient=check[0],statistics=check[1],repeat=check[2]))
    assert len(set(v["initial"]for v in records))==1
    export(R/"arrival_pilots.csv",records)
    write(PILOTS,dict(stamps={m:sha(pilotfile(m))for m in MODES},source=source(),
         table=sha(R/"arrival_pilots.csv"),pilot=sha(BOUND)))
    print(len(records),max(r["memory"]for r in records),flush=True)


def training(m,s):
    assert read(PILOTS)["stamps"][m]==sha(pilotfile(m))
    net,opt,actions=create(m,s)
    ver=source()
    params=spec(m,s)
    out,ck,receipt=model.files(m,s)
    if receipt.exists():
        q=read(receipt)
        assert q["source"]==ver and q["spec"]==params and q["weight"]==sha(out)and q["resume"]==sha(ck)
        return
    rows=[]
    if ck.exists():
        saved=t.load(ck,map_location="cpu",weights_only=True)
        assert saved["spec"]==params and saved["source"]==ver
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        rows=saved["curve"]
        del saved
    if len(rows)<EPOCHS:
        dev=prev.dataset(VALID,s)
        corpus=prev.dataset(TRAIN,s)
        take=prev.old.draw(s,len(rows))
        graph=prev.Graph(net,prev.table_batch(corpus,actions,take[0][:BATCH*6],take[1][:BATCH*6]))
        t.cuda.synchronize()
        tic=time.monotonic()
        elapsed=rows[-1]["seconds"]if rows else 0.
        for epoch in range(len(rows),EPOCHS):
            ids,choices=prev.old.draw(s,epoch)
            meter=[]
            for j,(ix,q) in enumerate(zip(ids.split(BATCH*6),choices.split(BATCH*6),strict=True)):
                record=prev.table_batch(corpus,actions,ix,q)
                meter.append(graph.apply(record,opt,epoch*STEPS+j))
            total=t.stack(meter)
            assert total.shape==(STEPS,len(FIELDS)+1)and t.isfinite(total).all()and total[:,-1].min()>0.
            result=prev.monitor(net,dev,actions)
            order=digest(ids.cpu().numpy())+"."+digest(choices.cpu().numpy())
            rows.append(dict(epoch=epoch+1,train=total.mean(0).tolist(),valid=result,samples=order,
                    seconds=elapsed+time.monotonic()-tic))
            save_torch(ck,dict(spec=params,source=ver,model=net.state_dict(),opt=opt.state_dict(),curve=rows))
            print(m,s,epoch+1,round(result[0],5),round(result[5],5),round(result[6],6),
                  round(t.cuda.max_memory_reserved()/2**20),round(rows[-1]["seconds"],2),flush=True)
    assert ver==source()and params==spec(m,s)
    save_torch(out,net.state_dict())
    write(receipt,dict(source=ver,spec=params,weight=sha(out),resume=sha(ck),curve=rows,
         memory=round(t.cuda.max_memory_reserved()/2**20),updates=STEPS*EPOCHS))


def freeze():
    metrics=[]
    stamps={}
    for s in SEEDS:
        schedules=[]
        for m in MODES:
            f,ck,r=model.files(m,s)
            q=read(r)
            assert q["weight"]==sha(f)and q["resume"]==sha(ck) and q["source"]==source()
            assert q["spec"]==spec(m,s) and q["updates"]==STEPS*EPOCHS
            w=t.load(f,map_location="cpu",weights_only=True)
            a=t.load(ck,map_location="cpu",weights_only=True)
            assert a["curve"]==q["curve"] and len(a["curve"])==EPOCHS
            assert all(t.equal(v,a["model"][k])for k,v in w.items())
            assert {int(v["step"])for v in a["opt"]["state"].values()}=={STEPS*EPOCHS}
            schedules.append([v["samples"]for v in q["curve"]])
            for j,e in enumerate(q["curve"]):
                assert e["epoch"]==j+1
                metrics.append(dict(mode=m,seed=s,epoch=j+1,train=e["train"][0],seconds=e["seconds"],mib=q["memory"],
                     **dict(zip(FIELDS,e["valid"],strict=True))))
            stamps[f.stem]=sha(r)
        assert all(a==schedules[0]for a in schedules)
    assert len(metrics)==576 and len(stamps)==24
    export(R/"arrival_epochs.csv",metrics)
    write(LOCK,dict(weights=stamps,updates=len(stamps)*STEPS*EPOCHS,source=source(),prior=sha(PILOTS),
              curve=sha(R/"arrival_epochs.csv")))
    print("locked",len(stamps),len(metrics),flush=True)


def pilots():
    sources=[*oldqueue.inputs(),prev.pilotfile("inside"),BOUND,R/"arrival_math.json"]
    for m in MODES:
        yield job(m,["arrival_train39.py","pilot",m],[pilotfile(m)],pool="gpu",sources=STATIC,inputs=sources)
    yield job("review",["arrival_train39.py","compare"],[PILOTS,R/"arrival_pilots.csv"],deps=MODES,sources=STATIC)


def fits():
    names=[]
    for s in SEEDS:
        for m in MODES:
            names.append(f"{m}_{s}")
            yield job(names[-1],["arrival_train39.py","fit",m,s],model.files(m,s),pool="gpu",sources=STATIC,
                 inputs=[*oldqueue.inputs(),pilotfile(m),PILOTS,BOUND,prev.old.f.manifest(s)])
    yield job("freeze",["arrival_train39.py","freeze"],[LOCK,R/"arrival_epochs.csv"],deps=names,sources=STATIC)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="pilots":
        run("arrivalpilot",pilots(),dict(gpu=4,cpu=1),reserve=21500,check="--check"in sys.argv)
    elif action=="train":
        assert read(PILOTS)["source"]==source()
        run("arrivalfit",fits(),dict(gpu=6,cpu=1),reserve=27500,check="--check"in sys.argv)
    elif action=="pilot":
        pilot(sys.argv[2])
    elif action=="fit":
        training(sys.argv[2],int(sys.argv[3]))
    else:
        {"freeze":freeze,"compare":compare}[action]()
