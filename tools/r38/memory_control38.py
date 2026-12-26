"""M streaming decisions. Carry the same recurrent and physical state across actual requests."""
import sys
import time
import numpy as np
import torch as t
from core38 import D,SRC,DOC,SEEDS,read,load,save,write,signed,sha
import memory_predict38 as pred
from memory_data38 import M,S,LOOP,KINDS,data,assign,paths
import program_control38 as common
from program_control38 import p,laws,swap,risk,score,subset,ORDERS
from memory_observer38 import METHODS,REVISE
import program_replay38 as audit

RULES={"direction":(*pred.MODELS,"hot"),"guard":(*METHODS[:-1],*pred.OLD)}
JOBS=tuple((rule,m)for rule,models in RULES.items()for m in models)
C=M/"control"
LOCK=C/"locked.json"


def source():
    return {**pred.origin(),**common.source(),**signed(__file__,audit.__file__)}


def sign(m):
    weights=({str(s):pred.digest(m,s)for s in SEEDS}if m!="hot"else p.signature("hot",0))
    return dict(weights=weights,source=source(),split=sha(S/"distinct.json"),predict=sha(pred.LOCK),
                heads=sha(risk.ROOT/"fitted.json"),policy=sha(risk.ROOT/"selected.json"))


class Online:
    name="belief"
    grid=p.Snapshot.grid

    def __init__(self,m,model):
        self.net=model
        self.m=m
        self.count=0
        self.hidden=None
        self.corrected=None
        self.proposed=None

    def consume(self,h,check=False):
        assert not any(k in h for k in ("x","z","noise","open","ref","past","program"))
        u,y=pred.tensor(h["cmd"]),pred.tensor(h["packet"])
        n,L=u.shape
        assert (not self.count and L==160)or L==self.count+4
        if self.m=="hot":
            fit={k:x for k,x in h.items()if k.startswith("fit_")}
            self.old=p.Snapshot("hot",self.net,h["cmd"],h["packet"],fit)
        elif self.m in pred.OLD:
            self.old=common.Snapshot(self.m[2:],self.net,h)
        else:
            # Local increments need the preceding command and reading, but hidden state is not replayed.
            x=t.from_numpy(pred.net.base.features(h)[:,self.count:]).cuda()
            logits,worlds,hid,self.hidden=self.net.read(x,y[:,self.count:],4,self.hidden)
            start=0 if self.count else 11
            context=hid[:,start:]
            raw=self.net.drive(context).float()
            gate=raw[...,6:].sigmoid()
            candidate=self.net.center0+self.net.span0*raw[...,:6].tanh()
            a=self.net.device0
            theta=t.cat([a[:6]+gate*(candidate-a[:6]),gate],-1)
            proposal=t.cat([worlds[:,start:],theta[:,:,None].expand(-1,-1,6,-1)],-1)
            lp=logits[:,start:].log_softmax(-1)
            if self.m in REVISE:
                for j in range(proposal.size(1)):
                    block=self.count+4*(j+start)
                    now=proposal[:,j],lp[:,j]
                    if not block==44:
                        base=self.proposed if self.m=="reset"else self.corrected
                        result=self.net.revise(*base,*now,context[:,j],u[:,block-1],
                                         u[:,block:block+4],y[:,block:block+4])
                        self.corrected=result[:2]
                    else:
                        self.corrected=now
                    self.proposed=now
                z,logp=self.corrected
                prob=logp.softmax(1)
            else:
                z=proposal[:,-1]
                prob=logits[:,-1].softmax(-1)
            self.state=self.net.collapse(prob,z[:,:,:24],context[:,-1],z[:,0,24:])
            self.last=u[:,-1]
            self.y=y[:,-1]
            if check:
                full=pred.physical(self.m,self.net,h)[0]
                for b,d in zip(self.state,full,strict=True):
                    t.testing.assert_close(b,d,atol=5.e-4,rtol=2.e-4)
        self.count=L

    def query(self,goal,offset):
        if self.m in (*pred.OLD,"hot"):
            return self.old.query(goal,offset)
        coeff=laws.config((laws.CONTINUE,)*offset.size(1),goal.device)
        weights,path=self.net.control(*self.state,self.last,self.y,goal,offset,coeff)
        return path,weights


def choose(device,rule,heads,goal,active,check=False):
    grid="native"if rule=="guard"else "sample"
    panel=p.features(device,goal,active,1,"mean_dir",grid,check)
    riskval=common.chance(panel,heads)if rule=="guard"else t.zeros_like(panel[1][:,:,0])
    plan,info,delta=p.decision(panel,allow=riskval<=.15)
    prob=riskval.cpu().numpy()
    valid=(delta[:,:,1:]<=p.sim.EPS).all(2)&(delta[:,:,0]>.01)&(prob<=.15)
    valid[:,0]=True
    np.testing.assert_array_equal(valid.sum(1)-1,info[:,1])
    np.testing.assert_array_equal(plan[:,0],active[:,0])
    if check and rule=="guard":
        a,b,_=swap.filter_mean(panel,goal.shape[1],heads)
        np.testing.assert_array_equal(a,plan)
        np.testing.assert_array_equal(b,info)
    return plan,info,valid,prob,delta


@t.inference_mode()
def episode(m,model,rule,heads,v,h,kind,check=False):
    state=score.start(v,h)
    history=common.legal(v)
    device=Online(m,model)
    plan=np.zeros((len(v["cmd"]),20),"f")
    trace,decisions,plans,allowed,risks,forecasts=[],[],[],[],[],[]
    for tick,end in zip(ORDERS,(4,8,12,20),strict=True):
        device.consume(history,check)
        assert device.count==160+tick
        active=plan[:,tick:].copy()
        a,info,ok,pr,delta=choose(device,rule,heads,v["ref"][:,tick:20],active,check)
        plan[:,tick:]=a
        plans.append(plan.copy())
        decisions.append(info)
        allowed.append(ok)
        risks.append(pr)
        forecasts.append(delta)
        x,obs,state=score.execute(kind,v,h,laws.CONTINUE,plan[:,tick:end],tick,state)
        history=common.advance(history,x,obs)
        trace.append(x)
    return dict(trace=np.concatenate(trace,1),plans=np.stack(plans,1),decision=np.stack(decisions,1),
                allowed=np.stack(allowed,1),risk=np.stack(risks,1),forecast=np.stack(forecasts,1))


def run_group(rule,m,nets,heads,tag,kind,v,h):
    which=assign(tag)
    index=[(0,np.arange(len(which)))]if m=="hot"else [(s,np.flatnonzero(which==s))for s in SEEDS]
    assert len(which)==1024 and np.isin(which,SEEDS).all() and np.array_equal(which[::2],which[1::2])
    result={}
    for s,idx in index:
        row=episode(m,nets[s],rule,heads,subset(v,idx),subset(h,idx),kind)
        for k,b in row.items():
            if k not in result:
                result[k]=np.empty((len(which),*b.shape[1:]),b.dtype)
            result[k][idx]=b
    if tag=="mm_loop_late":
        event=h["z"][1::2,16]-160
        visible=np.arange(20)[None]<=event[:,None]
        np.testing.assert_array_equal(result["trace"][::2,:,0][visible],result["trace"][1::2,:,0][visible])
        np.testing.assert_array_equal(result["decision"][::2,0,0],result["decision"][1::2,0,0])
    return result


def path(rule,m,tag,kind):
    return C/f"{rule}_{m}_{tag}_{kind}.npz"


def stamp(rule,m):
    return C/f"{rule}_{m}.json"


def pilot():
    pred.setup()
    heads=swap.gate()
    v,h=common.pilot_case()
    x,y=audit.baseline("standard",v,h)
    signatures=[]
    for rule,m in JOBS:
        t.manual_seed(6101)
        if m in pred.OLD:
            net=pred.load_model(m,6101)
        elif m=="hot":
            net=p.make("hot",0)
        else:
            net=pred.net.Observer(m).cuda().eval()
        a=episode(m,net,rule,heads,v,h,"standard",True)
        for k,b in a.items():
            np.testing.assert_array_equal(b[::2],b[1::2])
        if m in pred.OLD:
            b=common.episode(m[2:],net,rule,heads,v,h,"standard",True)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])
        ledger=audit.ledger("standard",v,h,a,x,y)
        np.testing.assert_allclose(ledger["total"],ledger["marginal"].sum(1),atol=1.e-10,rtol=0.)
        signatures.append(dict(rule=rule,model=m,arms=len(x),requests=4*len(x)))
        print(m,rule,"ok",flush=True)
    write(S/"control_pilot.json",dict(source=source(),jobs=signatures))


def run(rule,m):
    assert (rule,m) in JOBS and read(S/"control_pilot.json")["source"]==source()
    pred.setup()
    heads=swap.gate()
    before=sign(m)
    nets={0:p.make("hot",0)}if m=="hot"else {s:pred.load_model(m,s)for s in SEEDS}
    records={}
    for tag in LOOP:
        v,h=data(tag),data(tag,True)
        for j,kind in enumerate(KINDS):
            a=path(rule,m,tag,kind)
            b=a.with_suffix(".json")
            if not b.exists():
                tik=time.monotonic()
                out=run_group(rule,m,nets,heads,tag,kind,pred.profile(v,j),pred.profile(h,j))
                save(a,**out)
                write(b,dict(version=before,passage=sha(a),data=sha(paths(tag)[2]),seconds=time.monotonic()-tik))
            r=read(b)
            assert r["version"]==before and r["passage"]==sha(a) and r["data"]==sha(paths(tag)[2])
            records[b.name]=sha(b)
            print(rule,m,tag,kind,round(r["seconds"],2),flush=True)
    assert sign(m)==before and len(records)==16
    write(stamp(rule,m),dict(source=before,files=records))


def lock():
    inventory={}
    for rule,m in JOBS:
        r=stamp(rule,m)
        record=read(r)
        assert record["source"]==sign(m)
        for tag in LOOP:
            for kind in KINDS:
                f=path(rule,m,tag,kind)
                p=f.with_suffix(".json")
                assert record["files"][p.name]==sha(p)
                assert read(p)["passage"]==sha(f)and read(p)["version"]==record["source"]
        inventory[r.name]=sha(r)
    assert len(inventory)==16
    write(LOCK,dict(files=inventory,parents=2048,arms=262144,requests=1048576,source=source()))
    print("sealed",len(inventory),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="lock":
        lock()
    else:
        run(*sys.argv[1:])
