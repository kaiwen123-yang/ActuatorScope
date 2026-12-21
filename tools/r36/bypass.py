"""Keep the old causal history route. Separate motion, current-increment and order information."""
import pilot, longrun as lr, roll
from evidence import CI
from common import *
import torch as th
import sys
from itertools import product
ROOT=RUN/"dr/d4"
ROOT.mkdir(parents=True,exist_ok=True)
MODES=("raw_add","motion","current","dual","reverse")
def center(x):
    d=x-x.mean(-1,keepdim=True)
    return d/(.1+d.abs().sum(-1,keepdim=True))

def coefficients(x,s,mode):
    # x is normalized *using training data only*. s is the unscaled motion evidence.
    base=th.full_like(s,1./s.shape[-1])
    if mode=="raw_add":return base+s
    im=center(x[...,4].tanh())
    q=center(s)
    if mode=="motion":return base+q
    if mode=="current":return base+im
    res=.5*(q+im)
    if mode=="reverse":res=res.flip(-1)
    return base+res

class Shared(pilot.Shared):
    def forward(self,x,u,s):
        n,d,t,_=x.shape
        h=self.layers(self.inp(x.flatten(0,1))+self.tpos).view(n,d,t,pilot.WIDTH)
        mem=(h*coefficients(x,s,self.variant).unsqueeze(-1)).sum(2)
        return self.act(th.cat([h[:,:,-1]+self.write(mem),u],-1))

def meta():
    return {**lr.signature(),"dual":sha(Path(__file__))}
def source(kind,seed,arm,sets,smoke):
    f=ROOT/f"src_{kind}_{seed}_{arm}.pt"
    names={"T5":["P","S"],"T6":["P","S","K"],"base":["S","P"]}[arm]
    cfg=dict(code=meta(),kind=kind,seed=seed,arm=arm,sources={k:sha(DATA/(k+".npz")) for k in names})
    if f.is_file() and not smoke:
        c=th.load(f,map_location="cpu",weights_only=True)
        check(c["cfg"]==cfg,"source stale")
        return c["net"]
    pilot.seed_all(seed)
    net=Shared(kind).cuda()
    if arm=="base":
        seq=["S" if j%2 else "P" for j in range(pilot.INIT)]
    else:
        check(arm=="T5" or smoke or (ROOT/f"src_{kind}_{seed}_base.pt").exists(),"need common ancestor")
        net.load_state_dict(source(kind,seed,"base",sets,smoke))
        seq=["S" if j%2 else ("P" if arm=="T5" else "K") for j in range(pilot.ADD)]
    pilot.seed_all(seed+100);head=pilot.Head(1).cuda()
    pilot.fit(net,head,sets,seq[:2] if smoke else seq,64 if smoke else pilot.SRC_BATCH,seed+200)
    st=pilot.cpu_state(net)
    if not smoke:
        tmp=f.with_suffix(".part")
        th.save(dict(net=st,cfg=cfg),tmp);tmp.replace(f)
    return st

def run(seed,arm,smoke=False):
    verify();th.set_num_threads(1);th.cuda.set_per_process_memory_fraction(.20)
    check(seed in SEEDS and arm in ("T5","T6"),"mode")
    tags=("S","P") if arm=="T5" else ("S","P","K")
    sets={k:(pilot.panel(k)[0],None) for k in tags}
    banks={v:source(v,seed,arm,sets,smoke) for v in (["dual"] if smoke else MODES)}
    del sets
    train=pilot.sample("H_train");test=pilot.sample("H_validation")
    fam=np.load(DATA/"families_train.npz")["family"]
    idx=th.tensor(roll.select(),device="cuda")
    for n in ([1] if smoke else [1,8,2,4]):
        fit,ids=pilot.choose(train[-1],fam,n,seed)
        src,scale,r=pilot.panel("H_train",fit,train)
        val,_,rec=pilot.panel("H_validation",scale,test)
        for kind,state in banks.items():
            f=ROOT/f"target_{kind}_{arm}_{seed}_{n}.pt"
            stamp=dict(n=n,kind=kind,seed=seed,arm=arm,code=meta(),ids=ids.tolist(),
                       source=sha(ROOT/f"src_{kind}_{seed}_{arm}.pt") if not smoke else None,
                       target=[sha(DATA/(p+".npz")) for p in ("H_train","H_validation","families_train")])
            if f.exists() and not smoke:
                check(th.load(f,map_location="cpu",weights_only=True)["cfg"]==stamp,"target stale")
                continue
            pilot.seed_all(seed+301)
            net=Shared(kind).cuda();net.load_state_dict(state);head=pilot.Head(6).cuda()
            loss=pilot.fit(net,head,{"H":(src,fit)},["H"]*(2 if smoke else pilot.ADAPT),32 if smoke else pilot.H_BATCH,seed+401,True)
            check(all(th.equal(t.cpu(),state[k]) for k,t in net.state_dict().items()),"frozen")
            net.eval();head.eval()
            single=pilot.score(net,head,val,scale,rec)
            series=lr.evaluate(net,head,test,idx,scale)
            check(np.isfinite(series).all() and np.isfinite(single).all(),"nonfinite H")
            if not smoke:
                tmp=f.with_suffix(".part")
                th.save(dict(head=pilot.cpu_state(head),cfg=stamp,single=single.tolist(),series=series.tolist()),tmp)
                tmp.replace(f)
            print("OK",kind,seed,arm,n,series[-1].mean(0),flush=True)

def score():
    verify();res={}
    for n in pilot.BUDGETS:
        data={};paired={};one={};ids={}
        for m,a in product(("plain","signed",*MODES),("T5","T6")):
            v=[];first=[]
            for s in SEEDS:
                if m in MODES:
                    ck=th.load(ROOT/f"target_{m}_{a}_{s}_{n}.pt",weights_only=True,map_location="cpu")
                    cfg=ck["cfg"];check(cfg['code']==meta() and cfg["source"]==sha(ROOT/f"src_{m}_{s}_{a}.pt"),"target")
                    sid=cfg["ids"];v.append(ck['series']);first.append(ck["single"])
                    arch=th.load(ROOT/f"src_{m}_{s}_{a}.pt",weights_only=True,map_location="cpu")["cfg"]
                    check(("K" in arch["sources"])==(a=="T6"),"leak")
                else:
                    f=RUN/"models"/f"H_{m}_{s}_{a}_{n}.pt"
                    ck=th.load(f,map_location="cpu",weights_only=True);sid=ck["sig"]["ids"];first.append(ck["scores"])
                    x=np.load(DATA/f"roll_{m}_{s}_{a}_{n}.npz")
                    check(x["model"].item()==sha(f),"old model")
                    v.append(x["errors"])
                check(ids.setdefault(s,sid)==sid,"paired H")
            z=np.asarray(v)*[1,1000,1000,1000]
            check(z.shape==(3,4,12,4) and np.isfinite(z).all(),"shape")
            data[m+"_"+a]=z[:,-1];one[m+"_"+a]=(np.array(first)*[1,1000,1000]).mean((0,1)).tolist()
        for m in (*MODES,"plain","signed"):
            paired[m+"_source"]=CI(data[m+"_T5"]-data[m+"_T6"])
        for a in ("T5","T6"):
            for m,b in (("dual","plain"),("dual","signed"),("dual","motion"),("dual","current"),("dual","reverse"),
                        ("motion","plain"),("raw_add","signed"),("current","plain")):
                paired[m+"_over_"+b+"_"+a]=CI(data[b+"_"+a]-data[m+"_"+a])
        res[str(n*12)]=dict(means={k:w.mean((0,1)).tolist() for k,w in data.items()},single=one,paired=paired)
    report("d4",results=res,new_targets=120,full_steps=16,files=12,units=["q_mrad","current_mA","peak_mA","under_mA"])
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]),sys.argv[2],"smoke" in sys.argv)
