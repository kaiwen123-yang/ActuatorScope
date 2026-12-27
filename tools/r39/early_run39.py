"""Independent repetitions of four complete policies. Any routing decision must predate these rollouts."""
from base39 import *
import early_data39 as d
import early_gate39 as gate
import early_features39 as first
import delayed_run39 as base
from early_data39 import D,TRAIN,PILOT,CHOOSE,REVIEW,TEST,SPEC
from early_gate39 import MODES,SCHEDULE
from delayed_run39 import profile,fc,core,sim

PLAN=D/"locks/proposals.json"
SELECTION=D/"locks/selected.json"
CHECK=D/"locks/review.json"
FINAL=D/"locks/outcomes.json"
CODES=(("budget",8,30),("refresh",0,30),("refresh",0,150),("review",0,400))
assert SCHEDULE==("selected","strict03","strict15","review40")
POLICIES=(*MODES,*SCHEDULE)


def source():
    return {**gate.source(),**signed(__file__,base.__file__)}


def save_plan():
    docs={}
    for tag in d.ALL:
        x=gate.get(tag)
        assert x["selected"].shape==(5,8,len(d.programs(tag)),2*SPEC[tag][1])
        docs[tag]=sha(gate.predictions(tag)[1])
    write(PLAN,dict(source=source(),root=sha(d.SPLIT),predictor=sha(gate.GATE),options=docs))
    print(len(docs),"precommitted",flush=True)


def files(tag):
    return [D/"actual"/(tag+suffix)for suffix in (".npz",".json")]


def stage(tag):
    record=dict(choices=sha(PLAN))
    if tag in REVIEW or tag in TEST:
        record.update(selected=sha(SELECTION))
    if tag in TEST:
        record.update(review=sha(CHECK))
    return record


def selected(tag,index):
    assert tag in d.ALL
    sign=read(PLAN)
    assert sign["options"][tag]==sha(gate.predictions(tag)[1])and sign["predictor"]==sha(gate.GATE)
    x=gate.get(tag)["selected"]
    k,n=x.shape[-2:]
    if index=="all":
        return np.concatenate([np.zeros((1,k,n),dtype=int),x.reshape(-1,k,n)])
    special=read(SELECTION)
    assert special["proposals"]==sha(PLAN)
    rows=[]
    for j,m in enumerate(MODES):
        q=special["selectors"][m]
        if q["tier"]<0:
            rows.append(np.zeros((k,n),dtype=int))
        else:
            rows.append(x[j,q["tier"]])
    for j in range(4):
        rows.append(np.full((k,n),j,dtype=int))
    return np.stack(rows)


def combine(array,decision):
    # array is policy, program, arm, ... ; decision is program, arm.
    assert decision.shape==array.shape[1:3]
    return array[decision,np.arange(decision.shape[0])[:,None],np.arange(decision.shape[1])[None]]


def compute(tag):
    fc.setup()
    gate0=stage(tag)
    order=selected(tag,"all"if tag in CHOOSE or tag==PILOT else "frozen")
    f,r=files(tag)
    v0,h0=d.get(tag),d.get(tag,True)
    obs=first.get(tag)
    fixed={s:core.fetch("joint",s) for s in SEEDS}
    outputs=[]
    for i,k in enumerate(d.programs(tag)):
        v,h=profile(v0,i),profile(h0,i)
        methods=[]
        for j,cfg in enumerate(CODES):
            run=base.run_one("joint",fixed,cfg,False,tag,k,v,h)
            x=base.score(k,v,h,run)
            required=np.zeros(len(x["choice"]),int)if j==0 else obs["picks"][i,:,j-1]
            np.testing.assert_array_equal(x["choice"][:,0],required)
            if j:
                np.testing.assert_array_equal(x["base"],methods[0]["base"])
            methods.append(x)
        outputs.append({t:np.stack([item[t]for item in methods])for t in methods[0]})
        print(tag,k,flush=True)
    y={key:np.stack([a[key]for a in outputs],1)for key in outputs[0]}
    # Check one routed plan (all pilot choices) with an independent closed-loop replay.
    upper=len(order)if tag==PILOT else 1
    gap=0.
    for j,decision in enumerate(order[:upper]):
        plan=combine(y["plan"],decision)
        cmd=combine(y["command"],decision)
        effect=combine(y["change"],decision)
        for i,k in enumerate(d.programs(tag)):
            v,h=profile(v0,i),profile(h0,i)
            test=base.replay.replay(k,v,h,plan[i,:,None])[:,0]
            np.testing.assert_array_equal(test[...,0],cmd[i])
            c=base.prior.audit.recompute(test,h["past"],v["ref"].astype("d"))
            delta=c-y["base"][0,i]
            delta[:,0]*=-1.
            gap=max(gap,float(abs(delta-effect[i]).max()))
    assert gap<1.e-9
    assert stage(tag)==gate0
    save(f,**y)
    write(r,dict(spec=SPEC[tag],source=source(),receipt=gate0,file=sha(f),maximum=gap,
          schedules=SCHEDULE,routed_replay=upper,rollouts=int(np.prod(y["change"].shape[:-1]))))
    print("signed",tag,gap,flush=True)


def get(tag):
    f,r=files(tag)
    x=read(r)
    assert x["receipt"]==stage(tag)and x["file"]==sha(f)and x["source"]==source()
    return load(f)


if __name__=="__main__":
    if sys.argv[1]=="lock":
        save_plan()
    else:
        compute(sys.argv[1])
