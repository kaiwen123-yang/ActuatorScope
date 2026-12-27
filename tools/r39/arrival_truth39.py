"""Controller-independent simulation of the 17 feedback continuations after each decision lock."""
from base39 import *
import arrival_predict39 as pr
import branch_truth39 as prior
from arrival_predict39 import d,ROOT,STAGES,MATRIX,PILOT
from arrival_data39 import KEY,CUTS,K,PHASE,CASE,ROLE
from branch_truth39 import sim,audit,menu,actual
from jobs39 import job,run

LABEL=ROOT/"label"
CTRL=ROOT/"control"
for folder in ("input","scores","network","plan","report","check"):
    (CTRL/folder).mkdir(exist_ok=True,parents=True)
R=CTRL/"report"
STATIC=[Path(m.__file__) for m in (pr,d,prior,sim,audit)]


def source():
    return {**pr.source(),**prior.source(),**signed(__file__,*STATIC)}


def permit(stage):
    assert stage in STAGES
    return pr.seal(stage)if stage=="fit"else CTRL/"plan"/(stage+"_actions.json")


def conditions(stage):
    return dict(predictions=sha(pr.seal(stage)),decisions=sha(permit(stage)),stage=stage)


def files(tag):
    return LABEL/(tag+".npz"),LABEL/(tag+".json")


def seal(stage):
    return LABEL/(stage+"_sealed.json")


def perform(tag):
    stage=ROLE[tag]
    pilots=tag==PILOT
    if pilots:
        permission=dict(pilot=sha(pr.PILOTFILE))
    else:
        permission=conditions(stage)
        manifest=read(pr.seal(stage))
        assert len(manifest["proofs"])==len(pr.OPTIONS)*len(MATRIX[stage])
        assert manifest["source"]==pr.source()
        if stage!="fit":
            action=read(permit(stage))
            assert action["stage"]==stage and action["predictions"]==permission["predictions"]
            assert set(action["signed"])==set(MATRIX[stage])
            assert sha(CTRL/"plan"/(tag+".json"))==action["signed"][tag]
    v=d.get(tag)
    h=d.get(tag,True)
    k=KEY[tag]
    plan=menu()
    ref=v["ref"].astype("d")
    zero=h["extra"]==0.
    rows=[]
    details=[]
    for j,(arm,tick)in enumerate(CUTS):
        state=h["state"][:,arm,int(tick==168)]
        latest=v["packet"][:,arm,tick-1]
        last=v["cmd"][:,arm,tick-1]
        before=h["past"][:,arm,:tick]
        args=K[k],h["params"],tick,state,last,latest,ref,h["noise"],plan
        tape=actual(*args)
        np.testing.assert_array_equal(tape[::2][zero],tape[1::2][zero])
        price=sim.costs(tape,ref,before)
        worst=max(float(abs(price[:,i]-audit.recompute(tape[:,i],before,ref)).max())for i in range(17))
        assert worst<1.e-9
        same=(v["packet"][::2,arm,:tick]==v["packet"][1::2,arm,:tick]).all((1,2))
        assert same[zero].all()
        shift=sim.effects(price)
        sent=(abs(tape[...,0]-tape[:,:1,:,0])>sim.EPS).any(-1)
        equal=(tape[...,0]==tape[:,:1,:,0]).all(-1)
        assert not (abs(shift[equal])>1.e-7).any()
        value=np.where((shift[...,1:]<=sim.EPS).all(-1),shift[...,0],0.)
        optimal=.5*(value[::2].max(1)+value[1::2].max(1))
        shared=.5*(value[::2]+value[1::2]).max(1)
        assert (optimal+1.e-11>=shared).all()
        rows.append(dict(orders=sent,cost=price,physical=tape[...,4:7].astype("f"),
                    equal=same,upper=optimal,shared=shared,angle=state[:,2]))
        info=dict(phase=PHASE[j],same=int(same.sum()),repeated=worst)
        if pilots:
            other=actual(*args,sub=8)
            price0=sim.costs(other,ref,before)
            alt=sim.effects(price0)
            worth=np.where((alt[...,1:]<=sim.EPS).all(-1),alt[...,0],0.)
            info.update(best_changed=int((value.argmax(1)!=worth.argmax(1)).sum()),
                 max_gain_change=float(abs(value-worth).max()))
        details.append(info)
    if not pilots:
        assert permission==conditions(stage)
    f,r=files(tag)
    save(f,**{q:np.stack([a[q]for a in rows])for q in rows[0]})
    write(r,dict(tag=tag,source=source(),inputs=sha(d.files(tag)[-1]),authority=permission,
                 data=sha(f),records=details,rollouts=len(ref)*3*17))
    print(tag,len(ref)*3*17,details,flush=True)


def verify(tag):
    f,r=files(tag)
    a=read(r)
    assert a["source"]==source()and a["inputs"]==sha(d.files(tag)[-1])and a["data"]==sha(f)
    if tag!=PILOT:
        assert a["authority"]==conditions(ROLE[tag])
    return a


def bind(stage):
    proofs={}
    episodes=0
    gap=0.
    for tag in MATRIX[stage]:
        a=verify(tag)
        proofs[tag]=sha(files(tag)[1])
        episodes+=a["rollouts"]
        gap=max(gap,max(p["repeated"] for p in a["records"]))
    write(seal(stage),dict(phase=stage,source=source(),authority=conditions(stage),files=proofs,
                           trajectories=episodes,delta=gap))
    print(stage,len(proofs),episodes,gap,flush=True)


def get(tag):
    if tag!=PILOT:
        assert read(seal(ROLE[tag]))["files"][tag]==sha(files(tag)[1])
    verify(tag)
    return load(files(tag)[0])


def graph(stage,dry=False):
    tags=MATRIX[stage]
    inputs=[]if dry else list(dict.fromkeys([permit(stage),pr.seal(stage),d.SPLIT]))
    for tag in tags:
        yield job(tag,["arrival_truth39.py","simulate",tag],files(tag),sources=STATIC,
                  inputs=inputs+([]if dry else [d.files(tag)[-1]]))
    yield job("lock",["arrival_truth39.py","seal",stage],[seal(stage)],deps=tags,sources=STATIC,inputs=inputs)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        stage=sys.argv[2]
        run("arrivallabel"+stage,graph(stage),dict(cpu=6,gpu=1),check="--check"in sys.argv)
    elif cmd=="test":
        for stage in STAGES:
            g=dict(graph(stage,True))
            assert len(g)==1+len(MATRIX[stage])
            print(stage,len(g),flush=True)
        perform(PILOT)
    elif cmd=="simulate":
        perform(sys.argv[2])
    else:
        assert cmd=="seal"
        bind(sys.argv[2])
