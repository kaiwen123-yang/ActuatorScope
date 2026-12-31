"""Independent development systems. Lock the 19-packet gate, then all post-measurement plans.
The execution stage can only replay a signed plan against the matched plant."""
from mx_zxprice import (PX,DIR,Task,verify,dep,result,collect,models,load_control,weigh,sw_sample,plant,
                        ensemble,TAPS,episode,wrap,blind,prefix,one,export,joint_contact,request)
from zx_joint import (packet,compute,load_B,load_C,Bforecast,Cforecast,cdata,BMOD,CMOD,
                 checked,proposal,plans)
from zk_io import controller,init_world,state
from zr_mask import before
from zk_solve import nominal,old,belief
from zu_search import problem,solve
from mx_qxscore import tables
from mx_zkcontrol import tag,adjust
from zp_move import packseq
import json,sys,os
from pathlib import Path
import numpy as np
ROOTS=(4140031,4140032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
MENU=("hold","physics","physical_only","legacy","zt","peaks","joint","shrink","adapt","tenth","local",
   "winner","gru","no_cross","no_response","no_decision","timing","fixed","prior","plain","intent","intent10","direct")
EXTRA=("wide","nr","blind","pulse_hold","pulse_blind","pulse_read","tracking","information","ABC",
         "ABC_blind","ABC_hold","ABC_gru","ABC_no_cross","ABC_no_decision","ABC_equal")
TAGS=MENU+EXTRA
FIELDS=("aux","q","scale","response","ref","corrected","h","past","base")
XF=PX+("mx_zxtrial.py","mx_zkcontrol.py","mx_qxscore.py",DIR/"zxprice/learn/done.json")
def gate_model():return dict(np.load(verify(DIR/"zxprice/learn")/"price.npz"))
def setup():
    return (load_control(["fuse"]),weigh(),ensemble("joint"),models("tangent"),gate_model(),
          {k:load_B(k)for k in BMOD},{k:load_C(k)for k in CMOD})
def precommit(s,m,w,r,i,gate):
    a=controller(s,m,w,geometry=False);ev=init_world(s,r,i,2);obs=[];cmd=[]
    try:
        for k in range(19):
            y=ev.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            u=a.step(k,y)[0];cmd.append(u.copy())
            if k<18:ev.advance(k,u)
        d=state(a,obs,cmd)
    finally:ev.reset_parameters()
    choice,q=request(d,gate)
    return choice,q,before(d)[0]
def forecast(a,d,nets,reader,forecast_models,policies,all_models=True):
    ctx=compute(packet(a,d,nets),reader)
    x=ctx[-1];b=Bforecast(x,forecast_models["coupled"]);inputs=cdata(x)
    c=Cforecast(inputs,policies["joint"])
    if all_models:
        B={k:(b if k=="coupled"else Bforecast(x,t))for k,t in forecast_models.items()}
        C={k:(c if k=="joint"else Cforecast(inputs if k!="equal"else cdata(x,True),t))for k,t in policies.items()}
        table=plans(ctx,B,C)
        assert tuple(table)==MENU
    else:
        table={"hold":np.zeros((39,6)),"joint":checked(ctx,proposal(ctx,b,c,"strict"),b)}
    return table,{k:x[k]for k in FIELDS}
def policy(s,m,w,r,i,nets,reader,gate,F,C):
    take,pred,h=precommit(s,m,w,r,i,gate)
    guard=int(take[-1]);chosen=[];ctx=[];cmd=[];masked=[];gain=[]
    for j,tap in enumerate(TAPS):
        if not j:
            a,d,prior=nominal(s,m,w,r,i)
            nr=old(a,prior,m)[0]
            oldctx=problem(a,d,nets,reader)
            wide=solve(oldctx,{"G":oldctx[-1]["response"][0]},mode="wide")["z"]
        else:a,d=collect(s,m,w,r,i,tap)
        np.testing.assert_array_equal(h,before(d)[0])
        np.testing.assert_array_equal(take,request(d,gate)[0])
        table,x=forecast(a,d,nets,reader,F,C,j==0 or guard==1)
        chosen.append(table);ctx.append(x);cmd.append(d["cmd"])
        gain.append(belief(d,nets)[0][-1])
        e,t=blind(*prefix(s,m,w,r,i,tap))
        np.testing.assert_array_equal(h,before(t)[0])
        masked.append(one(e,t,nets,reader,F["coupled"],C["joint"]))
    np.testing.assert_array_equal(cmd[0][:20],cmd[1][:20])
    armed=chosen[guard];steps=[0]*len(MENU)
    choices=[(0,wide),(0,nr),(0,masked[0]),(1,chosen[1]["hold"]),(1,masked[1]),(1,chosen[1]["joint"])]
    for flag in take[2:]:
        q=int(flag);choices.append((q,chosen[q]["joint"]))
    choices+=[(guard,masked[guard]),(guard,armed["hold"])]
    choices+=[(guard,armed[k])for k in ("gru","no_cross","no_decision","fixed")]
    steps.extend(q for q,x in choices)
    edits=np.stack([*chosen[0].values(),*[v for q,v in choices]])
    assert edits.shape==(len(TAGS),39,6)
    assert not np.delete(edits,TAGS.index("nr"),axis=0)[:,:5].any()and abs(edits).max()<=.005001
    return dict(move=edits,tap=np.asarray(steps,dtype=int)*2,gate=take,forecast=pred,
            readings=np.stack(cmd),gain=gain,**packseq(ctx))
def lock(r,i,out):
    m,ws,n,reader,gate,F,C=setup()
    s=sw_sample(r,i)
    q=packseq([policy(s,m,w[0],r,i,n,reader,gate,F,C)for w in ws])
    assert all(np.isfinite(v).all()for v in q.values())
    np.savez(out/"legal.npz",**q);result(dict(root=r,i=i,arms=TAGS,triggers=q["gate"].sum(0).tolist()))
def run(r,i,out):
    from jx_episode import latent
    s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh()
    with np.load(dep(tag(r,i))/"legal.npz")as f:mv=f["move"];tap=f["tap"];cmd=f["readings"]
    y=[];calls=0
    for j,v in enumerate(w):
        cells=[]
        for rep in (0,1):
            for sub in (2,4):
                row=[];cache={};first={}
                for k,(u,b)in enumerate(zip(mv[j],tap[j])):
                    key=int(b),u.tobytes()
                    if key not in cache:
                        val=episode(s,m,v[0],r,i,int(b),wrap(u),sub=sub,rep=rep)
                        if sub==2:np.testing.assert_array_equal(val["cmd"][:25],cmd[j,b//2])
                        if b not in first:first[b]=val["cmd"][:30]
                        np.testing.assert_array_equal(val["cmd"][:25],first[b][:25])
                        if TAGS[k]!="nr":np.testing.assert_array_equal(val["cmd"][:30],first[b])
                        cache[key]=val["y"];calls+=1
                    row.append(cache[key])
                cells.append(row)
        y.append(cells)
    assert np.isfinite(y).all()
    np.savez(out/"values.npz",y=y,gain=latent(r,i)[2].mean()-1.)
    result(dict(root=r,i=i,calls=calls))
def evidence(out,y,arms):
    b=y[:,:,:,:1];s=joint_contact(y,b)
    rows=[];cases=[]
    for j,rule in enumerate(arms):
        hit=s["joint"][:,:,:,j];gain=b[:,:,:,0,1]-y[:,:,:,j,1]
        large=hit&(gain>.01)
        rows.append(dict(arm=rule,n=len(y),first=int(hit[:,0,0].sum()),four=int(hit[:,0].all(1).sum()),
           joint=int(hit.all((1,2)).sum()),large=int(large.all((1,2)).sum()),
           worse5=int(s["over5"][:,:,:,j].any((1,2)).sum())))
        for t in np.flatnonzero(hit.all((1,2))):
            r,i=GRID[t];cases.append(dict(root=r,parent=i,arm=rule,min_N=gain[t].min(),large=int(large[t].all())))
    export(out/"repeat.csv",rows)
    if cases:export(out/"witness.csv",cases)
def charge(out,y,gate,estimated,truth):
    # All improvements use the full natural hold, including any preparation penalty.
    cmp=lambda k:y[:,:,:,TAGS.index(k)]
    rng=np.random.default_rng(54111)
    weights=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for _ in ROOTS])/144.
    rows=[]
    for rule,blind_rule,col in (("pulse_read","pulse_blind",1),("ABC","ABC_blind",4)):
        active=gate[:,:,col].astype(int)
        info=(cmp(blind_rule)-cmp(rule))-(cmp("blind")-cmp("joint"))
        pre=cmp("blind")-cmp(blind_rule)
        net=cmp("joint")-cmp(rule)
        assert abs(info+pre-net).max()<1.e-8
        for metric,diff in (("net",net),("extra",info),("blind_prep",pre)):
            m=diff.mean((1,2));lo,hi=np.quantile(weights@m,[.025,.975],0)
            rows.append(dict(policy=rule,metric=metric,n=len(y),active=int(active.sum()),
              parents=int(active.any(1).sum()),full_N=m[:,0].mean(),full_low=lo[0],full_high=hi[0],
              slide_N=m[:,1].mean(),slide_low=lo[1],slide_high=hi[1]))
    export(out/"value.csv",rows)
    e=np.abs(estimated-np.array(truth)[:,None,None])
    export(out/"belief.csv",[dict(method=k,parents=len(y),gain_MAE=e[:,:,j].mean())for j,k in enumerate(("natural","probe"))])
def close(out):
    y=[];gain=[];truth=[];gates=[];calls=0
    for r,i in GRID:
        name=tag(r,i);q=dep("act"+name)
        with np.load(q/"values.npz")as z:y.append(z["y"]);truth.append(float(z["gain"]))
        with np.load(dep(name)/"legal.npz")as z:gates.append(z["gate"]);gain.append(z["gain"])
        calls+=json.loads((q/"result.json").read_text())["calls"]
    y=np.stack(y)
    pairs=[("ABC",k)for k in ("nr","wide","joint","pulse_read","ABC_gru","ABC_no_cross","ABC_no_decision","ABC_equal")]
    pairs.extend(("joint",k)for k in ("legacy","physical_only","physics","zt","gru","no_cross","no_response",
                  "no_decision","adapt","shrink","local","intent","prior","fixed","plain"))
    safe=[k for k in MENU if k not in ("hold","local","intent","intent10","direct")]
    group={"main":[TAGS.index("ABC")],"screened":[TAGS.index(a)for a in safe],
           "all":list(range(1,len(TAGS)))}
    tables(out,"new",y,TAGS,pairs,group);evidence(out,y,TAGS)
    charge(out,y,np.stack(gates),np.stack(gain),truth);adjust(out,"x3")
    result(dict(roots=ROOTS,n=len(y),history=3,draws=2,density=2,actual=calls,
             logical=len(y)*12*len(TAGS),rules=TAGS,triggers=np.stack(gates).sum((0,1)).tolist()))
def plan():
    jobs={}
    for r,i in GRID:
        k=tag(r,i)
        jobs[k]=Task("mx_zxtrial.py",("lock",r,i),files=XF)
        jobs["act"+k]=Task("mx_zxtrial.py",("act",r,i),(k,))
    jobs["summary"]=Task("mx_zxtrial.py",("close",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="close":close(out)
    else:dict(lock=lock,act=run)[op](int(sys.argv[2]),int(sys.argv[3]),out)
