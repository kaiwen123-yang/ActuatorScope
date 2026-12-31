"""Match informative early commands to an equal-budget task-only arm and a natural preparation.
Every branch retains its own low-level sensing and its own contact/effort cost from the beginning."""
from mx_zaoffer import *
from zr_mask import blind,state,controller,init_world
from mx_zxprice import one,load_B,load_C,models,ensemble
from zk_io import intervene,report
from zk_solve import wrap,belief
from jx_episode import latent
from mx_qxscore import tables
from mx_zkcontrol import adjust
from dx_contactctl import joint_contact
import json
ARMS=("natural","task","dual")
TAGS=tuple(a+"_"+b for a in ARMS for b in ("hold","blind","read"))
def actual_prefix(s,m,w,r,i,z):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    obs=[];wire=[]
    try:
        for k in range(25):
            y=env.sensed(k);obs.append(y)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            u=a.step(k,y)[0];wire.append(u)
            if k==19:put(a,z)
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return a,state(a,obs,wire)
def episode(s,m,w,r,i,z,edit,rep,sub):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,sub,rep)
    sig=[];log=[];wire=[];mask=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==24:intervene(a,wrap(edit),np.zeros(2))
            u,_,v,c=a.step(k,y)
            if k==19:c=put(a,z)or c
            wire.append(u);log.append(env.advance(k,u));mask.append(c);sig.append(v)
    finally:env.reset_parameters()
    return report(a,log,sig,mask,wire)[0],np.stack(wire)
def seal_policies(r,i,out):
    pre=verify(DIR/"zaoffer"/tag(r,i));data=dict(np.load(pre/"choices.npz"))
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    n=ensemble("joint");reader=models("tangent");model=load_B("coupled");planner=load_C("joint")
    issued=[];mu=[];prefixes=[]
    for j,w in enumerate(ws):
        cache={};early=[];pred=[];before=[]
        for z in data["z"][j]:
            key=z.tobytes()
            if key not in cache:
                a,obs,cmd=prefix(s,m,w[0],r,i,0)
                np.testing.assert_array_equal(np.stack(cmd),data["cmd"][j])
                put(a,z);masked=blind(a,obs,cmd);received=actual_prefix(s,m,w[0],r,i,z)
                u=[np.zeros((39,6))]
                for state0 in (masked,received):
                    np.testing.assert_array_equal(state0[1]["cmd"][:20],data["cmd"][j])
                    u.append(one(*state0,n,reader,model,planner))
                cache[key]=(u,belief(received[1],n)[0][-1],received[1]["cmd"])
            act,shift,wire=cache[key]
            early.append(act);pred.append(shift);before.append(wire)
        issued.append(early);mu.append(pred);prefixes.append(before)
    assert np.isfinite(issued).all() and not np.asarray(issued)[...,:5,:].any()
    np.savez(out/"closed.npz",pre=data["z"],actions=issued,gain=mu,cmd=prefixes)
    result(dict(root=r,parent=i))
def evaluate(r,i,out):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    d=dict(np.load(dep(tag(r,i))/"closed.npz"));y=[];calls=0;parity=[]
    for j,w in enumerate(ws):
        conditions=[]
        for rep in (0,1):
            for sub in (2,4):
                row=[];memo={}
                for arm in range(3):
                    z=d["pre"][j,arm]
                    for k,u in enumerate(d["actions"][j,arm]):
                        key=z.tobytes(),u.tobytes()
                        if key not in memo:
                            q,cmd=episode(s,m,w[0],r,i,z,u,rep,sub);calls+=1
                            if sub==2:np.testing.assert_array_equal(cmd[:25],d["cmd"][j,arm])
                            if not memo:
                                first=cmd[:20].copy()
                                if j==rep==0 and sub==2:
                                    from zk_io import episode as replay
                                    parity.append(abs(q-replay(s,m,w[0],r,i)["y"]).max())
                            np.testing.assert_array_equal(cmd[:20],first)
                            memo[key]=q
                        row.append(memo[key])
                conditions.append(row)
        y.append(conditions)
    assert max(parity)<1.e-9 and np.isfinite(y).all()
    np.savez(out/"y.npz",y=y,gain=latent(r,i)[2].mean()-1.,relative=d["gain"])
    result(dict(root=r,parent=i,scored=calls,matched=len(parity),max_gap=float(max(parity))))
def aggregate(out):
    data=[];z=[];m=[]
    for r,i in GRID:
        p=dep("score"+tag(r,i));m.append(json.loads((p/"result.json").read_text()))
        data.append(dict(np.load(p/"y.npz")));z.append(np.load(dep(tag(r,i))/"closed.npz")["pre"])
    y=np.stack([v["y"]for v in data]);z=np.stack(z)
    pairs=[("dual_read","task_read"),("dual_read","natural_read"),("task_read","natural_read"),
           *((k+"_read",k+"_blind")for k in ARMS)]
    tables(out,"design",y,TAGS,pairs,{"read":[2,5,8],"hold":[0,3,6]})
    adjust(out,"a3")
    gain=np.array([v["gain"]for v in data]);prediction=np.stack([v["relative"]for v in data])
    classify=lambda x:(x>.045).astype(int)-(x<-.045).astype(int)
    hits=classify(gain)[:,None,None]==classify(prediction)
    totals=[]
    for j,k in enumerate(ARMS):
        totals.append(dict(arm=k,parents=len(y),n=432,active=int((abs(z[:,:,j]).max((2,3))>0).sum()),
                gain_MAE=float(abs(prediction[:,:,j]-gain[:,None]).mean()),correct=int(hits[:,:,j].sum())))
    export(out/"identification.csv",totals)
    effects=[];rng=np.random.default_rng(57108)
    W=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for _ in ROOTS])/144.
    take=lambda k:y[:,:,:,TAGS.index(k)]
    for a,b in (("dual","task"),("dual","natural"),("task","natural")):
        net=take(b+"_read")-take(a+"_read");cost=take(b+"_blind")-take(a+"_blind")
        extra=net-cost;mech=take(b+"_hold")-take(a+"_hold")
        for key,v in (("net",net),("extra_information",extra),("blind_change",cost),("preparation_alone",mech)):
            u=v.mean((1,2));lo,hi=np.quantile(W@u,[.025,.975],axis=0)
            effects.append(dict(test=a,reference=b,effect=key,parents=len(y),
               full_N=u[:,0].mean(),full_lo=lo[0],full_hi=hi[0],slide_N=u[:,1].mean(),slide_lo=lo[1],slide_hi=hi[1]))
    export(out/"effects.csv",effects)
    result(dict(n=len(y),roots=ROOTS,scored=sum(x["scored"]for x in m),logical=144*12*9,
      matched=sum(x["matched"]for x in m),gap=max(x["max_gap"]for x in m)))
def plan():
    jobs={}
    for r,i in GRID:
        k=tag(r,i)
        jobs[k]=Task("mx_zatrial.py",("pre",r,i),files=AF+("mx_qxscore.py",DIR/"zaoffer"/k/"done.json"))
        jobs["score"+k]=Task("mx_zatrial.py",("act",r,i),(k,))
    jobs["summary"]=Task("mx_zatrial.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":aggregate(out)
    else:dict(pre=seal_policies,act=evaluate)[op](int(sys.argv[2]),int(sys.argv[3]),out)
