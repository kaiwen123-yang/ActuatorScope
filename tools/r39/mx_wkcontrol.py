"""Fit at realized action scales, then optimize a continuous admissible reference using packet-side estimates only."""
from wk_execute import S,choose,guess,load as finite,KINDS
from mx_wjcontrol import (F,DIR,result,verify,Task,dep,Path,os,sys,np,tag,json,sw_sample,precommit,request,
    nominal,old,system,old_policies,operator,checked,smaller,matched,packseq,setup,gate_model,load,estimator,
    learned,export,tables,adjust,compare)
from mx_wkdesign import feature,coeff,joint_contact
from mx_wdtrial import score
from wj_inverse import policy
ROOTS=(4370031,4370032)
PEOPLE=tuple((r,i)for r in ROOTS for i in range(72))
ENDPOINT=("short","previous","wy","slope","common","average","member1","member2","member3")
DECISIONS=tuple(k+"_"+a for k in KINDS for a in ("end","mix","opt"))
LABELS=("hold","nr","wide","pre",*ENDPOINT,*DECISIONS,"oldA","optA","endB","optB")
PRIMARY="joint_opt"
SOURCES=tuple(dict.fromkeys(F+S+("mx_wjcontrol.py","mx_wkcontrol.py","mx_wkdesign.py","mx_wdtrial.py")))
def production():
    return (*setup(),gate_model(),load("joint"),estimator("joint"),estimator("slope"),
           [estimator("recurrent"),estimator("direct")],learned("joint"),{k:finite(k)for k in KINDS})
def at(s,r,i,m,w,n,reader,B,C,gate,bank,wire,slope,others,net,models):
    take=precommit(s,m,w,r,i,gate)[0];t=2*int(take[-1])
    a,h,v=nominal(s,m,w,r,i);nr=old(a,v,m)[0]
    ctx,H,b,c,obs=system(s,m,w,r,i,t,n,reader,B,C)
    np.testing.assert_array_equal(take,request(obs,gate)[0])
    x=ctx[-1];K=operator(ctx[0][0])
    q,prior,e=old_policies(ctx,H,b,c,x,wire,slope,C,bank,K)
    basis,proof=policy(x,K,net)
    steps=[smaller(ctx,checked(ctx,z,b),.65)for z in basis]
    given=np.stack([*q[1:5],*steps])
    assert given.shape==(len(ENDPOINT),39,6)and not given[:,:5].any()
    d=feature(ctx,bank,[wire,*others])
    obs0={k:v[None]for k,v in d.items()}
    chosen=[];details=[];pred=[];orders=[]
    for k in KINDS:
        (start,mix,final),measure=choose(ctx,d,given,models[k])
        chosen.extend((start,mix,final));details.append(measure)
        scores,estimate=guess(obs0,coeff(given)[None],models[k])
        orders.append(scores[0]);pred.append([v[0]for v in estimate])
    endpoint,mean,active=chosen[:3]
    old0,new0,p=matched(ctx,given[1],active)
    old1,new1,h1=matched(ctx,endpoint,active)
    assert max(abs(abs(old0).max()-abs(new0).max()),abs(abs(old1).max()-abs(new1).max()))<1.e-10
    moves=np.stack([nr*0.,nr,q[0],q[-1],*given,*chosen,old0,new0,old1,new1])
    assert moves.shape==(len(LABELS),39,6)and abs(moves).max()<=.005001 and not moves[2:,:5].any()
    assert np.isfinite(moves).all()
    plan=np.full(len(LABELS),t);plan[:2]=0
    a1,a2,a3=map(np.stack,zip(*pred))
    return dict(actions=moves,tap=plan,cmd=obs["cmd"],origin=h["cmd"],match=np.array([p,h1]),
        invalid=proof["invalid"],gap=e,relative=a1,sign=a2,status=a3,scores=np.stack(orders),
        **{"arg_"+k:v for k,v in packseq(details).items()})
def lock(r,i,out):
    m,ws,*args=production();s=sw_sample(r,i)
    d=packseq([at(s,r,i,m,w[0],*args)for w in ws])
    np.savez(out/"locked.npz",**d);result(dict(r=r,i=i,methods=LABELS,metrics=KINDS))
def close(out):
    laws=[];values=[];logs=[]
    for r,i in PEOPLE:
        key=tag(r,i);q=dep("x"+key)
        laws.append(dict(np.load(dep(key)/"locked.npz")))
        values.append(np.load(q/"scored.npz")["y"])
        logs.append(json.loads((q/"result.json").read_text()))
    x=packseq(laws);y=np.stack(values)
    I=LABELS.index
    pair=[(PRIMARY,k)for k in ("nr","wide","short","previous","wy","common","joint_end","joint_mix","physics_end",
                       "physics_opt","nofield_opt","individual_opt","norank_opt","direct_opt")]
    pair.extend([("optA","oldA"),("optB","endB"),("joint_end","previous"),("joint_end","short")])
    s=tables(out,"finite",y,LABELS,pair,{"base":[I(k)for k in ENDPOINT],
          "merged":[I(k)for k in (*ENDPOINT,"joint_opt")],"all":list(range(1,len(LABELS)))})
    rows=[];settings=[]
    for j,k in enumerate(LABELS):
        a=x["actions"][:,:,j];z=abs(a).max((-2,-1));b=s["joint"][:,j];v=s["joint"][:,I("previous")]
        rows.append(dict(method=k,active=(z>1.e-10).sum(),mean_mrad=z.mean()*1000.,won=(b&~v).sum(),lost=(~b&v).sum()))
    for j,k in enumerate(KINDS):
        mask=x["arg_nonzero"][:,:,j].astype(bool)
        y0=x["actions"][:,:,I(k+"_end")];y1=x["actions"][:,:,I(k+"_opt")]
        gap=abs(y0-y1).max((-2,-1))
        settings.append(dict(method=k,histories=mask.size,taken=int(mask.sum()),movement=int((gap>1.e-10).sum()),
         change_mrad=gap.mean()*1000.,weights=x["arg_coefs"][:,:,j].mean(),forecast_gain=x["arg_improve"][:,:,j].mean(),
         rechecked=int(x["arg_valid"][:,:,j].sum()),**{name:int((x["arg_source"][:,:,j]==t).sum())for t,name in enumerate(ENDPOINT)}))
    export(out/"moves.csv",rows);export(out/"sources.csv",settings)
    # Same endpoints, all four physical conditions for each history.
    from mx_wkdesign import IDX
    ids=[I(k)for k in ENDPOINT]
    real=y[:,:,:,ids];ref=y[:,:,:,I("pre"):I("pre")+1]
    delta=real-ref
    test=joint_contact(real,ref);z=[]
    for j,k in enumerate(KINDS):
        prob=x["status"][:,:,j]
        signs=x["sign"][:,:,j]
        penalty=delta[...,IDX]>1.e-7
        # Strictly per-cell Brier for the whole history and for individual cost predictions.
        avg=lambda v:v.reshape(len(y),-1).mean(-1)
        m=avg((signs[:,:,None,:,6:]-penalty[...,6:])**2)
        p=avg((signs[:,:,None,:,:4]-penalty[...,:4])**2)
        z0=avg(abs(x["relative"][:,:,j,None,:,1]-delta[...,1]))*1000.
        # The individual-only variant does not train a joint readout. Never publish its unused probabilities.
        if k!="individual":
            q=avg((prob[...,5]-test["joint"].all(2))**2)
            r=avg((prob[...,6]-test["over5"].any(2))**2)
            term=np.stack((m,p,z0,q,r),-1)
            z.append(term)
    labels=tuple(k for k in KINDS if k!="individual")
    a,b=compare(labels,np.stack(z,1),("motor_Brier","task_row_Brier","slide_mae_mN","joint_Brier","severe_Brier"),
              [("joint",k)for k in labels if k!="joint"])
    export(out/"assessment.csv",a);export(out/"comparison.csv",b);adjust(out,"f3")
    result(dict(n=len(y),roots=ROOTS,methods=len(LABELS),logical=12*len(y)*len(LABELS),calls=sum(v["calls"]for v in logs),
       invalid=int(x["invalid"].sum()),match=x["match"].sum((0,1)).tolist(),gap=float(x["gap"].max()),
       taps=int((x["tap"][:,:,3]>0).sum())))
def plan():
    q={}
    for r,i in PEOPLE:
        t=tag(r,i)
        q[t]=Task("mx_wkcontrol.py",("lock",r,i),files=SOURCES)
        q["x"+t]=Task("mx_wkcontrol.py",("score",r,i),(t,))
    q["summary"]=Task("mx_wkcontrol.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:dict(lock=lock,score=score)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
