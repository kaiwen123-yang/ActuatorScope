"""New development roots for a frozen early-decision policy with a later joint fallback."""
from mx_zipre import *
from mx_zxtrial import (nominal,old,models,compute,Bforecast,Cforecast,cdata,checked,proposal,
                 problem,solve,before,ROOTS as PREVIOUS)
from zf_retract import verify_trials,feasible
from dx_contactctl import joint_contact
from pathlib import Path
import json,os,sys
JROOT=(4180031,4180032)
CASES=tuple((r,i)for r in JROOT for i in range(72))
NAMES=("hold","nr","wide","reduced","shrink65","shrink36","early_only","early_nominal","gate65","any65",
       "nominal65","select36","nominal36","choose_best","use_early","prepared_hold")
JF=IFILES+("mx_zjswitch.py","zf_retract.py",DIR/"zipre/summary/done.json")
def scale(ctx,z,q):
    if not z.any():return z
    trial=z*q
    return trial if feasible(verify_trials(ctx,trial[None]).max(1))[0]else z
def late(x,B,C):
    u=proposal(x,B,C,"strict")
    z=checked(x,u,B)
    return z,scale(x,z,.65),scale(x,z,.36)
def design_case(s,m,w,r,i,gate,n,reader,b,c,pool):
    copies,history,cmd,tap=first(s,m,w,r,i,gate)
    rays=proposals(copies,history,cmd,n,(reader,b,c),pool,lags=(1,))[:,0]
    a,d=collect(s,m,w,r,i,tap)
    np.testing.assert_array_equal(cmd,d["cmd"][:20])
    np.testing.assert_array_equal(history,d["meas"][:20])
    pt=packet(a,d,n);base=post_forecast(pt,reader,False)
    options=[eval_step(*base,u)for u in rays]
    chosen=identify(belief(d,n)[0]);best=int(np.argmax([t[1]for t in options]))
    ctx=compute(pt,reader);x=ctx[-1];B=Bforecast(x,b);C=Cforecast(cdata(x),c)
    z,s65,s36=late(ctx,B,C)
    wide=solve(problem(a,d,n,reader),dict(G=x["response"][0]),mode="wide")["z"]
    other,original,p=nominal(s,m,w,r,i);nr=old(other,p,m)[0]
    def select(id,slow=s65,level=.01):
        u,speed,*rest=options[id]
        return u if speed>level else slow
    v=np.zeros_like(nr)
    table=np.stack([v,nr,wide,z,s65,s36,options[chosen][0],options[0][0],
      select(chosen),select(chosen,level=0.),select(0),select(chosen,s36),select(0,s36),select(best),
      select(chosen,z,0.),v])
    taps=np.full(len(NAMES),tap,dtype=int);taps[:2]=0
    assert not np.delete(table,1,axis=0)[:,:1].any()
    assert np.isfinite(table).all()and abs(table).max()<=.005001
    return dict(moves=table,tap=taps,read=d["cmd"],zero=original["cmd"],choice=chosen,preferred=best,
            gain=np.array([q[1]for q in options]))
def seal_case(r,i,out):
    from zp_move import packseq
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    gates=gate_model();n=ensemble("joint");reader=models("tangent");b=load_B("coupled");c=load_C("joint")
    with ThreadPoolExecutor(1)as pool:
        d=packseq([design_case(s,m,w[0],r,i,gates,n,reader,b,c,pool)for w in ws])
    np.savez(out/"policy.npz",**d)
    result(dict(r=r,i=i,arms=NAMES))
def evaluate(r,i,out):
    d=dict(np.load(dep(tag(r,i))/"policy.npz"))
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i);count=0;trials=[]
    for h,w in enumerate(ws):
        rows=[]
        for rep in (0,1):
            for den in (2,4):
                memo={};a=[];first={}
                for j,(z,t)in enumerate(zip(d["moves"][h],d["tap"][h])):
                    key=int(t),z.tobytes()
                    if key not in memo:
                        value=episode(s,m,w[0],r,i,int(t),wrap(z),rep=rep,sub=den)
                        if den==2:np.testing.assert_array_equal(value["cmd"][:25],d["read"if t else "zero"][h])
                        if j!=1:
                            if t in first:np.testing.assert_array_equal(value["cmd"][:26],first[t])
                            else:first[t]=value["cmd"][:26]
                        memo[key]=value["y"];count+=1
                    a.append(memo[key])
                rows.append(a)
        trials.append(rows)
    assert np.isfinite(trials).all()
    np.savez(out/"actual.npz",y=trials)
    result(dict(root=r,parent=i,calls=count,mode=latent(r,i)[0]))
def finish(out):
    y=[];early=[];nom=[];pulses=hits=actual=0
    for r,i in CASES:
        k=tag(r,i);p=dep("test"+k)
        d=np.load(dep(k)/"policy.npz");log=json.loads((p/"result.json").read_text())
        y.append(np.load(p/"actual.npz")["y"])
        early.append(d["gain"][np.arange(3),d["choice"]]);nom.append(d["gain"][:,0])
        pulses+=int((d["tap"][:,2]>0).sum());hits+=int((d["choice"]==log["mode"]).sum());actual+=log["calls"]
    y=np.stack(y);v=np.stack(early);no=np.stack(nom)
    pairs=[("gate65",k)for k in ("nr","wide","reduced","shrink65","early_only","any65","nominal65","choose_best")]
    pairs.extend([("select36","shrink36"),("select36","nominal36"),("any65","shrink65")])
    q=tables(out,"switch",y,NAMES,pairs,{"controls":[2,3,4,5,6,7],"online":[8,9,10,11,12,13,14]})
    adjust(out,"j3");records=[]
    for j,k in enumerate(NAMES):
        for h in np.flatnonzero(q["joint"][:,j]):
            r,i=CASES[h]
            records.append(dict(r=r,i=i,arm=k,min_N=(y[h,:,:,0,1]-y[h,:,:,j,1]).min(),large=int(q["large"][h,j])))
    if records:export(out/"success.csv",records)
    result(dict(n=144,roots=JROOT,histories=432,correct=hits,calls=actual,logical=len(y)*12*len(NAMES),
      prepared=pulses,accepted_any=int((v>0.).sum()),accepted=int((v>.01).sum()),
      parents=int((v>.01).any(1).sum()),nominal_accepted=int((no>.01).sum())))
def plan():
    jobs={}
    for r,i in CASES:
        k=tag(r,i)
        jobs[k]=Task("mx_zjswitch.py",("seal",r,i),files=JF)
        jobs["test"+k]=Task("mx_zjswitch.py",("evaluate",r,i),(k,))
    jobs["summary"]=Task("mx_zjswitch.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":finish(out)
    else:dict(seal=seal_case,evaluate=evaluate)[op](int(sys.argv[2]),int(sys.argv[3]),out)
