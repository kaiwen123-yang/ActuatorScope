"""Calculate a candidate bank from the first 20 measured packets, then retrieve and re-screen.
Use exactly the same plants, references and histories as the six-delay diagnostic."""
from zi_preview import *
from mx_zgwait import (ROOT,SYSTEMS,tag,DIR,verify,Task,dep,result,export,tables,adjust)
from zp_move import collect,belief
from jx_episode import latent
from dx_contactctl import joint_contact
from pathlib import Path
import os,sys,json
WINDOWS=(0,1,2)
ROWS=("hold","L0","L1","L2","L3","L4","L5")
DEC=("nominal","pre","best")
ALL=ROWS+tuple(k+str(t)for t in WINDOWS for k in DEC)
IFILES=SF+("mx_zipre.py","mx_zgwait.py",DIR/"zgwait/summary/done.json")
def prepare(r,i,out):
    m=load_control(["fuse"]);ws=weigh();n=ensemble("joint");prior=models("tangent")
    learned=(prior,load_B("coupled"),load_C("joint"))
    s=sw_sample(r,i);gate=gate_model();all_moves=[];selected=[];table=[];sealed=[]
    with ThreadPoolExecutor(1)as pool:
        for w in ws:
            agents,history,cmd,tap=first(s,m,w[0],r,i,gate)
            assert not tap
            # Candidate generation terminates before the actual next five measurements enter.
            options=proposals(agents,history,cmd,n,learned,pool,lags=WINDOWS)
            a,d=collect(s,m,w[0],r,i,tap)
            np.testing.assert_array_equal(d["cmd"][:20],cmd)
            np.testing.assert_array_equal(d["meas"][:20],history)
            value=identify(belief(d,n)[0])
            post=post_forecast(packet(a,d,n),prior,False)
            z=[];y=[]
            for j in WINDOWS:
                q=[eval_step(*post,options[h,j])for h in range(3)]
                chooses=(0,value,int(np.argmax([b[1]for b in q])))
                for h in chooses:
                    z.append(q[h][0]);y.append(q[h][1])
                    assert not z[-1][:j].any()
            all_moves.append(z);selected.append(value);table.append(y);sealed.append(d["cmd"])
    assert np.isfinite(all_moves).all()
    np.savez(out/"moves.npz",u=all_moves,choice=selected,cmd=sealed,score=table)
    result(dict(r=r,i=i,branches=len(z)))
def score(r,i,out):
    q=tag(r,i);locked=np.load(dep(q)/"moves.npz")
    old=np.load(verify(DIR/"zgwait"/("a"+q))/"values.npz")["y"]
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh();values=[];count=0
    for j,w in enumerate(ws):
        block=[]
        for h,(rep,sub)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            cache={};rows=[]
            for z in locked["u"][j]:
                if not z.any():rows.append(old[j,h,0]);continue
                k=z.tobytes()
                if k not in cache:
                    v=episode(s,m,w[0],r,i,0,wrap(z),rep=rep,sub=sub)
                    if sub==2:np.testing.assert_array_equal(v["cmd"][:25],locked["cmd"][j])
                    cache[k]=v["y"];count+=1
                rows.append(cache[k])
            block.append(rows)
        values.append(block)
    y=np.concatenate([old,np.array(values)],2)
    assert np.isfinite(y).all()
    np.savez(out/"scores.npz",y=y)
    result(dict(n=count,hits=int((locked["choice"]==latent(r,i)[0]).sum())))
def report_all(out):
    y=[];armed=[];calls=hits=0
    for r,i in SYSTEMS:
        k=tag(r,i);p=dep("s"+k)
        a=json.loads((p/"result.json").read_text());calls+=a["n"];hits+=a["hits"]
        y.append(np.load(p/"scores.npz")["y"]);armed.append(abs(np.load(dep(k)/"moves.npz")["u"]).max((-1,-2)))
    y=np.stack(y);armed=np.array(armed)
    pairs=[("pre1",t)for t in ("L1","L5","nominal1","best1","pre0","pre2")]
    s=tables(out,"retrieve",y,ALL,pairs,{"new":list(range(7,len(ALL)))})
    adjust(out,"e3")
    witnesses=[];activity=[]
    for j,t in enumerate(ALL):
        if j>=7:activity.append(dict(method=t,n=432,acted=int((armed[:,:,j-7]>1.e-10).sum()),
                  active_parents=int((armed[:,:,j-7]>1.e-10).any(1).sum())))
        for k in np.flatnonzero(s["joint"][:,j]):
            r,i=SYSTEMS[k];g=y[k,:,:,0,1]-y[k,:,:,j,1]
            witnesses.append(dict(method=t,r=r,i=i,min_N=g.min(),large=int(s["large"][k,j])))
    export(out/"activity.csv",activity);export(out/"witnesses.csv",witnesses)
    result(dict(n=144,histories=432,choice_correct=hits,calls=calls,logical=144*12*9))
def plan():
    jobs={}
    for r,i in SYSTEMS:
        t=tag(r,i)
        jobs[t]=Task("mx_zipre.py",("prepare",r,i),files=IFILES)
        jobs["s"+t]=Task("mx_zipre.py",("score",r,i),(t,),files=(DIR/"zgwait"/("a"+t)/"done.json",))
    jobs["summary"]=Task("mx_zipre.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="report":report_all(out)
    else:dict(prepare=prepare,score=score)[op](int(sys.argv[2]),int(sys.argv[3]),out)
