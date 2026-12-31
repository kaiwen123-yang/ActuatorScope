"""Explicitly targeted debugging of high-influence case 4140031/24, excluded from primary evidence."""
from mx_zxtrial import *
from zf_retract import inspect,repair
ROOT=4140031
PARENT=24
SCHEMES=tuple((weight,times)for weight in (.05,.25,.6)for times in (1,2,3))
NAMES=("original",*(f"w{int(q*100)}_iter{n}"for q,n in SCHEMES),"all_rms")
FCASE=XF+("zf_retract.py","mx_zfcase.py",DIR/"zxtrial"/tag(ROOT,PARENT)/"done.json",
            DIR/"zxtrial"/("act"+tag(ROOT,PARENT))/"done.json")
def lock(out):
    r=ROOT;i=PARENT;s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    prior=models("tangent");n=ensemble("joint")
    f=verify(DIR/"zxtrial"/tag(r,i));x=np.load(f/"legal.npz")
    history=[];rows=[]
    for j,w in enumerate(ws):
        a,d=collect(s,m,w[0],r,i,0);ctx=compute(packet(a,d,n),prior)
        base=x["move"][j,TAGS.index("ABC")]
        assert not x["tap"][j,TAGS.index("ABC")]
        initial=inspect(ctx,base)
        plans=[base]
        for amount in (.05,.25,.6):
            z=base.copy()
            for k in range(3):
                z,info=repair(ctx,z,initial if k==0 else inspect(ctx,z),(10,),amount)
                rows.append(dict(history=j,rule=NAMES[len(plans)],**info))
                plans.append(z)
        z,info=repair(ctx,base,initial,tuple(range(6,18)),.25)
        rows.append(dict(history=j,rule="all_rms",**info));plans.append(z)
        history.append(plans)
    np.savez(out/"commands.npz",u=history)
    export(out/"estimates.csv",rows);result(dict(root=r,parent=i,count=len(NAMES),axis=5,selected_outlier=True))
def trial(out):
    r=ROOT;i=PARENT;s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    held=np.load(verify(DIR/"zxtrial"/("act"+tag(r,i)))/"values.npz")["y"]
    plan=np.load(dep("lock")/"commands.npz")["u"];calls=0;err=[];cells=[]
    for j,w in enumerate(ws):
        all0=[]
        for a,(rep,den)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            memo={};row=[]
            for v in plan[j]:
                key=v.tobytes()
                if key not in memo:
                    memo[key]=episode(s,m,w[0],r,i,0,wrap(v),sub=den,rep=rep)["y"];calls+=1
                row.append(memo[key])
            err.append(abs(row[0]-held[j,a,TAGS.index("ABC")]).max())
            all0.append(row)
        cells.append(all0)
    assert max(err)<1.e-8
    y=np.array(cells);b=held[:,:,:1];delta=y-b;status=joint_contact(y,b)
    np.savez(out/"labels.npz",y=y,base=b)
    scores=[];loss=[]
    for j,name in enumerate(NAMES):
        over=delta[:,:,j,16:]>1.e-7
        rel=y[:,:,j,16:]/np.maximum(b[:,:,0,16:],1.e-10)-1.
        scores.append(dict(rule=name,n=12,task=int(status["task"][:,:,j].sum()),
          joint=int(status["joint"][:,:,j].sum()),large=int((status["joint"][:,:,j]&(-delta[:,:,j,1]>.01)).sum()),
          min_full_N=-delta[:,:,j,0].max(),min_slide_N=-delta[:,:,j,1].max(),max_I5_A=delta[:,:,j,20].max(),
          max_I5_percent=100.*rel[:,:,4].max(),worst_percent=100.*rel.max(),violations=int(over.sum())))
        for k in range(24):
            loss.append(dict(rule=name,channel=("Irms","Trms","Ipeak","Tpeak")[k//6],axis=k%6+1,
                 n=int(over[:,:,k].sum()),max_change=delta[:,:,j,16+k].max(),max_percent=rel[:,:,k].max()*100.))
    export(out/"test.csv",scores);export(out/"channels.csv",loss)
    result(dict(calls=calls,original_match=float(max(err)),primary="w25_iter2",n=12))
def plan():
    return {"lock":Task("mx_zfcase.py",("lock",),files=FCASE),"score":Task("mx_zfcase.py",("score",),("lock",))}
if __name__=="__main__":dict(lock=lock,score=trial)[sys.argv[1]](Path(os.environ["MX_OUT"]))
