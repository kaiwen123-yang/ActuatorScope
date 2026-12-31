"""Sign all direct predictions before reading the one-sided responses or cost labels."""
from mx_ydfit import (DIR,verify,dep,Task,Path,result,export,os,np,json,sys,STYLES,load_event,DF,name,
    SEEDS,setup,torch,predict,legal,sources,SPLITS,arrays,pack,blocks,GROUP)
from mx_ybfit import load
from mx_ycforecast import cut,POP,task,STRIDE,SOURCE
F=tuple(dict.fromkeys(SOURCE+DF+("mx_ydpredict.py","mx_ycforecast.py",DIR/"ydfit/summary/done.json",
               DIR/"ycscene/summary/done.json")))
def training_assets(k):return tuple(DIR/"ydfit"/name(k,j)/"done.json"for j in SEEDS)
def direct(k):
    x=legal(k)
    X,K=zip(*(arrays(k,j)for t,j in blocks()if t==k))
    return pack(x,np.concatenate(X),np.concatenate(K))
def query(k,out):
    setup(65839)
    m=load_event(k,"cuda")
    gaps=[];confidence=[];leaks=[]
    def run(d):
        q=predict(d,m,"cuda",chunk=6)
        e=predict({a:v[:2,:1]for a,v in d.items()},m,"cuda")
        gaps.append(max(float((abs(q[f][:2,:1]-e[f])/(1.+abs(e[f]))).max())for f in ("G","W","z")))
        confidence.append(float(abs(q["prob"].sum(-1)-1.).max()))
        leaks.append(float(abs(q["W"][:,:,:6,49:]).max()))
        return q
    for t in SPLITS:
        a=run(direct(t))
        np.savez(out/(t+".npz"),G=a["G"],prob=a["prob"],z=a["z"][:,:,:,30:43],W=a["W"][:,:,:,30:43])
    for j in range(0,len(POP),STRIDE):
        a=run(cut(0,j))
        fields=dict(G=a["G"],prob=a["prob"])
        if k in ("event","hard","strong"):
            fields.update(votes=a["votes"].transpose(0,2,1,3,4),M=a["W"][:,:,:,49:],z=a["z"][:,:,:,30:43],J=a["W"][:,:,:,30:43])
        np.savez(out/("angle"+str(j)+".npz"),**fields)
    assert max(gaps)<.003 and max(confidence)<1.e-5 and not max(leaks),(k,max(gaps),max(confidence),max(leaks))
    result(dict(style=k,dev=168,closed=144,gap=max(gaps),prob=max(confidence),lead=max(leaks),
             memory_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    f=F+sources("cal")+sources("dev")+tuple(DIR/"ycscene"/task(r,i,0)/"done.json"for r,i in POP)
    q={k:Task("mx_ydpredict.py",(k,),files=f+training_assets(k),gpu=5000)for k in STYLES}
    q["summary"]=Task("mx_ydpredict.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(k)/"result.json").read_text())for k in STYLES]
        export(out/"models.csv",a);result(dict(n=len(a),gap=max(z["gap"]for z in a),prob=max(z["prob"]for z in a),lead=max(z["lead"]for z in a)))
    else:query(sys.argv[1],out)
