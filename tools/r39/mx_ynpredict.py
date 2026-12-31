"""Estimate risk tensors with no label files in this interface. The second graph opens held targets."""
from yn_learn import *
SPLITS=("cal","dev")
F0=F+("mx_ynfit.py","mx_ynpredict.py",DIR/"ynfit/summary/done.json")
def assets(k):return tuple(DIR/"ynfit"/name(k,j)/"done.json"for j in SEEDS)
def methods():return (*KINDS,"mean","isotropic","nominal","all_atoms")
def references(x,mean):
    A=x["atom"].astype(float)
    tr=lambda m:np.trace(m,axis1=-2,axis2=-1)
    def gram(a):
        M=a.swapaxes(-2,-1)@a
        return M*(tr(mean)/np.maximum(tr(M),1.e-12))[...,None,None]
    shape=(*A.shape[:2],48,48)
    return dict(mean=np.broadcast_to(mean,shape),isotropic=np.broadcast_to(np.eye(48)*tr(mean)/48.,shape),
            nominal=gram(A[:,:,:24]),all_atoms=gram(A))
def run(k,out):
    setup(67291);use=k!="references"
    if use:m=models(k,"cuda")
    else:avg=dict(np.load(verify(DIR/"ynfit"/name("joint",SEEDS[0]))/"spec.npz"))["mean"]
    error=[];mineig=[]
    for t in SPLITS:
        x=load_data(t)
        if use:
            v=predict(x,m,"cuda")
            same=predict({a:q[:4,:1]for a,q in x.items()},m,"cuda")
            error.append(float(abs(same-v[:4,:1]).max()))
            values={k:v}
        else:values=references(x,avg)
        for Q in values.values():mineig.append(float(np.linalg.eigvalsh(Q).min()))
        np.savez(out/(t+".npz"),**values)
    assert max(error,default=0.)<1.e-5 and min(mineig)>-1.e-6
    result(dict(k=k,n=168,other=max(error,default=0.),low=min(mineig)))
def plan():
    f=F0+tuple(DIR/"ynbasis"/x/"done.json"for x in SPLITS)
    q={k:Task("mx_ynpredict.py",(k,),files=f+assets(k if k in KINDS else "joint"),gpu=3600)for k in (*KINDS,"references")}
    q["summary"]=Task("mx_ynpredict.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(k)/"result.json").read_text())for k in (*KINDS,"references")]
        export(out/"forecast.csv",q);result(dict(methods=len(methods()),gap=max(v["other"]for v in q),lowest=min(v["low"]for v in q)))
    else:run(sys.argv[1],out)
