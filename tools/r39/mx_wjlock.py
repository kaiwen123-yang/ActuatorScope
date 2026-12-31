"""Forecast and choose in the aligned learned pose basis. No scoring table is opened by these workers."""
from wj_inverse import F,KINDS,load,prepare,strategy
from mx_wypredict import legal,files,SPLITS,N,read,DIR,verify,Task,result,dep,Path,os,sys,np,json,export
from mx_wyfit import GROUP
from jx_state import setup
S=F+("mx_wypredict.py","mx_wjlock.py")
def run(k,part,out):
    setup(64982);net=load(k,"cuda")
    x=legal(part);a=read(part)
    errors=[];rows=[]
    for j in range(0,len(a),N):
        sel=slice(j,j+N)
        q={f:v[sel]for f,v in x.items()}
        v=prepare(q,a[sel],net[0][1])
        params,info=strategy(v,net,"cuda",True)
        if j==0:
            u=tuple(t[:2,:1].copy()for t in v)
            alone=strategy(u,net,"cuda")[0]
            check=float(abs(alone["joint"]-params["joint"][:4:2]).max())
            gap=float(abs(alone["G"]-params["G"][:2,:1]).max())
        errors.append(info)
        np.savez(out/("v"+str(j)+".npz"),**params)
    result(dict(mode=k,split=part,n=len(a),coefficient=check,prediction=gap,
          **{h:(sum if h in ("invalid","members")else max)(v[h]for v in errors)for h in errors[0]}))
def name(k,part):return k+"_"+part
def plan():
    q={}
    for part in SPLITS:
        t=S+files(part)
        for k in KINDS:q[name(k,part)]=Task("mx_wjlock.py",(k,part),files=t,gpu=5700)
    q["summary"]=Task("mx_wjlock.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(name(k,t))/"result.json").read_text())for t in SPLITS for k in KINDS]
        export(out/"solve.csv",v)
        result(dict(n=sum(GROUP[t][1]for t in SPLITS),choices=sum(g["n"]*2 for g in v),modes=len(KINDS),
              invalid=sum(g["invalid"]for g in v),max_primal=max(g["primal"]for g in v),error=max(g["same"]for g in v)))
    else:run(sys.argv[1],sys.argv[2],out)
