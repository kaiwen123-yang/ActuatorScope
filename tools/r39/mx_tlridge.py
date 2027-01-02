"""A task-specific linear residual with four-packet history and the same legal kinematics."""
from mx_tlfit import (F,DIR,TOP,Task,verify,dep,result,groups,name,seed,scales,torch,np,os,sys,Path,json,export)
from tl_observer import TASKS,LENGTH,unpack
def inputs(x,p,g):
    a,b,c=unpack(x,p,g)
    def lag(v,j):return torch.cat([v[:,:1].repeat(1,j,1),v[:,:-j]],1)
    small=torch.cat([x[:,:,14:32],x[:,:,50:62],x[:,:,80:]],2)
    h=torch.cat((a,*[lag(small,k)-small for k in (1,2,3)]),-1)
    return h,b,c
def stats(sumx,label):
    C=sumx["xx"];b=sumx["xy"];u=sumx["xu"];n=sumx["n"]
    # Own fit-only centering for each branch. Intercept fitted without penalization.
    mx=u/n;my=sumx["yu"]/n
    gram=C/n-np.outer(mx,mx);r=b/n-np.outer(mx,my)
    scale=np.maximum(np.diag(gram),1.e-14)
    weights=np.linalg.solve(gram+np.diag(.001*scale),r)
    bias=my-mx@weights
    assert np.isfinite(weights).all()and np.isfinite(bias).all()
    return {label+"_w":weights,label+"_b":bias}
def add(S,x,y):
    x=x.reshape(-1,x.shape[-1]).numpy().astype(float)
    y=y.reshape(-1,y.shape[-1]).numpy().astype(float)
    v=dict(xx=x.T@x,xy=x.T@y,xu=x.sum(0),yu=y.sum(0),n=len(x))
    for k,z in v.items():S[k]=S.get(k,0.)+z
def fit(j,out,limit=None):
    n=LENGTH[j];a={};b={};samples=0
    for r,t in groups("fit")[:limit]:
        with np.load(verify(DIR/"tlroll"/name(r,t))/"data.npz")as f:
            x,p,g,y=[torch.from_numpy(f[k][:,j,:,:,:n]).flatten(0,2)for k in ("x","prior","physics","y")]
        z,base,u=inputs(x,p,g)
        add(a,z,y-base)
        state=torch.cat((y[...,:16],x[...,14:26]),-1)
        origin=torch.cat((base[...,:16],x[...,14:26]),-1)
        add(b,torch.cat((z[:,:-1],u[:,:-1]),-1),state[:,1:]-origin[:,:-1])
        samples+=len(x)
    data=dict(**stats(a,"estimate"),**stats(b,"future"))
    if out:np.savez(out/"weights.npz",**data)
    return data,dict(task=TASKS[j],episodes=samples,state=a["n"],next=b["n"])
def forecast(x,p,g,w):
    h,base,c=inputs(x,p,g)
    def affine(k,u):
        return (u.numpy().astype(float)@w[k+"_w"]+w[k+"_b"])
    z=base.numpy()+affine("estimate",h)
    future=torch.cat((base[...,:16],x[...,14:26]),-1).numpy()+affine("future",torch.cat([h,c],-1))
    return z,future
def plan():
    f=F+("mx_tlridge.py",*(DIR/"tlroll"/name(r,i)/"done.json"for r,i in groups("fit")))
    q={k:Task("mx_tlridge.py",(j,),files=f) for j,k in enumerate(TASKS)}
    q["summary"]=Task("mx_tlridge.py",("summary",),tuple(q));return q
if __name__=="__main__":
    seed(86810);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(k)/"result.json").read_text())for k in TASKS];export(out/"counts.csv",a)
        result(dict(episodes=sum(z["episodes"]for z in a),tasks=len(a)))
    else:result(fit(int(sys.argv[1]),out)[1])
