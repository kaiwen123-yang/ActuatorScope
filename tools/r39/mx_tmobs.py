"""A causal interface to the frozen, shared observer. Extract epochs before any action outcome can be used."""
from mx_tlgrade import (SOURCE,groups,name,DIR,TOP,seed,Task,result,verify,dep,export,model,torch,np,Path,os,json,sys)
from tl_plant import TASKS,STRIDE
from mx_flow import digest
GROUPS=("fit","cal","dev")
MODELS=("coupled","direct","undirected","nogain","exact")
F=SOURCE+("mx_tmobs.py","mx_tlgrade.py","mx_tlfit.py",DIR/"tlgrade/summary/done.json",
         TOP/"experiments/r39/tm_design.md")
def blocks(split,width=32):
    pos=groups(split)
    return [pos[i:i+width]for i in range(0,len(pos),width)]
def tasks():return [(s,j)for s in GROUPS for j in range(len(blocks(s)))]
def job(s,j):return s+str(j)
def open_batch(group):
    buf=[]
    for r,j in group:
        with np.load(verify(DIR/"tlroll"/name(r,j))/"data.npz")as f:
            buf.append({k:f[k][...,:9,:]for k in ("x","prior","physics")})
    return {k:np.concatenate([d[k]for d in buf])for k in buf[0]}
def incoming(x,p,g,k,nets):
    # 0 to 2 only for first choice. Query 0 to 8 on the actually chosen branch afterwards.
    with torch.no_grad():
        z=[];q=[];posterior=[]
        for net in nets:
            a,b,_,s=net(x,p,g,k)
            z.append(a);q.append(b);posterior.append(s.sigmoid())
    return torch.stack(z).mean(0),torch.stack(q).mean(0),torch.stack(posterior).mean(0)
def encode(inputs,nets,dev):
    x,p,g=[torch.as_tensor(inputs[k],device=dev,dtype=torch.float32).flatten(0,3)for k in ("x","prior","physics")]
    n=len(inputs["x"])
    t=torch.arange(4,device=dev).repeat_interleave(6).repeat(n)
    z=[];q=[];h=[]
    for j in range(0,len(x),384):
        a,b,c=incoming(*[a[j:j+384]for a in (x,p,g,t)],nets)
        z.append(a);q.append(b);h.append(c)
    def restore(v):
        y=torch.cat(v,0)
        return y.reshape(n,4,2,3,*y.shape[1:]).cpu().numpy()
    state,step,prob=map(restore,(z,q,h))
    gap=max(abs(state[...,2,:]-state[:,:,:1,:1,2,:]).max(),abs(prob[...,2]-prob[:,:,:1,:1,2]).max())
    assert gap<1.e-5
    return dict(belief=prob[...,8],first=state[:,:,0,0,2],latest=state[...,8,:],
                predicted=step[...,8,:]),float(gap)
def process(s,j,out):
    group=blocks(s)[j];data=open_batch(group)
    a=data["x"];pre=a[:,:,0,0,:3].copy()
    assert np.array_equal(a[...,:3,:],np.broadcast_to(pre[:,:,None,None],a[...,:3,:].shape))
    fields={"pre":pre,"observed":a[:,:,:,:,8],"parent":np.array([(r,i)for r,j in group for i in range(j,j+STRIDE)])}
    gap=0.
    for k in MODELS:
        z,t=encode(data,model(k,"cuda"),"cuda");gap=max(gap,t)
        fields.update({k+"_"+f:q for f,q in z.items()})
    assert all(np.isfinite(v).all()for v in fields.values())
    np.savez(out/"seen.npz",**fields)
    result(dict(split=s,start=j,n=len(pre),gap=gap,peak_MB=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    p={job(s,j):Task("mx_tmobs.py",(s,j),files=F+tuple(DIR/"tlroll"/name(r,g)/"done.json"for r,g in blocks(s)[j]),
                         gpu=3900)for s,j in tasks()}
    p["summary"]=Task("mx_tmobs.py",("summary",),tuple(p));return p
def load(s):
    pieces=[]
    for j,g in enumerate(blocks(s)):
        with np.load(verify(DIR/"tmobs"/job(s,j))/"seen.npz")as f:pieces.append(dict(f))
    return {k:np.concatenate([p[k]for p in pieces])for k in pieces[0]}
if __name__=="__main__":
    seed(88744);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(job(s,j))/"result.json").read_text())for s,j in tasks()]
        export(out/"observed.csv",a)
        result(dict(n=sum(z["n"]for z in a),gap=max(z["gap"]for z in a),modes=MODELS))
    else:process(sys.argv[1],int(sys.argv[2]),out)
