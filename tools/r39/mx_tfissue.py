"""Freeze decisions at the third and fifth packets. Different observation supports; identical actuator constraints."""
from mx_tfmask import (ROOTS,STEP,COUNT,DIR,TOP,FROM,Task,verify,dep,result,export,source,pieces,
                       which,Path,os,np,sys,json,setup)
from mx_uaprice import (AF,GRID,DENSE,grid,prepare,prices,posterior,noise,checksum,SCALES)
from ye_price import future,moments,torch
from scipy.stats import qmc
MODES=("grid27","cloud36")
RULES=("D","N","A","G","N_4","A_4","N_blind","A_blind","D_blind")
FI=tuple(dict.fromkeys(FROM+AF+("mx_tfmask.py","mx_tfissue.py","mx_uaprice.py","ye_price.py","ws7_grid.py",
             "mx_wwissue.py","ws7_policy.py",TOP/"experiments/r39/tf_policy.md",DIR/"tfmask/summary/done.json")))
def material(r,j,h):
    with np.load(verify(DIR/"tfmask"/which(r,j))/(which(r,h)+".npz"))as f:m=f["mask"]
    return source(r,j,h),m
def inputs(r,j):return tuple(DIR/g/which(r,j)/"done.json"for g in ("tfprep","tfmask"))
def support(k):
    if k=="grid27":return GRID
    assert k=="cloud36"
    a=qmc.LatinHypercube(5,seed=84905).random(36)
    a[:12,2]=np.arange(12)%2
    a[:24,3:]=.5
    return np.array([.95,.95,0.,.09,.0055])+a*np.array([.10,.10,1.,.06,.001])
def solve(H,C,ok,pre):
    n,m=H.shape[:2]
    P=posterior(torch.ones((n,1,m),device=H.device,dtype=H.dtype)/m,pre,H[:,None,:,0,0,:6])
    shape=prepare(P,C,ok)
    q,value,g,_=prices(P,H,C,ok,shape,5,96)
    B,U,D,low,_=shape
    assert torch.equal(q[0],D)
    D,N,A=q
    # Before the later readings, stratify motion improvement versus deliberate extra cost.
    switch=(value[...,1]>1.e-9)&(value[...,2]>1.e-9)
    G=torch.where(switch,A,N)
    lead=torch.stack((D,N,A,G,N,A,N,A,D),-1)
    mask=ok.any(-1).gather(1,lead.flatten(1));assert mask.all()
    blind=U.gather(2,lead)
    return P,lead,blind,value,g
def finish(H,C,ok,P,lead,blind,four,live,e):
    P4=posterior(P,four,H[:,None,:,0,0,6:8])
    i=moments(len(H));a=[];streams=[]
    for j,b in enumerate(lead.unbind(-1)):
        if j<4:
            rec=future(live,e,b,5)
            p=posterior(P4,rec,H[i,:,b,0,8:10]);streams.append(rec)
        elif j<6:p=P4
        else:
            a.append(blind[:,:,j]);continue
        fees=(p[:,:,None]@C[i,:,b]).squeeze(2)
        a.append(fees.masked_fill(~ok[i,b],torch.inf).argmin(-1))
    ids=lead*49+torch.stack(a,-1)
    assert ok.flatten(1).gather(1,ids.flatten(1)).all()
    assert torch.equal(lead,ids//49)
    assert ((ids[:,:,3]==ids[:,:,1])|(ids[:,:,3]==ids[:,:,2])).all()
    return ids,checksum(torch.stack(streams,2))
def calculate(d,m,r,h,k):
    n=len(m)
    w,e=noise(r,h,n)
    H,V=grid(d,support(k),40);ok=torch.as_tensor(m,device="cuda")
    # Only the first three packets enter solve; later data passed only into finish.
    L=grid(d,w,DENSE)[0];C=V[...,0].flatten(3)
    rows=[];fees=[];checks=[];gap=0.
    for s in SCALES:
        pre=(L[:,:,0,0,None,:6]/s+e[...,:6]).flatten(1,2)
        P,lead,blind,z,g=solve(H/s,C,ok,pre)
        four=(L[:,:,0,0,None,6:8]/s+e[...,6:8]).flatten(1,2)
        ids,ch=finish(H/s,C,ok,P,lead,blind,four,L/s,e)
        checks.append([checksum(pre),checksum(four),ch])
        rows.append(ids.cpu().numpy().astype("i2"));fees.append(z.cpu().numpy())
        gap=max(gap,g)
    return dict(cmd=np.stack(rows),value=np.stack(fees)),checks,gap
def job(k,r,j):return k+"_"+which(r,j)
def parts():return [(k,r,j)for r,j in pieces()for k in MODES]
def plan():
    q={job(k,r,j):Task("mx_tfissue.py",(k,r,j),files=FI+inputs(r,j),gpu=15500)for k,r,j in parts()}
    q["summary"]=Task("mx_tfissue.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);setup(84604)
    if sys.argv[1]=="summary":
        a=[json.loads((dep(job(k,r,j))/"result.json").read_text())for k,r,j in parts()]
        result(dict(n=COUNT*len(ROOTS),modes=MODES,methods=RULES,scales=SCALES,
                    peak=max(x["peak"]for x in a),gap=max(x["gap"]for x in a)))
    else:
        k=sys.argv[1];r,j=map(int,sys.argv[2:]);checks=[];gap=0.
        for h in range(j,j+4*STEP,STEP):
            v,c,g=calculate(*material(r,j,h),r,h,k)
            np.savez(out/(which(r,h)+".npz"),**v)
            checks.append(c);gap=max(gap,g)
        result(dict(checks=checks,gap=gap,peak=torch.cuda.max_memory_allocated()/1.e6))
