"""Apply the screen before committing to a preparation. If no suffix is allowed retain the old static schedule."""
from mx_wiguard import BASE,GUARDS,STEP,code,nodes,DIR,verify,result,Task,dep,Path,torch,np,sys,os,json,PRE,GRID,bank
from mx_wfread import forecast,setup,load,checksum
from wb_envelope import call,cuda,NOISE
from wf_sim import plant,body,DENSE,REPEAT
METHODS=("old",)+tuple(q+"_"+k for q in GUARDS for k in ("D","A","physical","blind"))
PANELS={"previous":np.arange(8),"fresh":np.arange(8,24),"transition":np.arange(16,24),"offset":np.arange(24,32),
        "joint":np.arange(8,32)}
F=BASE+("mx_wiread.py",DIR/"wiguard/summary/done.json")
def generated(r,j,n):
    previous,e=plant(r,j,n)
    rng=np.random.default_rng([r,j,63351])
    J,D=rng.uniform(.95,1.05,(2,n,24));q=rng.uniform(0.,1.,(n,24))
    q[:,:8]=np.arange(8)%2
    transition=np.full_like(q,.12);delay=np.full_like(q,.006)
    transition[:,16:]=rng.uniform(.09,.15,(n,8))
    delay[:,16:]=rng.uniform(.0055,.0065,(n,8))
    world=np.stack((J,D,q,transition,delay),-1)
    noise=rng.normal(size=(n,24,REPEAT,8))*np.tile(NOISE,4)
    return np.concatenate([previous[:,:8],world],1),np.concatenate([e[:,:8],noise],1)
def observe(r,j,params,plans):
    pre=PRE[plans];n,p=plans.shape
    worlds,obs=generated(r,j,n);m=worlds.shape[1]
    assert m==32 and pre.shape==(n,p,5)
    v=lambda:torch.empty((n,p,m,8),device="cuda",dtype=torch.float64)
    tmp,sensed,unused=v(),v(),v()
    call(body().prefix_only,n,p,m,DENSE,cuda(params),cuda(pre),cuda(worlds),tmp,sensed,unused)
    return sensed[:,:,:,None]+cuda(obs)[:,None]
def bindings(masks,oldtail):
    n=len(masks)
    code=np.zeros((n,len(METHODS)),int)
    ok=np.zeros((n,len(METHODS),49),bool)
    ok[np.arange(n),0,oldtail]=True
    for g in range(4):
        for t in range(4):
            j=1+g*4+t;sid=1 if t==0 else 2
            yes=masks[:,g,sid].any(1)
            code[yes,j]=sid
            ok[yes,j]=masks[yes,g,sid]
            ok[~yes,j]=ok[~yes,0]
    return code,ok
@torch.no_grad()
def issue(params,plans,codes,ok,packets,nets):
    n,p=plans.shape
    signal=packets.flatten(2,3).float()
    means,_,cost=bank(params,PRE[plans],GRID,40)
    result0=[]
    for k in range(3):
        h=[forecast(kind,nets,cuda(params).float(),cuda(PRE[plans[:,k]]).float(),signal[:,k],
                    means[:,k].float()).double()@cost[:,k,:,:,0]for kind in ("joint","physics","prior")]
        result0.append(torch.stack(h,1))
    mats=torch.stack(result0,1)
    out=[]
    for t,name in enumerate(METHODS):
        head=2 if name.endswith("_blind")else 1 if name.endswith("_physical")else 0
        label=torch.as_tensor(codes[:,t].copy(),device="cuda")
        value=mats[torch.arange(n,device="cuda"),label,head]
        mask=torch.as_tensor(ok[:,t],device="cuda")
        k=value.masked_fill(~mask[:,None],torch.inf).argmin(-1)
        assert mask.gather(1,k).all()
        out.append(k)
    return torch.stack(out,1).reshape(n,len(METHODS),32,REPEAT).byte().cpu().numpy()
def choose(r,j,out):
    setup(63352);p=verify(DIR/"wiguard"/code(r,j))
    d=dict(np.load(p/"protected.npz"))
    idx,ok=bindings(d["mask"],d["blind"][:,0])
    h=observe(r,j,d["params"],d["plans"])
    v=issue(d["params"],d["plans"],idx,ok,h,load("joint","cuda"))
    np.savez(out/"selected.npz",ids=idx,actions=v,plans=d["plans"],params=d["params"])
    result(dict(root=r,j=j,n=len(idx),digest=checksum(h),choices=v.size))
def close():
    a=[json.loads((dep(code(r,j))/"result.json").read_text())for r,j in nodes()]
    result(dict(n=sum(v["n"]for v in a),choices=sum(v["choices"]for v in a),methods=METHODS))
def plan():
    q={code(r,j):Task("mx_wiread.py",(r,j),files=F+(DIR/"wiguard"/code(r,j)/"done.json",),gpu=4700)for r,j in nodes()}
    q["summary"]=Task("mx_wiread.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:choose(int(sys.argv[1]),int(sys.argv[2]),Path(os.environ["MX_OUT"]))
