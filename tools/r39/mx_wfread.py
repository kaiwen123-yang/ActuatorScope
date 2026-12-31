"""Select remaining commands from arrived packets only. Every scored arm is locked and signed first."""
from mx_wfprice import (COST,STEP,N,ROOTS,nodes,code,PRE,NOMINAL,GRID,read,setup,load,forecast,
       Task,DIR,verify,dep,result,np,torch,export,Path,os,sys,json,cuda)
from we_bank import bank,K
from wf_sim import acquire,COUNT,REPEAT
import hashlib
SLOT=("old","pD","pA","D","A","Q","bD","bA","bQ")
# label, preparation id, posterior. A = neural preparation, Q = physical preparation.
METHODS=(("old",0,"old"),("pair_direct",1,"pair"),("pair_active",2,"pair"),
     ("direct_blind",3,"blind"),("direct",3,"joint"),("direct_physics",3,"physics"),
     ("active_blind",4,"blind"),("active",4,"joint"),("active_physics",4,"physics"),
     ("nodiff",4,"nodiff"),("nocross",4,"nocross"),("recurrent",4,"recurrent"),("raw",4,"raw"),
     ("physics",5,"physics"),("physics_joint",5,"joint"),("physics_blind",5,"blind"),
     ("buffer_direct",6,"joint"),("buffer_active",7,"joint"),("buffer_direct_physics",6,"physics"),
     ("buffer_physics",8,"physics"))
KEYS=tuple(v[0]for v in METHODS)
LEARN=("joint","nodiff","nocross","recurrent","raw")
RF=COST+("wf_sensor.cu","wf_sim.py","mx_wfread.py",DIR/"wfprice/summary/done.json")
def select(table,picks):
    n=len(picks)
    d=picks[:,:,0].astype(int);base=table["parent"];ix=np.arange(n)
    schedule=np.empty((n,len(SLOT)),int);tail=np.empty_like(schedule)
    approved=np.zeros((n,len(SLOT),49),bool)
    old=table["old"]
    schedule[:,0]=old;tail[:,0]=old%7;approved[ix,0,tail[:,0]]=True
    for g,(label,z)in enumerate(((0,0),(0,d[:,0]),(1,0),(1,d[:,1]),(1,d[:,2]),
                   (2,0),(2,d[:,3]),(2,d[:,4])),1):
        assert (np.asarray(z)<=table["possible"][:,label]).all()
        address=(ix,label,z)
        schedule[:,g]=table["slot"][address];tail[:,g]=table["blind"][address]
        approved[:,g]=table["valid"][address]
    assert np.take_along_axis(approved,tail[...,None],2).all()
    return base,schedule,tail,approved
def checksum(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
@torch.no_grad()
def issue(settings,committed,signals,blind,eligible,models):
    n=len(settings);signals=signals.reshape(n,len(SLOT),COUNT*REPEAT,8)
    features,state,y=bank(settings,committed,GRID,40)
    ok=torch.as_tensor(eligible,device="cuda")
    static=torch.as_tensor(blind,device="cuda")
    ix=torch.arange(n,device="cuda")
    output=[];estimates=[]
    for name,m,head in METHODS:
        if head in ("blind","old"):
            ids=static[:,m,None].expand(-1,COUNT*REPEAT)
            values=state[:,m].mean(1,keepdim=True).expand(-1,COUNT*REPEAT,-1)
        else:
            weight=forecast(head,models.get(head,[]),cuda(settings).float(),cuda(committed[:,m]).float(),
                            signals[:,m].float(),features[:,m].float()).double()
            assert (weight>=0.).all()and (weight.sum(-1)-1.).abs().max()<1.e-5
            cost=weight@y[:,m,:,:,0]
            ids=cost.masked_fill(~ok[:,m,None],torch.inf).argmin(-1)
            values=weight@state[:,m]
        assert ok[:,m].gather(1,ids).all()
        output.append(ids.reshape(n,COUNT,REPEAT))
        estimates.append(values.reshape(n,COUNT,REPEAT,8).float())
    choice=torch.stack(output,1)
    assert (choice>=0).all()and(choice<49).all()
    for a,b in (("direct","active"),("direct_physics","physics"),("buffer_direct","buffer_active")):
        l=KEYS.index(a);h=KEYS.index(b)
        u=METHODS[l][1];v=METHODS[h][1]
        same=(committed[:,u]==committed[:,v]).all(1)&(eligible[:,u]==eligible[:,v]).all(1)
        if same.any():assert torch.equal(choice[same,l],choice[same,h])
    return choice.byte().cpu().numpy(),torch.stack(estimates,1).cpu().numpy()
def run(r,j,out):
    setup(62963)
    t=read(r,j)
    f=verify(DIR/"wfprice"/code(r,j))
    with np.load(f/"choices.npz")as d:
        np.testing.assert_array_equal(t["parent"],d["settings"])
        params,plans,blind,mask=select(t,d["picks"])
    pre=PRE[plans];obs=acquire(r,j,params,pre)
    # No real state, cost label, world index or noise seed is given to issue().
    choice,state=issue(params,pre,obs,blind,mask,{k:load(k,"cuda")for k in LEARN})
    assert np.isfinite(state).all()
    np.savez(out/"decisions.npz",params=params,plans=plans,tail=choice,est=state,eligible=mask,blind=blind)
    result(dict(root=r,first=j,n=len(params),digest=checksum(obs),actions=int(choice.size),methods=len(METHODS),
                 prefix_only=len(plans)*len(SLOT)*COUNT,legal_forecasts=len(plans)*len(SLOT)*len(GRID)*49))
def close():
    meta=[]
    for r,j in nodes():
        a=json.loads((dep(code(r,j))/"result.json").read_text())
        assert a["first"]==j and a["root"]==r and a["n"]==STEP;meta.append(a)
    result(dict(n=len(meta)*STEP,signatures=len(meta),slots=SLOT,methods=KEYS,draws=REPEAT,conditions=COUNT,
        decisions=sum(v["actions"]for v in meta),predictions=sum(v["legal_forecasts"]for v in meta)))
def plan():
    jobs={code(r,j):Task("mx_wfread.py",(r,j),files=RF+tuple(DIR/g/code(r,j)/"done.json"for g in ("wfprice","wfsearch")),gpu=5800)for r,j in nodes()}
    jobs["summary"]=Task("mx_wfread.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:run(int(sys.argv[1]),int(sys.argv[2]),Path(os.environ["MX_OUT"]))
