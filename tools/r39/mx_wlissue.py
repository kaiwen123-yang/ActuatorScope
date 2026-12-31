"""Commit only the stop segment on the eleventh packet; never apply information retrospectively."""
from mx_wlprice import FILE,ROLES,which,blocks,verify,DIR,np,torch,Task,dep,result,export,Path,os,sys,json
from mx_wiread import observe,REPEAT
from mx_wfread import setup,forecast,load,bank,checksum,cuda
from we_bank import GRID,PRE,K,NOISE
from wl_feedback import sensor,continuation
import time
# Name, preparation, readout, late posterior update.
SPECS=(("old",0,"blind",False),
 ("original_D",1,"joint",False),("original_A",2,"joint",False),
 ("fallback_D",3,"joint",False),("fallback_A",4,"joint",False),
 ("dense_D",5,"joint",False),("dense_A",6,"joint",False),
 ("replan_D",7,"joint",False),("replan_A",8,"joint",False),
 ("replan_D0",7,"blind",False),("replan_A0",8,"blind",False),
 ("replan_Dphys",7,"physics",False),("replan_Aphys",8,"physics",False),
 ("replan_Anodiff",8,"nodiff",False),("replan_Anc",8,"nocross",False),
 ("replan_Agru",8,"recurrent",False),("replan_P",9,"physics",False),
 ("update_D",7,"joint",True),("update_A",8,"joint",True),
 ("update_Dphys",7,"physics",True),("update_Aphys",8,"physics",True))
KEYS=tuple(q[0]for q in SPECS)
LEARN=("joint","nodiff","nocross","recurrent")
F=tuple(dict.fromkeys(FILE+("wf_sensor.cu","wf_sim.py","mx_wiread.py","mx_wfread.py","wl_feedback.py","mx_wlissue.py",
      DIR/"wlprice/summary/done.json")))
def choose(p,cost,valid):
    rank=(p@cost).masked_fill(~valid,torch.inf)
    picked=rank.argmin(-1)
    assert torch.isfinite(rank.amin(-1)).all()
    return picked
def design_table(d):
    x=d["params"];p=PRE[d["plans"]];n=len(x);m=len(GRID)
    first,st,y=bank(x,p,GRID,40)
    worlds=np.broadcast_to(GRID,(n,m,5)).copy()
    coef=np.broadcast_to(K[None,None,None,:7,0],(n,len(ROLES),m,7)).copy()
    seq=sensor(x,worlds,p,coef,40)
    assert abs(seq[...,:8]-first[:,:,:,None,:]).max()<1.e-10
    return dict(x=x,pre=p,first=first,seq=seq[...,8:],cost=y[...,0],state=st,mask=torch.as_tensor(d["valid"],device="cuda"),
        blind=torch.as_tensor(d["blind"],device="cuda"))
@torch.no_grad()
def decide(t,obs,nets):
    n=len(obs);a=obs.flatten(2,3).float()
    cache={};choices=[];posterior={}
    for k,b,name,update in SPECS:
        if (b,name)not in cache:
            if name=="blind":
                chosen=t["blind"][:,b,None].expand(-1,a.shape[2])
                P=torch.ones((n,a.shape[2],27),device="cuda",dtype=torch.float64)/27.
            else:
                P=forecast(name,nets.get(name,[]),cuda(t["x"]).float(),cuda(t["pre"][:,b]).float(),
                    a[:,b],t["first"][:,b].float()).double()
                chosen=choose(P,t["cost"][:,b],t["mask"][:,b,None])
            cache[b,name]=chosen
            posterior[b,name]=P
        choices.append(cache[b,name])
    return torch.stack(choices,1).reshape(n,len(SPECS),-1,REPEAT),posterior
def revise(t,h,initial,posterior):
    n=len(initial);allchoices=initial.clone()
    braking=cuda(K[:,0])
    ids=torch.arange(n,device="cuda")[:,None]
    a=torch.as_tensor(NOISE.tolist()*7,dtype=torch.float64,device="cuda")
    for i,(key,b,kind,late)in enumerate(SPECS):
        if not late:continue
        prior=posterior[b,kind]
        m=braking[initial[:,i].flatten(1)]
        idx=torch.round(2.*(m+1.5)).long()
        predicted=t["seq"][:,b].transpose(1,2)[ids,idx]
        x=h[:,i].flatten(1,2)[...,8:]
        # Conditional update uses seven new measurements and only the selected physical inputs.
        sq=((x[:,:,None]-predicted)/a).square().sum(-1)
        prob=(prior.clamp_min(1.e-200).log()-.5*sq).softmax(-1)
        valid=t["mask"][:,b,None]&(braking[None,None,:]==m[:,:,None])
        answer=choose(prob,t["cost"][:,b],valid)
        assert torch.equal(braking[answer],m)
        allchoices[:,i]=answer.reshape(n,-1,REPEAT)
    return allchoices
def run(r,j,out):
    setup(63373);start=time.perf_counter()
    d=dict(np.load(verify(DIR/"wlprice"/which(r,j))/"plans.npz"))
    t=design_table(d)
    h=observe(r,j,t["x"],d["plans"])
    plans,posterior=decide(t,h,{k:load(k,"cuda")for k in LEARN})
    source=np.array([v[1]for v in SPECS])
    r0=t["pre"][:,source];brake=K[plans.cpu().numpy(),0]
    signals=continuation(t["x"],r0,brake,r,j)
    assert torch.equal(signals[...,:8],h[:,source])
    final=revise(t,signals,plans,posterior)
    updated=(final!=plans).sum((0,2,3)).cpu().numpy()
    assert all(l or not updated[k]for k,(*_,l)in enumerate(SPECS))
    np.savez(out/"issued.npz",initial=plans.byte().cpu().numpy(),answer=final.byte().cpu().numpy(),changed=updated)
    result(dict(root=r,first=j,n=len(h),earlier=checksum(h),later=checksum(signals),actions=plans.numel(),
           seconds=time.perf_counter()-start,peak_memory=torch.cuda.max_memory_allocated()/1.e6))
def close(out):
    meta=[];rows=[]
    for r,j in blocks():
        p=dep(which(r,j));meta.append(json.loads((p/"result.json").read_text()))
        rows.append(np.load(p/"issued.npz")["changed"])
    updated=np.sum(rows,0)
    result(dict(n=sum(q["n"]for q in meta),methods=len(SPECS),actions=sum(q["actions"]for q in meta),
           revisions={k:int(updated[i])for i,(k,_,_,s)in enumerate(SPECS)if s},peak_mb=max(q["peak_memory"]for q in meta)))
def plan():
    q={which(r,j):Task("mx_wlissue.py",(r,j),files=F+(DIR/"wlprice"/which(r,j)/"done.json",),gpu=6400)for r,j in blocks()}
    q["summary"]=Task("mx_wlissue.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
