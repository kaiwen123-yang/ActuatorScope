"""Value gate at the third packet. No actual packet from the priced observation channel enters that choice."""
from ye_price import (PF,PRE,GRID,NOISE,cuda,noise,forecast3,forecast,posterior,prepare,prices,late,future,BACKENDS,NAMES,
       checksum,DENSE,load,decide,BMARK,OLD,moments)
from mx_yimask import (MF,STEP,COUNT,which,source as fresh,grid,ROOTS,pieces,setup,
     DIR,verify,Task,result,dep,np,torch,Path,os,sys,json,time,export)
from mx_flow import TOP
from mx_yemask import source as prior,ROOTS as FIRST
ROUTES=("r010","r000","r003","r030","gate001","gate01","repeat","strict")
DRAWS=(16,64)
EF=tuple(dict.fromkeys(PF+MF+("mx_yimask.py","mx_yiprep.py","mx_yeact.py","mx_yegrade.py","yi_decide.py",
    DIR/"yegrade/summary/done.json",DIR/"yimask/summary/done.json",TOP/"experiments/r39/yi_protocol.md")))
def blocks():return [(r,j)for r in (*FIRST,*ROOTS)for j in range(0,COUNT,4*STEP)]
def assets(r,j):
    return tuple(DIR/k/which(r,j)/"done.json"for k in (("yeprep","yemask","yeact")if r in FIRST else ("yiprep","yimask")))
def inputs(r,j,h):
    paths=assets(r,j)
    d=(prior if r in FIRST else fresh)(r,j,h)
    a=dict(np.load(verify(paths[1].parent)/(which(r,h)+".npz")))
    return d,a["mask"]
def charge(P,mu,cost,valid,nodes):
    # P [b,m], mu [b,m,4], centered in sensor-noise units. Integration does not know the future draw.
    d=mu[:,:,None]-mu[:,None]
    ll=-.5*d.square().sum(-1)[:,:,None]-torch.einsum("bijd,ld->bilj",d,nodes)
    prob=(ll+P.clamp_min(1.e-200).log()[:,None,None]).softmax(-1)
    q=prob@cost[:,None]
    choice=q.masked_fill_(~valid[:,None,None,:],torch.inf).argmin(-1)
    return cost.gather(-1,choice).mean(-1)
def inspect(P,H,C,valid,order,N=256,seed=66501):
    direct,same,active=order
    ids,cols=torch.where(same!=active)
    out=torch.zeros((*P.shape[:2],2),device=P.device,dtype=torch.float64)
    if not len(ids):return out
    h=H[:,:,:,0,6:10].transpose(1,2)/cuda(np.tile(NOISE,2))
    p=np.random.default_rng(seed).normal(size=(N//2,4))
    draws=cuda(np.vstack((p,-p)))
    # Same integration draws within each pair; entirely independent from both planning and actual measurements.
    for start in range(0,len(ids),28):
        ii=ids[start:start+28];gg=cols[start:start+28];w=P[ii,gg]
        def val(plan):
            ix=plan[ii,gg]
            return charge(w,h[ii,ix],C[ii,:,ix],valid[ii,ix],draws)
        gain=val(same)-val(active)
        avg=(w*gain).sum(-1)
        sd=((gain-avg[:,None]).square()*w).sum(-1).sqrt()
        out[ii,gg]=torch.stack((avg,sd),-1)
    return out
def screen(D,A,X,x):
    # Only pre-measurement posterior, candidate ids and integrated expectations.
    value=X[...,0];sd=X[...,1]
    active=A[1]!=A[2]
    same=(D[2]==A[2])&(D[1]==A[1])
    goals=[value>r*sd for r in (.1,0.,.03,.3)]
    goals.extend([x[...,1]>.001,x[...,1]>.01,same,(value>.1*sd)&same])
    y=torch.stack(goals,-1)&active[...,None]
    assert (y[...,0]<=y[...,2]).all()and (y[...,2]<=y[...,1]).all()and (y[...,3]<=y[...,0]).all()
    return y
def programs(d,v,r,h,net):
    n=len(v);x=d["params"]
    H,Z=grid(d,GRID,40);C=Z[...,0].flatten(3)
    valid=torch.as_tensor(v,device="cuda")
    w,e=noise(r,h,n)
    live=grid(d,w,DENSE)[0]
    obs=(live[:,:,0,0,None,:8]+e[...,:8]).flatten(1,2)
    P=forecast3(H,obs[:,:,:6]);shape=prepare(P,C,valid)
    selected=[];costs=[];gaps=[]
    for nodes in DRAWS:
        q,a,err,_=prices(P,H,C,valid,shape,5,nodes)
        selected.append(q);costs.append(a);gaps.append(err)
    X=inspect(P,H,C,valid,selected[1])
    second=inspect(P,H,C,valid,selected[1],128,66502)
    flags=screen(*selected,X,costs[1]);alternate=screen(*selected,second,costs[1])
    last,g,gap,_=prices(P,H,C,valid,shape,7,16);gaps.append(gap)
    # Now consume the fourth and fifth (or seventh) reports only after the first two levels are locked.
    P4=[posterior(P,obs[...,6:8],H[:,None,:,0,0,6:8]),
        forecast("joint",net,cuda(x).float(),cuda(PRE[d["pre"]]).float(),obs.float(),H[:,:,0,0,:8].float()).double()]
    decisions=[];blind=[];digests=[]
    for t,u in zip((5,5,7),[*selected,last]):
        b,a=late(P4,H,C,valid,u,live,e,t)
        z=torch.stack(u,-1)
        assert torch.equal(b[:,:,:,:3]//49,z[:,:,None,:].expand(-1,-1,2,-1))
        decisions.append(b);blind.append(z*49+shape[1].gather(2,z));digests.append(checksum(a))
    z=torch.stack(decisions,2);b=torch.stack(blind,2)
    assert valid.flatten(1).gather(1,z.flatten(1)).all()and valid.flatten(1).gather(1,b.flatten(1)).all()
    old=v.reshape(n,7,7,7,7)[np.arange(n),d["pre"]%7]
    ref=decide(d,old,r,h,net)[0]["program"]
    ref=ref[:,[OLD.index(k)-1 for k in BMARK]].reshape(n,len(BMARK),256).transpose(0,2,1)
    labelled=dict(issued=z.cpu().numpy().astype("i2"),first=b.cpu().numpy().astype("i2"),
        gate=flags.cpu().numpy(),repeat_gate=alternate.cpu().numpy(),risk=X.cpu().numpy(),check=second.cpu().numpy(),
        gain=torch.stack(costs,2).cpu().numpy(),initial=(ref+343*(d["pre"]%7)[:,None,None]).astype("i2"))
    return labelled,dict(h3=checksum(obs[...,:6]),h4=checksum(obs),future=digests,gap=max(gaps),checks=0)
def replay(old,x):
    pairs=((old["issued"][:,:,1],x["issued"][:,:,0]),(old["issued"][:,:,3],x["issued"][:,:,2]),
        (old["committed"][:,:,1],x["first"][:,:,0]),(old["committed"][:,:,3],x["first"][:,:,2]),(old["locked"],x["initial"]))
    for a,b in pairs:np.testing.assert_array_equal(a,b)
    return sum(a.size for a,b in pairs)
