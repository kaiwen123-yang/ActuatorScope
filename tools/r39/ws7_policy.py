"""The first 4 packets choose braking 6..8. Only packets 1..7 choose braking 9..12.
Only the already committed paths generate observations in each trajectory. Stop selection uses at most packet 11."""
from ws7_grid import (PRE,K,GRID,INDEX,NOISE,packets,stamp,torch,cuda,np,triple,REPEAT)
from mx_wwissue import forecast,probability
METHODS=("joint","physics")
RULES=("direct","look","bound","late_price")
LABELS=("restricted_fixed","restricted")+tuple(method+s for method in RULES for s in ("_fixed","_late","_seven",""))
ALL=("old",)+tuple(k+"_"+q for k in METHODS for q in LABELS)
def posterior(P,packet,mean):
    dev=cuda(np.tile(NOISE,packet.shape[-1]//2))
    dist=((mean-packet[:,:,None])/dev).square().sum(-1)
    return (P.clamp_min(1.e-200).log()-.5*dist).softmax(-1)
def integrate(P,mu,table,valid,draws=16):
    # min over decisions *after* the observed packet. Column normalization preserves constants.
    kernel=probability(mu,draws)
    score=[]
    for i in range(0,len(P),4):
        s=slice(i,i+4)
        a=kernel[s,...,None]*table[s,None]
        q=P[s]@a.transpose(1,2).flatten(2)
        b=q.reshape(len(a),P.shape[1],kernel.shape[1],table.shape[-1])
        b=b.masked_fill(~valid[s,None,None],torch.inf)
        score.append(b.amin(-1).sum(-1))
    return torch.cat(score)
def value(P,H,C,valid):
    # Four proposals for the initial brake, all using the same 27 physical interpretations.
    blind=[];cost=[];lower=[];late=[];stops=[];gap=0.
    for i in range(7):
        mask=valid[:,i].flatten(1)
        V=C[:,:,i].flatten(2)
        q=(P@V).masked_fill(~mask[:,None],torch.inf)
        G=q.amin(-1);I=q.argmin(-1)
        U=V.masked_fill(~mask[:,None],1.e4)
        best=(P@U.amin(-1,keepdim=True)).squeeze(-1)
        allowed=mask.any(-1)[:,None]
        best=best.masked_fill(~allowed,torch.inf)
        signal=H[:,:,i,0,8:14]/cuda(np.tile(NOISE,3))
        # To improve over the global blind solution a brake must pass the full-information lower bound.
        blind.append(G);lower.append(best);stops.append(I+49*i)
        cost.append((signal,V,mask))
    B=torch.stack(blind,-1);L=torch.stack(lower,-1)
    # Ties use the original first-brake order. Never discard a candidate that can improve by >1e-9.
    limit=B.amin(-1)
    assert torch.isfinite(limit).all()
    for i,(mu,V,mask)in enumerate(cost):
        ok=mask.any(-1)
        val=B[...,i].clone()
        good=ok&(L[...,i]<limit-1.e-9).any(1)
        optimistic=val.clone()
        if good.any():
            q=integrate(P[good],mu[good],V[good],mask[good])
            e=V[good].masked_fill(~mask[good,None],1.e4).reshape(-1,27,7,7).amin(-1)
            alt=mask[good].reshape(-1,7,7).any(-1)
            q2=integrate(P[good],mu[good],e,alt)
            gap=max(gap,float((q-val[good]).max()),float((q2-q).max()),float((L[good,:,i]-q2).max()))
            val[good]=q;optimistic[good]=q2
        cost[i]=val;late.append(optimistic)
    V=torch.stack(cost,-1);O=torch.stack(late,-1)
    U=torch.stack(stops,-1)
    assert gap<1.e-7
    # Only first brake is committed. Its blind minimizer is preserved for the reading-mask control.
    best=B.argmin(-1)
    def pick(vals):
        j=vals.argmin(-1)
        choice=torch.where(vals.gather(-1,best[...,None]).squeeze(-1)-vals.amin(-1)>1.e-9,j,best)
        return U.gather(-1,choice[...,None]).squeeze(-1)
    choices=[pick(k)for k in (B,V,L,O)]
    assert all(valid.flatten(1).gather(1,a).all()for a in choices)
    return choices,gap
def restrict(P,C,valid):
    j=torch.arange(7,device="cuda")
    table=C[:,:,j,j].flatten(2)
    allow=valid[:,j,j].flatten(1)
    v=(P@table).masked_fill(~allow[:,None],torch.inf).argmin(-1)
    return (v//7)*56+v%7
def second(P,H,C,mask,z,o):
    n=len(P);ids=torch.arange(n,device="cuda")[:,None]
    i=z//49
    J=H[ids,:,i,0,8:14];p=posterior(P,o,J)
    # shape [n,256,27,49]. Every candidate shares the same already committed first brake.
    V=C[ids,:,i].flatten(-2)
    ok=mask[ids,i].flatten(-2)
    risk=(p[:,:,None]@V).squeeze(2).masked_fill(~ok,torch.inf)
    y=i*49+risk.argmin(-1)
    assert mask.flatten(1).gather(1,y).all()and torch.equal(i,y//49)
    return y,p
def stop(P,H,C,mask,z,obs):
    ids=torch.arange(len(P),device="cuda")[:,None]
    i=z//49;j=(z//7)%7
    u=H[ids,:,i,j,14:];p=posterior(P,obs,u)
    V=C[ids,:,i,j]
    allowed=mask[ids,i,j]
    scores=(p[:,:,None]@V).squeeze(-2).masked_fill(~allowed,torch.inf)
    q=(z//7)*7+scores.argmin(-1)
    assert torch.equal(q//7,z//7) and mask.flatten(1).gather(1,q).all()
    return q
def selected(pre,settings,H,C,mask,first,net,k):
    P=forecast(k,net,cuda(settings).float(),cuda(pre).float(),first.flatten(1,2).float(),H[:,:,0,0,:8].float()).double()
    q,gap=value(P,H,C,mask)
    return P,[restrict(P,C,mask),*q],gap
def responses(P,H,C,mask,locked,h,e):
    n=len(h);ordered=[];info=[]
    for i,z in enumerate(locked):
        b=(z//49).reshape(n,1,32,8)
        packet=stamp(h,e,b)[:,0].flatten(1,2)
        y,p=second(P,H,C,mask,z,packet)
        ordered.append(z);info.append(p)
        for v in ((z,y)if i else (z,)):
            if v is y:ordered.append(v)
            a=((v//7)%7).reshape(n,1,32,8)
            late=stamp(h,e,b,a)[:,0].flatten(1,2)
            ordered.append(stop(p,H,C,mask,v,late))
    assert len(ordered)==len(LABELS)
    # Exchanging message sources remains an offline diagnosis. Both corresponding histories are sealed.
    cross=[]
    for first in (1,2):
        z=locked[first];b=z//49
        for source in (1,2):
            post=info[source]
            ids=torch.arange(n,device="cuda")[:,None]
            V=C[ids,:,b].flatten(-2);ok=mask[ids,b].flatten(-2)
            risk=(post[:,:,None]@V).squeeze(2).masked_fill(~ok,torch.inf)
            v=b*49+risk.argmin(-1)
            if first==source:assert torch.equal(v,ordered[LABELS.index(RULES[first-1]+"_seven")])
            cross.append(v)
    return torch.stack(ordered,1),torch.stack(cross,1)
@torch.no_grad()
def decide(d,allow,r,h,net):
    X=d["params"];p=PRE[d["pre"]];n=len(p)
    H,V=triple(X,p,GRID,40)
    C=V[...,0];m=torch.as_tensor(allow,device="cuda")
    sim,errors=packets(r,h,d)
    t4=stamp(sim,errors)
    results=[];extra=[];gaps=[]
    for k in METHODS:
        q,plans,e=selected(p,X,H,C,m,t4,net if k=="joint"else [],k)
        y,z=responses(q,H,C,m,plans,sim,errors)
        results.append(y);extra.append(z);gaps.append(e)
    dec=torch.cat(results,1)
    assert m.flatten(1).gather(1,dec.flatten(1)).all()
    at=torch.stack(extra,1)
    return dict(program=dec.reshape(n,-1,32,8).cpu().numpy().astype("i2"),
      diagnosis=at.reshape(n,2,2,2,32,8).cpu().numpy().astype("i2")),max(gaps)
