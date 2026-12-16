"""Offline audit: how much does each actuator query change the prior over history?"""
import torch
import numpy as np
from fork.data import tensors
from p12_gate import table


def physical(A,B,mode):
    # Shapes batch, worlds, packets, channels, parameters and batch, worlds, plans, steps, parameters.
    point = B if mode=="absolute" else B-B[:,:,:1]
    raw = A
    Bn = point.flatten(2,3)
    if mode in ("conditioned","rotate","signed"):
        X = A.flatten(2,3).double()*.1
        # Prior scale 10% per coordinate. Woodbury in the 4-D parameter space.
        precision = X.transpose(-1,-2)@X + torch.eye(4,device=A.device)
        solve = torch.linalg.solve(precision,X.transpose(-1,-2)).float()
        if mode=="rotate":
            Bn = Bn.roll(1,-1)
        influence = (.1*Bn@solve).reshape(*point.shape[:-1],A.shape[2],2)
        squared = influence.square().sum(-1)
        return squared,signed_response(influence)
    an = torch.nn.functional.normalize(raw.flatten(-2),dim=-1,eps=1e-6).reshape_as(A)
    bn = torch.nn.functional.normalize(Bn,dim=-1,eps=1e-6)
    score = (bn@an.flatten(2,3).transpose(-1,-2)).reshape(*B.shape[:-1],A.shape[2],2)
    return score.square().sum(-1),score


def signed_response(influence):
    return influence


def audit():
    torch.set_num_threads(1)
    device = "cuda"
    rx,_,_,_,r,A,B,_,base = tensors("validation",device,False)
    batches = []
    for start in range(0,len(rx),32):
        sl = slice(start,start+32)
        a,b = A[sl],B[sl]
        mask = rx[sl,:,4].bool()
        assert not a.masked_select(mask[:,None,:,None,None]).any()
        direction = b[:,:,1:]-b[:,:,:1]
        active = direction.norm(dim=-1)>1e-4
        ratio = direction.norm(dim=-1)/(b[:,:,1:].norm(dim=-1)+1e-4)
        abs_score = physical(a,b,"absolute")[0]
        logits = (.45*torch.log(abs_score+1e-6)).masked_fill(mask[:,None,None,None,:],-1e4)
        p = torch.nn.functional.pad(logits,(0,1)).softmax(-1)
        old = p[:,:,1:]
        distance = (old-p[:,:,:1]).abs().sum(-1)*.5
        def stats(d):
            return d[active].double().cpu().numpy()
        columns = [stats(x) for x in (ratio,distance,old[...,-1],1/old.square().sum(-1))]
        for name in ("relative","conditioned"):
            sc,sgn = physical(a,b,name)
            s = sc[:,:,1:]
            if name=="relative":
                w = torch.nn.functional.pad((.45*torch.log(1e-6+s)).masked_fill(mask[:,None,None,None,:],-1e4),(0,1)).softmax(-1)
            else:
                w = torch.nn.functional.pad(s,(0,1),value=1.)
                w = w/w.sum(-1,keepdim=True)
            columns += [stats((w-old).abs().sum(-1)*.5),stats(w[...,-1]),stats(1/w.square().sum(-1))]
        batches.append(np.column_stack(columns))
    all_values = np.concatenate(batches)
    rows = []
    for k,x in zip(("direction_ratio","prior_TV_from_anchor","prior_null","prior_neff",
                    "relative_TV_from_old","relative_null","relative_neff",
                    "conditioned_TV_from_old","conditioned_null","conditioned_neff"),all_values.T):
        rows.append(dict(metric=k,parents=128,histories=1024,total_queries=1024*4*6*20,
                     active_queries=len(x),mean=x.mean(),p10=np.quantile(x,.1),p50=np.median(x),
                     p90=np.quantile(x,.9),below_001=(x<.01).sum(),below_005=(x<.05).sum()))
        print(k,len(x),np.median(x),np.quantile(x,.9),flush=True)
    table("prior",rows)


if __name__=="__main__":
    audit()
