"""First-principles checks on a development mini-batch, not an independent review."""
import torch
from p15_data import read
from p15_train import prepare,branch_slice,schedule,STEPS,SEEDS
from fork.p15_world import WorldFork,BASE,ABLATIONS,inputs,supervision,objective,costs


def run(device="cuda"):
    torch.set_num_threads(1)
    torch.manual_seed(5519)
    for seed in SEEDS:
        ix,p=schedule(seed)
        assert len(ix)==STEPS and (p[:,:,0]==0).all()
        assert ix.ravel().size==8192*(STEPS//256)
    d={k:torch.as_tensor(v[:6],device=device) for k,v in next(read("train",True)).items()}
    x,y=inputs(d),supervision(d)
    tampered={k:v.clone() for k,v in d.items()}
    for k in ("state_y","params_y","truth","future_y","ref"):
        tampered[k].fill_(torch.nan)
    held=d["rx"][...,4]!=0
    tampered["rx"][...,1][held]=torch.nan
    tampered["A"].masked_fill_(held[:,None,-120:,None,None],torch.nan)
    tampered["innovation"].masked_fill_(held[:,None,-120:,None],torch.nan)
    for a,b in zip(x.values(),inputs(tampered).values()):
        torch.testing.assert_close(a,b)
    signed=12*torch.tanh(x["influence"].sum(-1)/12)
    error=float((signed-d["signed"]).abs().max())
    assert error<.01,error
    for kind in BASE+ABLATIONS:
        model=WorldFork("1440k",kind).to(device)
        pred=model(x)
        loss=objective(pred,y,kind)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if kind=="fork":
            # Is there a path from the trajectory loss through state and transition?
            model.zero_grad(set_to_none=True)
            result=model(x)
            grad=torch.autograd.grad((result[0]*result[-1][:,:,None,None]).sum(1).square().mean(),
                    (result[2],result[3],model.evolve[2].weight,model.input.weight))
            assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grad)
        with torch.no_grad():
            order=[0,13,7,13,42,1]
            out=model(branch_slice(x,order))
            torch.testing.assert_close(out[0],pred[0][:,:,order],rtol=2.e-5,atol=2.e-4)
            torch.testing.assert_close(out[-1],pred[-1])
            same=pred[0].reshape(6,4,7,7,200)[...,:18]
            assert (same-same[:,:,:,:1]).abs().max()<.0005
            future=dict(x)
            future["ev"]=x["ev"].clone()
            future["ev"][:,:,2,8:]+=.8
            altered=model(future)[0]
            torch.testing.assert_close(altered[:,:,:,:80],pred[0][:,:,:,:80])
            assert (altered[:,:,2,80:]-pred[0][:,:,2,80:]).abs().max()>.0001
            assert torch.isfinite(costs(pred[0],pred[-1],y["ref"])).all()
        print(kind,"PASS",round(float(loss.detach()),4),flush=True)
    print("masked labels, invalid packets, exact signed error mrad",error)


if __name__=="__main__":
    run()
