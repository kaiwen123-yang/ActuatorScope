"""Active information policy. Legal packet histories in, immutable action and pulse decisions out."""
import sys
import time
import numpy as np
from scipy.special import ndtr
import torch as t

from core38 import D, read, write, sha, signed, save, load
from base37 import SCALE, SIGMA
import planner38 as plan
import bank37 as bank
import fit37
import feedback37 as fb
from value38 import OUT, GROUPS, CUTS, VERSIONS, input_file


def bound(gain,w,mu):
    """Model-relative upper bound for two actions and finite supports."""
    assert np.min(w)>=0
    np.testing.assert_allclose(w.sum(1),1.,atol=2e-6,rtol=0.)
    pos,neg = w*np.maximum(gain,0.),w*np.maximum(-gain,0.)
    a,b = pos.sum(1),neg.sum(1)
    importance = np.minimum(a,b)
    norm = pos[:,:,None]*neg[:,None,:]/np.maximum(a*b,1.e-300)[:,None,None]
    gap = (mu[:,:,None]-mu[:,None,:])/SIGMA
    length = np.sqrt((gap*gap).sum(-1).cumsum(-1))
    val = np.einsum("bij,bijh->bh",norm,2.*ndtr(.5*length)-1.)
    u = importance[:,None]*np.column_stack((np.zeros(len(a)),val[:,np.array(CUTS[1:])-1]))
    assert (u>=-1e-12).all() and (u<=importance[:,None]+1e-10).all()
    assert (np.diff(u,axis=1)>=-1.e-10).all()
    return u,importance


def worlds(obj,name,actions):
    """Return individual trajectories before computing a gain. No true future commands."""
    n,a,h = actions.shape
    dual = name=="full"
    if dual:
        state = plan.joint37.query.Query.tile(obj.state,a)
        tile = lambda x:x[:,None].expand(-1,a,-1,*x.shape[2:]).flatten(0,2)
        cmds = bank.tensor(actions).flatten(0,1).repeat_interleave(2,0)
        ref = bank.roll(tile(obj.xs),tile(obj.ms),fb.tiles(obj.delay,a*2),cmds[:,None])[0][:,0]
        model = obj.simulator()
        scale = cmds.new_tensor(SCALE)
        ys = []
        for j in range(h):
            state,y = model.advance_worlds(state,cmds[:,j:j+1]/.08,ref[:,j]/scale)
            ys.append(y*scale)
        seq = t.stack(ys,2).unflatten(0,(n,a,2)).flatten(2,3)
        weight = obj.mass.flatten(1)
    else:
        cmd = bank.tensor(actions)
        ref,_ = bank.roll(obj.xs,obj.ms,obj.delay,cmd)
        if obj.model is None:
            seq,weight = ref.transpose(2,3),obj.state[0]
        else:
            feat = t.cat((cmd[...,None]/.08,(ref/cmd.new_tensor(SCALE)).flatten(-2)),-1)
            if obj.model.separate:
                seq = obj.model.scenarios(obj.state,feat).transpose(2,3)*cmd.new_tensor(SCALE)
                weight = obj.model.forecast_weights(obj.state)
            else:
                seq = obj.model.roll_open(obj.state,feat)[:,:,None]*cmd.new_tensor(SCALE)
                weight = cmd.new_ones(n,1)
    assert seq.shape==(n,a,weight.shape[1],h,6)
    return seq.cpu().numpy().astype("d"),weight.cpu().numpy().astype("d")


def loss(y,ref):
    return 1000.*np.sqrt(((y[...,3]-ref[:,None,None])**2).mean(-1))


def choice(y,w,ref):
    # Only the post-prefix decision task enters predicted ordering.
    c = loss(y,ref)
    avg = (w*(c[:,0]-c[:,1])).sum(1)
    i,s = y[...,5],y[...,4]
    rms = lambda x:np.sqrt((x*x).mean(-1))
    load = np.stack([abs(i).max(-1),rms(i),abs(s).max(-1),rms(s)],-1)
    feasible = (np.sum(w[...,None]*(load[:,1]-load[:,0]),1)<=1e-7).all(-1)
    return avg,feasible


def forward(name,net,v,fit):
    # The function receives no prefix outcomes. The screen is fixed before measuring.
    q = plan.snapshot(name,net,v["commands"],v["packet"],fit)
    packets = []
    for p in range(2):
        init = np.repeat(v["schedule"][:,p:p+1],2,1)
        a = np.concatenate([init,v["plans"]],2)
        y,w = worlds(q,name,a)
        np.testing.assert_allclose(y[:,0,:,:8],y[:,1,:,:8],rtol=1e-5,atol=1e-5)
        c = loss(y,v["ref"])
        upper,capacity = bound(c[:,0]-c[:,1],w,y[:,0,:,:8,:3])
        obj = np.einsum("baw,bw->ba",c,w).min(1)
        g,ok = choice(y[:,:,:,8:],w,v["ref"][:,8:])
        packets.append((upper,capacity,obj,g,ok))
    high,opportunity,open_cost,val,valid = [np.stack(z,1)for z in zip(*packets)]
    screen = high[:,1]>(np.maximum(open_cost[:,1:]-open_cost[:,:1],0.)+.01)
    return dict(upper=high,opportunity=opportunity,cost=open_cost,screen=screen),val,valid


def later(name,net,v,fit,idx,k,seen):
    n = len(v["commands"])
    assert k in CUTS[1:] and seen.shape==(n,2,k,3)
    repeat = lambda a:np.repeat(a,2,axis=0)
    u = np.concatenate((v["commands"],v["schedule"][:,idx,:k]),1)
    r = np.concatenate((repeat(v["packet"]),seen.reshape(2*n,k,3)),1)
    obj = plan.snapshot(name,net,repeat(u),r,{a:repeat(b)for a,b in fit.items()})
    remaining = np.repeat(v["schedule"][:,idx:idx+1,k:],2,1)
    cmds = np.concatenate([remaining,v["plans"]],2)
    y,w = worlds(obj,name,repeat(cmds))
    return choice(y[:,:,:,8-k:],w,repeat(v["ref"][:,8:]))


@t.inference_mode()
def one(group,name,net):
    path = input_file(group)
    assert sha(path)==read(OUT/(group+".json"))["visible"]
    legal = load(path,"commands","packet","plans","schedule","ref")
    n = len(legal["commands"])
    f = OUT/(group+"_fit.npz")
    assert sha(f)==read(f.with_suffix(".json"))["sha"]
    fit = load(f)
    result,g0,ok0 = forward(name,net,legal,fit)
    # Only after the preceding rule has returned is a prefix sensor tape sliced.
    events = load(path,"new")["new"]
    gains = np.empty((n,2,2,len(CUTS)))
    admissible = np.zeros_like(gains,dtype=bool)
    gains[:,:,:,0],admissible[:,:,:,0] = g0[:,:,None],ok0[:,:,None]
    for j,k in enumerate(CUTS[1:],1):
        for policy in (0,1):
            value,mask = later(name,net,legal,fit,policy,k,events[:,policy,:,:k])
            gains[:,policy,:,j] = value.reshape(n,2)
            admissible[:,policy,:,j] = mask.reshape(n,2)
    result.update(tracking=gains>.01,filtered=(gains>.01)&admissible,gain=gains)
    assert not result["screen"][:,0].any()
    if name=="gru":
        assert not result["screen"].any() and not result["upper"].any()
    if group=="stationary":
        assert np.max(abs(gains[:,:,0]-gains[:,:,1]))<1.e-4
    return result


def prepare():
    fit37.motor.setup()
    for group in ("pilot",*GROUPS):
        x = load(input_file(group),"commands","packet")
        cal = fit37.calibration(x["commands"],x["packet"])
        f = OUT/f"{group}_fit.npz"
        save(f,**{"fit_"+k:v for k,v in cal.items()})
        write(f.with_suffix(".json"),dict(sha=sha(f),raw=sha(input_file(group))))
        print("fit",group,flush=True)


def run(name,seed,pilot=False):
    plan.frozen.setup()
    model = plan.make(name,seed)
    inputs,files = {},{}
    start = time.monotonic()
    for group in (("pilot",) if pilot else GROUPS):
        values = one(group,name,model)
        f = OUT/f"{group}_{name}_{seed}.npz"
        save(f,**values)
        inputs[group] = sha(input_file(group))
        files[group] = sha(f)
        print(name,seed,group,"locked",round(time.monotonic()-start,2),flush=True)
    if not pilot:
        write(OUT/f"{name}_{seed}.json",dict(files=files,inputs=inputs,code=signed(__file__,plan.__file__),
              estimator=plan.signature(name,seed),seconds=time.monotonic()-start))


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="check":
        for name,ss in VERSIONS.items():
            run(name,ss[0],True)
    else:
        run(sys.argv[1],int(sys.argv[2]))
