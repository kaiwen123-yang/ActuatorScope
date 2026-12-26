"""Lock P1 and P2 predictions from visible histories. No access to RK4 labels."""
import sys
import time
from pathlib import Path
import numpy as np
import torch as t

from core38 import D, DOC, P1, SEEDS, SPEC, UNSEEN, read, save, write, checked, physical, raw, sha, signed
import model38 as new
import feedback37 as fb
import bank37 as bank
import laws37
import fresh_predict37 as old
import mpc37

HELD = tuple(laws37.Law("U"+str(j+1),*v) for j,v in enumerate(UNSEEN))
MODELS = {k:SEEDS for k in new.METHODS}
MODELS.update(port=SEEDS,gru37=SEEDS,full=SEEDS,equal=(5011,5012,5013),cloud=(0,))
PAIRS = [(k,s) for k,v in MODELS.items() for s in v]
PRE = D/"pred"
SCORE = D/"results"


def setup():
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.cuda.set_per_process_memory_fraction(.12)


def network(method,seed):
    return new.fetch(method,seed) if method in new.METHODS else old.network(method,seed)


def inputs(tag):
    data = checked(tag,"physics")
    v = checked(tag)
    data.update(cmd=v["cmd"],packet=v["packet"],ref=v["ref"],open=v["plans"])
    return data


def signature(method,seed):
    code = signed(__file__,new.__file__,old.__file__,laws37.__file__,bank.__file__,fb.__file__,new.base.__file__)
    if method in new.METHODS:
        code["model"] = sha(D/"models"/f"{method}_{seed}.pt")
    else:
        code.update(old.signature(method,seed))
    return code


def prefix(net,b):
    return fb.history(net,b)


def partial(method,net,b):
    ref = bank.tensor(b["ref"])
    n,h = ref.shape
    coeff = laws37.config(HELD,ref.device)[None].expand(n,-1,-1)
    k = coeff.shape[1]
    if method=="full":
        obj = old.observer(method,net,b,slice(None))
        open_wave = obj.plan_inputs(b["open"])
        seq,w = obj.preview_custom(ref,coeff)
    else:
        fields = (*new.old.FIELDS,"xs","ms","delay")
        x = fb.tensor_bank({a:b[a] for a in fields})
        state = prefix(net,x)
        open_wave = fb.open_wave(method,net,state,x["plans"])
        sensor = x["rx"][:,-1]*ref.new_tensor(fb.SCALE[:3])
        seq = fb.closed(method,net,fb.branch_state(state,k),fb.tiles(x["xs"],k),fb.tiles(x["ms"],k),
                        fb.tiles(x["delay"],k),fb.tiles(sensor,k),fb.tiles(ref,k),coeff.flatten(0,1))
        seq = seq.unflatten(0,(n,k))
        w = fb.weights(method,net,state)
        if seq.size(2)==1:
            w = t.ones_like(w[:,:1])
    t.testing.assert_close(w.sum(1),t.ones_like(w[:,0]),rtol=0.,atol=2e-6)
    assert w.min()>=0
    t.testing.assert_close(seq[:,:,:,0,0],seq[:,:,:1,0,0].expand(-1,-1,seq.shape[2]),atol=2.e-6,rtol=0.)
    # RMS, peak, etc. are computed inside each world before averaging.
    q,shaft,amps = seq[...,4],seq[...,5],seq[...,6]
    rms = lambda x:x.square().mean(-1).clamp_min(1.e-18).sqrt()
    cost = t.stack((1000*rms(q-ref[:,None,None]), amps.abs().amax(-1),rms(amps),
                    shaft.abs().amax(-1),rms(shaft)),-1)
    expected = (cost*w[:,None,:,None]).sum(2)
    avg = (seq*w[:,None,:,None,None]).sum(2)
    diff = cost-cost[:,:1]
    spread = ((diff-(expected-expected[:,:1])[:,:,None]).square()*w[:,None,:,None]).sum(2).sqrt()
    result = dict(open=open_wave,sequence=avg,expected=expected,spread=spread)
    if method in new.METHODS:
        result["external"] = net.external(state)
    return {k:v.float().cpu().numpy()for k,v in result.items()}


def file(method,seed,tag):
    return PRE/f"{method}_{seed}_{tag}.npz"


@t.inference_mode()
def predict(method,seed):
    assert (method,seed) in PAIRS
    net = network(method,seed)
    src = signature(method,seed)
    files,inputs_sha = {},{}
    start = time.monotonic()
    for tag in P1:
        t0 = time.monotonic()
        b = inputs(tag)
        n = len(b["cmd"])
        feats = [partial(method,net,{k:v[j:j+256] for k,v in b.items()}) for j in range(0,n,256)]
        a = {k:np.concatenate([x[k]for x in feats]) for k in feats[0]}
        assert a["open"].shape==(2*SPEC[tag][1],8,10,6)
        assert a["sequence"].shape==(n,3,50,7)
        np.testing.assert_allclose(a["open"][:,1,:2],a["open"][:,3,:2],atol=2e-5,rtol=1e-5)
        f = file(method,seed,tag)
        save(f,**a)
        files[tag] = sha(f)
        inputs_sha[tag] = [sha(raw(tag)),sha(physical(tag))]
        print(method,seed,tag,n,round(time.monotonic()-t0,2),flush=True)
    assert src==signature(method,seed)
    write(PRE/f"{method}_{seed}.json",dict(source=src,files=files,inputs=inputs_sha,seconds=time.monotonic()-start,
          laws=[list(e) for e in HELD],gpu_peak_mib=t.cuda.max_memory_allocated()/2**20))


@t.inference_mode()
def pilot():
    data = inputs("pilot_shift")
    rows = {}
    for method,ids in MODELS.items():
        seed = ids[0]
        net = new.build(method,seed).eval() if method in new.METHODS else network(method,seed)
        x = {k:v[:8]for k,v in data.items()}
        y = partial(method,net,x)
        for v in y.values():
            assert np.isfinite(v).all()
            np.testing.assert_allclose(v[::2],v[1::2],atol=3.e-5,rtol=1.e-5)
        alt = dict(x,ref=x["ref"].copy())
        alt["ref"][:,11:] *= -.5
        z = partial(method,net,alt)
        np.testing.assert_array_equal(y["open"],z["open"])
        np.testing.assert_array_equal(y["sequence"][:,:,:11],z["sequence"][:,:,:11])
        assert abs(y["sequence"][:,:,15:]-z["sequence"][:,:,15:]).max()>.001
        rows[method] = dict(rows=len(x["ref"]),first=11)
        print(method,"ok",flush=True)
    write(SCORE/"forecast_check.json",rows)


if __name__=="__main__":
    setup()
    if sys.argv[1]=="check":
        pilot()
    else:
        predict(sys.argv[1],int(sys.argv[2]))
