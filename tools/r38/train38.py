"""Paired continuation on synthetic development folds. Never opens the P1, P2 or control teachers."""
import os
import time
import math
from pathlib import Path
import sys
import numpy as np
import torch as t
from torch.nn import functional as F
from core38 import D, ROOT, SRC, TRAIN, SEEDS, SPEC, checked, signed, read, write, sha, raw, physical
import model38 as model
import learn37 as old
import objective37
from base37 import SCALE

BATCH = 512
EPOCHS = 18
LENGTHS = (157,160,224)
TARGETS = ["total","angle_effect","angle_cross","angle_abs","sensor","power","plan",
           "shaft_abs","shaft_effect","shaft_cross","amps","external"]


def dataset(tag, cap=None):
    assert tag in (*TRAIN,"valid","pilot","pilot_shift")
    inputs = checked(tag,"physics",old.FIELDS)
    labels = checked(tag,"teacher",("past","truth","z"))
    z = labels["z"]
    # Torque actually active during the last interval. Hidden parameters never enter the observer.
    ext = np.where(z[:,16]<SPEC[tag][2],z[:,23],0.).astype("f")
    arrays = [inputs[k] for k in old.FIELDS]+[labels["past"][:,48:]/SCALE,labels["truth"]/SCALE,ext]
    return tuple(t.from_numpy(np.ascontiguousarray(a[:cap],dtype="f"))for a in arrays)


def staging(names):
    slots = []
    for step,tag in enumerate(names):
        data = dataset(tag)
        n = len(data[0])
        if not slots:
            slots = [t.empty((len(names)*n,*x.shape[1:]),dtype=x.dtype)for x in data]
        for x,y in zip(slots,data):
            x[step*n:(step+1)*n].copy_(y)
    return slots


def setup(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    t.cuda.set_per_process_memory_fraction(.155)


def objective(net,b,amp=True):
    with t.autocast("cuda",dtype=t.bfloat16,enabled=amp):
        out,ext = model.outputs(net,*b[:6])
    y = out[1]
    truth = b[7]
    loss,items = objective37.score(net,out,b[6],truth)
    shaft = (y[...,4]-truth[...,4])*1.5
    motor = (y[...,5]-truth[...,5])*1.7
    change = shaft[:,1:]-shaft[:,:1]
    cost = lambda e:(e.square().mean((-2,-1))+1.e-8).sqrt().mean()
    ab,eff,cross = cost(shaft),cost(change),cost(change[1::2]-change[::2])
    amps = cost(motor)
    # The same absolute torque label is given to every trainable method, including GRU.
    ext_err = F.smooth_l1_loss(ext,b[8],beta=.014)
    external = (ext-b[8]).abs().mean()
    loss = loss+11.*ab+9.*eff+(0. if net.method=="unpaired" else 6.)*cross+4.*amps+32.*ext_err
    stats = t.stack((loss.detach(),*items[1:],ab.detach(),eff.detach(),cross.detach(),amps.detach(),
                     external.detach()))
    return loss,stats


def replay(net, sample, size):
    micro = tuple(a[:size].cuda() for a in sample)
    def backward():
        scalar,values = objective(net,micro)
        (scalar*(size/BATCH)).backward()
        return values
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):
            net.zero_grad(set_to_none=False)
            backward()
    t.cuda.current_stream().wait_stream(stream)
    grads = [q.grad.data_ptr() for q in net.parameters() if q.grad is not None]
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):
        stats = backward()
    assert grads == [q.grad.data_ptr() for q in net.parameters() if q.grad is not None]
    host = [t.empty_like(a[:size],pin_memory=True) for a in sample]
    event = t.cuda.Event()
    def run(indices):
        values = []
        for rows in indices.split(size):
            event.synchronize()
            for x,dst,gpu in zip(sample,host,micro):
                t.index_select(x,0,rows,out=dst)
                gpu.copy_(dst,non_blocking=True)
            event.record()
            graph.replay()
            values.append(stats.clone())
        return t.stack(values).mean(0)
    return run


def size(method):
    return 256 if method=="gru" else 512


@t.no_grad()
def validation(net, data):
    net.eval()
    values = []
    for s in zip(*(x.split(128)for x in data)):
        values.append(objective(net,[v.cuda()for v in s])[1])
    net.train()
    agg = t.stack(values).mean(0)
    assert t.isfinite(agg).all()
    return agg.tolist()


def signatures(method,seed):
    token = old.key("gru37" if method=="gru" else "port",seed)
    return dict(method=method,seed=seed,epochs=EPOCHS,batch=BATCH,
                teacher=sha(D/"results/split.json"),base=sha(old.LOGS/(token+".pt")),
                code=signed(__file__,model.__file__,old.__file__,model.base.__file__,
                            objective37.__file__,SRC/"core38.py"))


def schedule(seed,epoch):
    rng = np.random.default_rng([38043,seed,epoch])
    batches = []
    for length in LENGTHS:
        n = sum(SPEC[k][1] for k in TRAIN if SPEC[k][2]==length)
        order = rng.permutation(n).reshape(-1,BATCH//2)
        indices = (2*order[:,:,None]+np.arange(2)).reshape(-1,BATCH)
        assert np.array_equal(np.sort(indices.ravel()),np.arange(2*n))
        batches += [(length,t.from_numpy(row)) for row in indices]
    rng.shuffle(batches)
    return batches


def pilot(method):
    setup(6101)
    net = model.build(method,6101)
    inputs = {length:dataset(tag,BATCH) for length,tag in zip(LENGTHS,TRAIN)}
    opt = t.optim.AdamW(net.parameters(),lr=.00005,weight_decay=.01,fused=True)
    ops = {k:replay(net,b,size(method)) for k,b in inputs.items()}
    t.cuda.synchronize()
    checks = []
    for length in (*LENGTHS,*reversed(LENGTHS)):
        net.zero_grad(set_to_none=False)
        start = time.perf_counter()
        scores = ops[length](t.arange(BATCH))
        norm = t.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
        assert t.isfinite(scores).all() and t.isfinite(norm) and norm>0
        t.cuda.synchronize()
        took = time.perf_counter()-start
        cached = t.cat([v.grad.flatten() for v in net.parameters()if v.grad is not None]).clone()
        net.zero_grad(set_to_none=False)
        numbers = []
        for chunk in zip(*(v.split(size(method))for v in inputs[length])):
            scalar,metrics = objective(net,[v.cuda()for v in chunk])
            (scalar*size(method)/BATCH).backward()
            numbers.append(metrics)
        t.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
        live = t.cat([v.grad.flatten() for v in net.parameters()if v.grad is not None])
        deviation = float((cached-live).norm()/live.norm().clamp_min(1.e-9))
        assert deviation<.02,(length,deviation)
        t.testing.assert_close(scores,t.stack(numbers).mean(0),rtol=.001,atol=1.e-5)
        opt.step()
        checks.append([length,float(scores[0]),float(norm),deviation,took])
        print(method,checks[-1],flush=True)
    record = dict(method=method,checks=checks,peak_mib=t.cuda.max_memory_allocated()//2**20,
                  params=model.base.count(net),code=signed(__file__,model.__file__))
    write(D/"results"/f"pilot_{method}.json",record)
    print("peak",record["peak_mib"],flush=True)


def train(method, seed):
    setup(seed)
    recipe = signatures(method,seed)
    check = read(D/"results"/f"pilot_{method}.json")
    assert check["code"] == signed(__file__,model.__file__)
    net = model.build(method,seed)
    opt = t.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01,fused=True)
    stem = D/"models"/f"{method}_{seed}"
    path,resume,summary = (stem.with_suffix(ext) for ext in (".pt",".resume",".json"))
    if summary.exists():
        assert read(summary)["recipe"] == recipe and read(summary)["sha"]==sha(path)
        return
    curve = []
    if resume.exists():
        data = t.load(resume,map_location="cpu",weights_only=True)
        assert data["recipe"] == recipe
        net.load_state_dict(data["weights"])
        opt.load_state_dict(data["opt"])
        curve = data["curve"]
        del data
    valid = dataset("valid")
    if len(curve)<EPOCHS:
        operations = {k:replay(net,staging([tag for tag in TRAIN if SPEC[tag][2]==k]),size(method))
                      for k in LENGTHS}
        t.cuda.synchronize()
    steps = sum(SPEC[k][1] for k in TRAIN)*2//BATCH
    assert steps==128
    start = time.perf_counter()
    initial = curve[-1]["seconds"] if curve else 0.
    for e in range(len(curve), EPOCHS):
        order = schedule(seed,e)
        assert len(order)==steps
        records = []
        for j,(length,idx) in enumerate(order):
            k = e*steps+j
            factor = (.055+.4725*(1+math.cos(math.pi*k/(steps*EPOCHS))))*min(1.,(k+1)/80.)
            opt.param_groups[0]["lr"] = .0002*factor
            net.zero_grad(set_to_none=False)
            stats = operations[length](idx)
            norm = t.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            records.append(t.cat((stats,norm[None])))
        batch = t.stack(records)
        assert t.isfinite(batch).all() and batch[:,-1].min()>0
        val = validation(net,valid)
        curve.append(dict(epoch=e+1,train=batch.mean(0).tolist(),valid=val,seconds=initial+time.perf_counter()-start))
        print(method,seed,e+1,"q_mae",round(val[3],4),"shaft",round(val[7],5),
              "external",round(val[-1],5),"sec",round(curve[-1]["seconds"],1),flush=True)
        old.artifact(resume,dict(weights=net.state_dict(),opt=opt.state_dict(),recipe=recipe,curve=curve))
    assert recipe==signatures(method,seed)
    old.artifact(path,net.state_dict())
    write(summary,dict(method=method,seed=seed,recipe=recipe,curve=curve,
          model_parameters=model.base.count(net),fields=TARGETS,steps=steps*EPOCHS,sha=sha(path),
          peak_mib=t.cuda.max_memory_allocated()//2**20))
    model.fetch(method,seed)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot(sys.argv[2])
    else:
        train(sys.argv[1],int(sys.argv[2]))
