"""Replay independently measured service times. Late policies act only on unexpired slots."""
import sys
import time
import numpy as np
import torch as t

from core38 import LOOP, SEEDS, save, sha, read, load, write, signed
from service38 import OUT, N, data, sim, op, demo, REQUEST, T, METHODS

TRIAL = ("hot","joint","gru","plain","full","weighted")
# First 48 existing parents in each group. A timing stress check, not extra independent evidence.
SAMPLE = 48
SERVICES = ("nominal","all","pruned","hot_pruned","joint_pruned")


def stream(name):
    f = OUT/f"clock_{name}.npz"
    m = read(f.with_suffix(".json"))
    assert sha(f)==m["sha"] and m["rows"]==N
    return load(f)["times"]


def times(name):
    x = stream(name)
    return dict(nominal=np.zeros((N,4)),all=x[...,3],pruned=x[...,4],
                hot_pruned=stream("hot")[...,4],joint_pruned=stream("joint")[...,4])


@t.inference_mode()
def replay_one(tag,v,h,row,live,service):
    """Only packets, the known reference, the incumbent and the application delay reach consult()."""
    ref = v["ref"][row,:T]
    incumbent = np.zeros(T,"f")
    initial = (h["x"][row:row+1],v["cmd"][row:row+1,-1],v["packet"][row:row+1,-1])
    calls = []
    trace = []
    pending = None
    late,skipped,expired = 0,0,0
    for j in range(T):
        if pending is not None and j==pending[0]:
            arrival,start,proposal = pending
            incumbent[j:] = proposal[j-start:]
            pending = None
        if j in REQUEST:
            slot = REQUEST.index(j)
            if pending is not None:
                skipped += 1
            else:
                selected,proposal,count = live.consult(ref[j:],incumbent[j:],4,"mean",True)
                # The estimator does not see the exogenous time draw before committing.
                gap = max(4,int(np.ceil(service[slot]/20.)))
                arrived = j+gap
                pending = arrived,j,proposal.copy()
                calls.append([j,arrived,selected,count])
                late += int(gap>4)
                expired += int(arrived>=T)
        branch,rx,initial = sim.advance(tag,initial,ref[None,j:j+1],h["z"][row:row+1],
                 h["noise"][row:row+1,j:j+1],incumbent[None,None,j:j+1],j)
        act = branch[0,0,0]
        live.observe(act[0],rx[0,0,0])
        trace.append(act)
    assert len(calls)+skipped==4
    return np.stack(trace),[len(calls),late,skipped,expired]


def run(name):
    op.setup()
    services = times(name)
    nets = op.models(name,SEEDS[0])
    histories = []
    for tag in LOOP:
        view,h = data(tag,np.arange(2*SAMPLE))
        reference,_ = demo(tag,view,h)
        np.testing.assert_array_equal(reference,sim.verify(tag)["baseline"][:2*SAMPLE])
        traces,result = [],[]
        for row in range(len(reference)):
            # Identical durations for both arms, drawn from a different development group.
            allout,all_stats = [],[]
            known = {}
            for scenario in SERVICES:
                service = services[scenario][row//2]
                key = tuple(np.maximum(4,np.ceil(service/20.)).astype(int))
                if key not in known:
                    state = op.init(name,nets,view,row)
                    known[key] = replay_one(tag,view,h,row,state,service)
                obs,stats = known[key]
                np.testing.assert_array_equal(obs[:4],reference[row,:4])
                allout.append(obs)
                all_stats.append(stats)
            traces.append(np.stack(allout))
            result.append(np.array(all_stats))
            if row%32==31:
                print(name,tag,row+1,flush=True)
        cost = sim.costs(np.concatenate([reference[:,None],np.stack(traces)],1),
                         view["ref"][:,:T].astype("d"),h["past"])
        delta = sim.effects(cost)[:,1:]
        actions = np.stack(traces)[...,0]
        if tag=="surprise":
            time0 = h["z"][1::2,16]-160
            mask = np.arange(T)[None,:]<=time0[:,None]
            assert abs(actions[1::2]-actions[::2])[np.broadcast_to(mask[:,None],actions[::2].shape)].max()<1.e-6
        f = OUT/f"replay_{name}_{tag}.npz"
        save(f,commands=actions,costs=cost,delta=delta,counters=np.stack(result))
        histories.append(dict(group=tag,sha=sha(f)))
    write(OUT/f"replay_{name}.json",dict(method=name,seed=6101,parents_each=SAMPLE,services=SERVICES,
           files=histories,clock={k:sha(OUT/f"clock_{k}.npz")for k in set([name,"hot","joint"])},
           source=signed(__file__,op.__file__,sim.__file__)))


def table():
    results,tests = [],[]
    for name in TRIAL:
        info = read(OUT/f"replay_{name}.json")
        assert info["services"]==list(SERVICES)
        for q in info["files"]:
            tag = q["group"]
            p = OUT/f"replay_{name}_{tag}.npz"
            assert sha(p)==q["sha"]
            raw = load(p)
            delta,counts = raw["delta"],raw["counters"]
            for j,method in enumerate(SERVICES):
                gain = delta[:,j,0]
                violation = (delta[:,j,1:]>sim.EPS).any(1)
                current = counts[:,j].sum(0)
                results.append(dict(method=name,group=tag,service=method,parents=SAMPLE,
                     gain_mrad=gain.mean(),eligible_mrad=np.where(violation,0.,gain).mean(),
                     added_load=violation.reshape(-1,2).any(1).mean(),
                     harm=(gain< -sim.EPS).reshape(-1,2).any(1).mean(),requests=current[0],
                     late=current[1],skipped=current[2],expired=current[3]))
            for a,b in ((2,1),(2,0),(3,4)):
                diff = sim.pair(delta[:,a,0]-delta[:,b,0])
                tests.append(dict(method=name,group=tag,first=SERVICES[a],other=SERVICES[b],
                     parents=SAMPLE,difference_mrad=diff.mean(),se=diff.std(ddof=1)/np.sqrt(len(diff)),
                     better=int((diff>1.e-7).sum()),worse=int((diff< -1.e-7).sum())))
    sim.export(OUT/"service_replay.csv",results)
    sim.export(OUT/"service_pairs.csv",tests)


if __name__=="__main__":
    if sys.argv[1]=="table":
        table()
    else:
        assert sys.argv[1] in TRIAL
        run(sys.argv[1])
