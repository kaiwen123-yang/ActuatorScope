"""Independent RK4 scoring plant and a fixed, comparator-neutral intervention menu."""
import sys
import csv
import numpy as np
from core38 import D, LOOP, SPEC, checked, read, write, save, sha, load, signed, raw
import plant38 as sim
import laws37 as laws

WORK = D/"control"
T = 20
EPS = 1.e-7
# Same fifteen alternatives as the R37 lag-matched plan. First two slots are
# continuation and the original feedback law (identical at the initial request).
KNOTS = (
    (-.04,0.,0.),(.04,0.,0.),(-.18,0.,0.),(.18,0.,0.),
    (-.62,0.,0.),(.62,0.,0.),(-.7,.25,0.),(.7,-.25,0.),
    (0.,-.35,.12),(0.,.35,-.12),(-.22,-.36,.25),(.22,.36,-.25),
    (-.12,.24,-.14),(.12,-.24,.14),(0.,0.,0.))
COST_NAMES = ("track_mrad","sample_peak_A","sample_rms_A","sample_peak_Nm","sample_rms_Nm",
              "whole_peak_A","whole_rms_A","whole_peak_Nm","whole_rms_Nm",
              "grid_peak_A","grid_rms_A","grid_peak_Nm","grid_rms_Nm")


def static_menu(target,incumbent,lag):
    n,h = target.shape
    assert incumbent.shape==(n,h) and lag<h
    knots = np.tile(np.array(KNOTS,dtype="f"),(n,1,1))
    knots[:,-1] = np.sign(target[:,lag:lag+1])*np.array([.35,-.22,.1],"f")
    u = np.arange(h-lag,dtype="f")
    a = (1-u/3.).clip(0.)
    b = np.minimum(u/3.,(7.-u)/4.).clip(0.,1.)
    c = np.minimum((u-3.)/4.,(9.-u)/2.).clip(0.,1.)
    series = .042*knots[...,0:1]*a+.035*knots[...,1:2]*b+.035*knots[...,2:3]*c
    offsets = np.repeat(incumbent[:,None],17,1)
    offsets[:,1,lag:] = 0.
    offsets[:,2:,lag:] = series
    return offsets


def rows(tag,n=None):
    v = checked(tag,fields=("cmd","packet","ref"))
    h = checked(tag,"teacher",("x","z","noise","past"))
    if n:
        v = {k:x[:n]for k,x in v.items()}
        h = {k:x[:n]for k,x in h.items()}
    v["ref"] = v["ref"][:,:T].copy()
    return v,h


def begin(v,h):
    return h["x"].copy(),v["cmd"][:,-1].copy(),v["packet"][:,-1].copy()


def advance(tag,initial,target,z,noise,offsets,start=0,sub=4):
    """Run repeated candidates on copies of an initial state, never return labels to a planner."""
    n,k,h = offsets.shape
    assert target.shape==(n,h) and noise.shape==(n,h,3)
    x,prev,sense = initial
    x = np.repeat(x,k,0)
    parameters = np.repeat(z,k,0)
    prev = np.repeat(prev[:,None],k,1)
    sense = np.repeat(sense[:,None],k,1)
    trace,packets = [],[]
    time0 = SPEC[tag][2]+start
    for j in range(h):
        u,_ = laws.reference_action(laws.CONTINUE,sense,target[:,j:j+1].astype("d"),0.,prev,offsets[:,:,j])
        assert np.max(abs(u))<=.1500001 and np.max(abs(u-prev))<=.0470001
        x,y,grid = sim.simulate(parameters,u.reshape(-1,1),x,prev.reshape(-1),time0+j,sub,True)
        a = y[:,0].reshape(n,k,10)
        trace.append(np.concatenate([u[...,None],a[...,:6],grid[:,0].reshape(n,k,6)],-1))
        sense = sim.ref.receive(a,noise[:,None,j])
        packets.append(sense)
        prev = u
    return np.stack(trace,2),np.stack(packets,2),(x,prev.reshape(-1),sense.reshape(-1,3))


def costs(trace,ref,past):
    """N x K x H x 13, all comparisons evaluate the same time domain."""
    n,k,h,_ = trace.shape
    q,s,i = [trace[...,j]for j in (4,5,6)]
    grid = trace[...,7:]
    rms = lambda x:np.sqrt((x*x).mean(-1))
    peak = lambda x:abs(x).max(-1)
    def full(x,history):
        return [np.maximum(peak(x),peak(history)[:,None]),
                np.sqrt(((x*x).sum(-1)+(history*history).sum(-1)[:,None])/(h+history.shape[1]))]
    assert grid.shape[-1]==6
    parts = [1000.*rms(q-ref[:,None]),peak(i),rms(i),peak(s),rms(s),
             *full(i,past[...,5].astype("d")),*full(s,past[...,4].astype("d")),
             grid[...,0].max(-1),np.sqrt(grid[...,1].mean(-1)),
             grid[...,2].max(-1),np.sqrt(grid[...,3].mean(-1))]
    return np.stack(parts,-1)


def effects(c):
    d = c-c[:,:1]
    d[...,0] *= -1.
    return d


def pair(a):
    return .5*(a[::2]+a[1::2])


def export(path,rows):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def reference(tag):
    v,h = rows(tag)
    n = len(v["cmd"])
    known = {}
    for lag in [0,4]:
        offsets = static_menu(v["ref"],np.zeros((n,T),"f"),lag)
        raw_path,rx,end = advance(tag,begin(v,h),v["ref"],h["z"],h["noise"][:,:T],offsets)
        np.testing.assert_array_equal(raw_path[:,0],raw_path[:,1])
        if lag:
            np.testing.assert_array_equal(raw_path[:,0],known["baseline"])
            np.testing.assert_array_equal(raw_path[:,:,:lag],np.repeat(known["baseline"][:,None,:lag],17,1))
        else:
            known["baseline"] = raw_path[:,0].copy()
        known[f"cost_{lag}"] = costs(raw_path,v["ref"].astype("d"),h["past"])
        print(tag,lag,n,flush=True)
    f = WORK/f"native_{tag}.npz"
    save(f,**known)
    write(f.with_suffix(".json"),dict(tag=tag,parents=n//2,sha=sha(f),source=signed(__file__,sim.__file__,laws.__file__),
          visible=sha(raw(tag)),teacher=sha(raw(tag,"teacher"))))


def verify(tag):
    p = WORK/f"native_{tag}.npz"
    m = read(p.with_suffix(".json"))
    assert m["sha"]==sha(p) and m["visible"]==sha(raw(tag)) and m["teacher"]==sha(raw(tag,"teacher"))
    assert m["source"]==signed(__file__,sim.__file__,laws.__file__)
    return load(p)


def report():
    out = []
    for tag in LOOP:
        r = verify(tag)
        for lag in (0,4):
            d = effects(r[f"cost_{lag}"])
            ok = (d[...,1:]<=EPS).all(-1)
            eligible = ok & (d[...,0]>.01)
            hindsight = d[...,0].max(1)
            best = np.where(eligible,d[...,0],0.).max(1)
            # A common first choice is mandatory on an entirely identical history.
            if tag=="surprise":
                x = pair(d[...,0])
                common = np.where(ok[::2]&ok[1::2]&(x>.01),x,0.).max(1)
                common_gain = common.mean()
                common_available = (common>0).sum()
            else:
                common_gain = common_available = ""
            out.append(dict(group=tag,lag=lag,n=len(best),parents=len(best)//2,
                        any_gain=int((hindsight>.01).sum()),any_feasible=int((best>.01).sum()),
                        positive_options=int((d[...,0]>.01).sum()),qualifying_options=int(eligible.sum()),
                        any_gain_mrad=hindsight.mean(),feasible_mrad=best.mean(),
                        joint_pairs=common_available,common_mrad=common_gain))
    export(WORK/"oracle.csv",out)
    write(WORK/"native.json",{tag:read((WORK/f"native_{tag}.json"))for tag in LOOP})


def pilot():
    tag = "pilot_shift"
    v,h = rows(tag,16)
    offsets = static_menu(v["ref"],np.zeros((len(v["cmd"]),T),"f"),4)
    arg = begin(v,h)
    y,rx,_ = advance(tag,arg,v["ref"],h["z"],h["noise"][:,:T],offsets)
    np.testing.assert_array_equal(y[:,0],y[:,1])
    np.testing.assert_array_equal(y[:,:,:4],np.repeat(y[:,:1,:4],17,axis=1))
    a,b,c = advance(tag,arg,v["ref"][:,:4],h["z"],h["noise"][:,:4],offsets[:,:1,:4])
    post,_,_ = advance(tag,c,v["ref"][:,4:],h["z"],h["noise"][:,4:T],offsets[:,:,4:],4)
    np.testing.assert_array_equal(y[:,:,4:],post)
    z,_,_ = advance(tag,arg,v["ref"],h["z"],h["noise"][:,:T],offsets,sub=8)
    diff = abs(costs(y,v["ref"],h["past"])-costs(z,v["ref"],h["past"]))
    print("pilot",diff.max((0,1)),flush=True)
    write(WORK/"pilot.json",dict(n=len(y),options=17,costs=COST_NAMES,
          max_substep_change=diff.max((0,1)).tolist(),source=signed(__file__)))


if __name__=="__main__":
    if sys.argv[1]=="check":
        pilot()
    elif sys.argv[1]=="report":
        report()
    else:
        assert sys.argv[1] in LOOP
        reference(sys.argv[1])
