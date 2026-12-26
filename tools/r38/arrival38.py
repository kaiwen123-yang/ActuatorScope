"""When can an unannounced change affect the upper loop? Replay on the changed plant only."""
import numpy as np
from scipy.stats import t as student
from core38 import D,DOC,SPEC,read,write,sha,load
from closed38 import rows,begin,advance,costs,T,EPS,export,WORK,sim

REQUEST=np.array([0,4,8,12])


def first(x):
    return np.where(x.any(1),x.argmax(1),-1)


def timeline(tag,v,h,a,delay):
    ref=v["ref"].astype("d")
    path=a["trace"]
    plan=a["plans"]
    n=len(path)//2
    onset=h["z"][1::2,16].astype(int)-SPEC[tag][2]
    assert np.all((onset>=0)&(onset<=8))
    packets=sim.ref.receive(path[:,:,1:4],h["noise"][:,:T])
    packet_idx=first((packets[1::2]!=packets[::2]).any(2))
    received=np.where(packet_idx>=0,packet_idx+1,T+1)
    original=first(abs(path[1::2,:,0]-path[::2,:,0])>EPS)
    due=np.where(REQUEST[None]>=received[:,None],REQUEST[None],T+1).min(1)
    # Rows represent decisions at the beginning of that packet, not the packet's end.
    proposal=first((abs(plan[1::2]-plan[::2])>EPS).any(-1))
    request=np.where(proposal>=0,REQUEST[proposal],-1)
    scheduled=first(abs(plan[1::2,-1]-plan[::2,-1])>EPS)
    assert np.all(received>onset)
    assert np.all((request<0)|(request>=due))
    assert np.all((scheduled<0)|((request>=0)&(scheduled>=request+delay)))
    assert np.all((original<0)|(original>=received))
    idx=np.s_[1::2]
    start=tuple(s[idx]for s in begin(v,h))
    # Three counterfactuals in one run: no correction, baseline sibling offsets, original own offsets.
    offset=np.stack([np.zeros_like(plan[idx,-1]),plan[::2,-1],plan[idx,-1]],1)
    alt=advance(tag,start,ref[idx],h["z"][idx],h["noise"][idx,:T],offset)[0]
    np.testing.assert_array_equal(alt[:,2],path[idx])
    fork=first(abs(alt[:,2,:,0]-alt[:,1,:,0])>EPS)
    assert np.all((fork<0)|((scheduled>=0)&(fork>=scheduled)))
    charge=costs(alt,ref[idx],h["past"][idx])
    gain=charge[:,1,0]-charge[:,2,0]
    flag=(charge[:,1:,1:]-charge[:,:1,1:]>EPS).any(2)
    qdiff=(alt[:,1,:,4]-ref[idx])**2-(alt[:,2,:,4]-ref[idx])**2
    useful=first(qdiff>1.e-12)
    useful=np.where(useful>=0,useful+1,-1)
    assert np.all((useful<0)|((fork>=0)&(useful>fork)))
    timing=dict(onset=onset,received=np.where(received<=T,received,-1),
           first_lowlevel=original,first_eligible=np.where(due<T,due,-1),
           proposal=request,scheduled=scheduled,command=fork,beneficial_frame=useful)
    effect=dict(gain_mrad=gain,eligible_delta=np.where(flag[:,1],0.,charge[:,0,0]-charge[:,2,0])-
                    np.where(flag[:,0],0.,charge[:,0,0]-charge[:,1,0]),burden_shared=flag[:,0],
           burden_own=flag[:,1],new_violation=flag[:,1]&~flag[:,0],resolved=flag[:,0]&~flag[:,1],
           improved=gain>EPS,worsened=gain < -EPS,delivery_ms=np.where(fork>=0,(fork-onset)*20,np.nan))
    return timing,effect,charge


def aggregate(key,values):
    times={k:np.stack([v[0][k] for v in values]) for k in values[0][0]}
    effects={k:np.stack([v[1][k] for v in values]) for k in values[0][1]}
    n=times["onset"].shape[1]
    count=n*len(values)
    result=dict(**key,parents=n,seeds=len(values),records=count)
    for name,v in times.items():
        result[name+"_count"]=int((v>=0).sum())
        result[name+"_median"]=np.median(v[v>=0]) if (v>=0).any() else ""
    for name,v in effects.items():
        result[name]=np.nanmean(v) if np.isfinite(v).any() else ""
    changed=times["command"]>=0
    result["changed_gain"]=effects["gain_mrad"][changed].mean() if changed.any() else ""
    for name in ("gain_mrad","eligible_delta","burden_saved"):
        x=effects[name] if name!="burden_saved" else effects["burden_shared"].astype(float)-effects["burden_own"]
        mu=x.mean(0)
        radius=-student.ppf(.025/111,n-1)*mu.std(ddof=1)/np.sqrt(n)
        result[name+"_low"]=mu.mean()-radius
        result[name+"_high"]=mu.mean()+radius
    result["first_packet_on_time"]=int((times["received"]==times["onset"]+1).sum())
    result["prompt_request"]=int(((times["proposal"]==times["first_eligible"])&(times["proposal"]>=0)).sum())
    result["first_issued_tick"]=int(((times["command"]==times["first_eligible"]+key["lag"])&changed).sum())
    return result


def examples(timing,eff,cost):
    # Conditional medians in both signs, with ties broken by parent ID, one seed fixed in advance.
    ans=[]
    for group in ("improved","worsened"):
        rows=np.flatnonzero(eff[group])
        assert len(rows)>0
        g=eff["gain_mrad"][rows]
        idx=rows[np.argmin(abs(g-np.median(g)))]
        ans.append(dict(group=group,available=len(rows),parent=int(idx),seed=6101,
             **{k:int(v[idx]) for k,v in timing.items()},improvement_mrad=eff["gain_mrad"][idx],
             base_mrad=cost[idx,0,0],shared_mrad=cost[idx,1,0],own_mrad=cost[idx,2,0],
             burden_shared=int(eff["burden_shared"][idx]),burden_own=int(eff["burden_own"][idx])))
    return ans


def main():
    grouped={}
    tag="surprise"
    v,h=rows(tag)
    details=[]
    for k,job in sorted(read(DOC/"loops.json").items()):
        path=WORK/"traces"/(tag+"_"+k+".npz")
        assert sha(path)==read(path.with_suffix(".json"))["trajectory"]
        key=(job["method"],job["lag"],job["rule"])
        value=timeline(tag,v,h,load(path,"trace","plans"),job["lag"])
        grouped.setdefault(key,[]).append(value)
        if k=="joint_6101_4_mean":
            example=examples(*value)
        if key==("joint",4,"mean"):
            clock=value[0]
            for name,when in clock.items():
                for tick in np.unique(when):
                    details.append(dict(seed=job["seed"],event=name,tick=int(tick),
                        count=int((when==tick).sum()),parents=len(when)))
    table=[aggregate(dict(method=k[0],lag=k[1],rule=k[2]),v) for k,v in grouped.items()]
    assert len(table)==37
    export(DOC/"arrival.csv",table)
    export(DOC/"arrival_examples.csv",example)
    export(DOC/"arrival_ticks.csv",details)
    print("closed",sum(len(v) for v in grouped.values()),"rows",len(table))


if __name__=="__main__":
    main()
