"""Fixed arrival cadence for the software clock. State and actuation use the same packet schedule.

The experiment ends at the last case. The 50-ms signal cadence is part of the simulated plant,
not a deadline for the background jobs.
"""
from dx_clock import *

PACEDFILES=CLOCKFILES+("dx_paced.py",)
def prefix9(seed,i,kind,probe,shared=None,sub=2):
    """Issue t500 from the load estimate at 450. The packet at 500 can only affect later planning."""
    if shared is None:shared=common(seed,i,probe)
    g,ref,front,bank,target,eta=shared
    e=environment(N*50+1,kind)
    sim=actual(seed,i,kind,sub)
    a=sim.step(np.repeat(front,50,axis=0),e[:500])
    y=a[50::50,OBS]+eta[1:10]
    d=prepare_law(g,ref,front,bank,y)
    b=sim.step(np.repeat(d["u"][START:P],50,axis=0),e[500:CUT])
    past=np.vstack((a,b))
    obs=np.vstack((past[::50,OBS],sim.x[OBS]))+eta[:P+1]
    np.testing.assert_array_equal(obs[1:10],y)
    d.update(q=g.q0.copy(),obs=obs,goal=ref[LIVE::50],xyz=target[LIVE:],prepare_goal=target[:LIVE])
    return d,sim,sim.state(),past,e[CUT:],eta[P+1:N,:6]

def measure_rate(known,obs,kind,W,pool,early=12,sub=1,vet_sub=2,pace=True,guard=1.,support="hinge",preserve=False):
    """Record queue-to-ready wall time, including late arrival handling, not just kernels."""
    q,path,rise,probe=known
    hard=kind=="hard"
    assert early in (12,13,14)
    clock=time.perf_counter
    t=clock()
    geo,ref,front,bank,d,co,pre=allocate_buffers(q,path,rise,probe,hard,pool,sub)
    pre_ms=1000.*(clock()-t)
    packets=[];elapsed=[];wake=[];compute=[]
    pending=None
    def worker(local,z0,j0):
        a=proposal_direction(local,geo,co,z0,j0,hard,sub,guard,support)
        return a,clock()
    origin=clock()
    for i in range(9,P+1):
        planned=origin+(i-9)*.05
        if pace:
            wait=planned-clock()
            if wait>0.:time.sleep(wait)
        else:planned=clock()
        beg=clock()
        window=obs[:i+1].copy()
        if i==9:
            d.update(prepare_law(geo,ref,front,bank,window[1:]))
        else:
            pack=assimilation(window[1:],pre)
            packets.append(pack)
            if i==early and i<P:
                key="memory"if kind=="memory"else "smooth"
                z0,j0=decide(compact(packets),key)
                local={k:d[k]for k in ("q","u","base","goal","xyz")}
                if pool is not None:pending=pool.submit(worker,local,z0,j0)
                else:(direction,margin,nrows),proposal_time=worker(local,z0,j0)
            if i<P:
                pre=next_history(geo,co,d["u"][:i+1],np.stack([a["z"]for a in pack]),hard,pool,sub)
            else:
                d["obs"]=window
                signal=encode(d,packets)if W is not None else compact(packets)
                z,j=decide(signal,kind,W)
                if early==P:
                    (direction,margin,nrows),proposal_time=worker(d,z,j)
                elif pending is not None:
                    (direction,margin,nrows),proposal_time=pending.result()
                pause=clock()
                a,delta,err,count=vet(geo,co,d,z,j,hard,direction,pool,sub=vet_sub)
                if not np.isfinite(a).all()or abs(a).max()>.001000001:raise ValueError("invalid correction")
                command_table=np.ascontiguousarray(d["base"]+a)
        end=clock()
        elapsed.append((end-planned)*1e3)
        wake.append((beg-planned)*1e3)
        compute.append((end-beg)*1e3)
    late=max(elapsed)>50.
    observation_delay=(proposal_time-(origin+(P-9)*.05))*1.e3 if pace else 0.
    chosen=EMPTY.copy() if late else a.copy()
    r=dict(action=a.copy(),expected=delta,z=z,mode=np.asarray(j),ms=np.array([pre_ms,*elapsed]),
           work=np.array(compute),jitter=np.array(wake),update_ms=(pause-beg)*1.e3,proposal_ms=observation_delay,
           margin=margin,count=count,rows=nrows,residual=err,late=late,actual=chosen)
    if preserve:r.update(packs=packets,geo=geo,co=co,early_vector=direction)
    return r,d

def response_views(d,sim,state,past,e,eta,actions):
    # Shared actual state at 700ms, full past for all windows. Recompute feedback after every fork.
    unique,idx=np.unique(actions,axis=0,return_inverse=True)
    r=score_real(d,sim,state,past,e,eta,unique)
    return r[:,idx]
