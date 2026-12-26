"""Recompute U timing summaries and trace the largest CPU/GPU action differences at fixed legal inputs."""
import csv
import numpy as np
import torch as t
import program_cpu38 as cpu
import program_service38 as run
import program_control38 as batch
from program_replay38 import read_cell
from core38 import sha,read,write,load,signed
from program_data38 import S,KINDS,LOOP,assign,data
from closed38 import export
from latent_cpu38 import tomat
from direction38 import first,second,basis
from planner38 import summary,select
import laws37

ROOT=cpu.ROOT


def table(name):
    f=S/f"program_cpu_{name}.csv"
    assert read(S/"cpu_result.json")["tables"][f.name]==sha(f)
    with f.open()as stream:
        return list(csv.DictReader(stream))


def pooled():
    records=[r for r in table("results")if r["mode"]=="measured"]
    info=read(S/"cpu_result.json")
    output=[]
    files=sorted(ROOT.glob("service_*.npz"))
    assert len(files)==16
    for j,(rule,m)in enumerate(run.METHODS):
        seq=[]
        warm=[]
        updates=[]
        for f in files:
            meta=f.with_suffix(".json")
            assert info["files"][meta.name]==sha(meta)and read(meta)["sha"]==sha(f)
            r=load(f)
            b=r["times"][j,:,1]
            seq.append(b.reshape(-1,8))
            warm.extend(r["warm"][j,:,1])
            updates.extend(r["updates"][j,:,1].reshape(-1))
            take=~b[:,:,5:7].any((1,2))
            np.testing.assert_array_equal(r["trace"][j,take,0],r["trace"][j,take,1])
        times=np.concatenate(seq)
        solved=times[:,5]==0
        cost=times[solved,1:4].sum(-1)
        assert len(times)==6144 and (cost>0).all()
        np.testing.assert_array_equal(times[solved,6],cost>20.)
        rows=[r for r in records if r["model"]==m and r["rule"]==rule]
        assert len(rows)==16
        total=lambda k:sum(int(r[k])for r in rows)
        assert total("late")==int(times[:,6].sum()) and total("skips")==int(times[:,5].sum())
        mean=lambda k:np.mean([float(r[k])for r in rows])
        output.append(dict(model=m,rule=rule,parents=192,combinations=768,requests=len(times),
                  delivered=total("delivered"),late=total("late"),skip=total("skips"),warm_ms=np.median(warm),
                  p50_ms=np.median(cost),p95_ms=np.quantile(cost,.95),p99_ms=np.quantile(cost,.99),max_ms=cost.max(),
                  update_p95_ms=np.quantile(updates,.95),plan_p95_ms=np.quantile(times[solved,2],.95),
                  gain_mrad=mean("gain_mrad"),eligible_mrad=mean("eligible_mrad"),triggers=total("triggers"),
                  bad=total("bad_active"),hurt=total("harm_parents")))
    export(S/"program_cpu_pooled.csv",output)
    return len(output)


def single(m,device,head,rule,v,h,a,row):
    vv,hh=[batch.subset(z,slice(row,row+1))for z in (v,h)]
    device.warm(batch.legal(vv),0)
    seq=a["trace"][row]
    sensed=run.message(seq[None],hh)[0]
    u,y=vv["cmd"][0,-1],vv["packet"][0,-1]
    incumbent=np.zeros(20,"f")
    out=[]
    for tick in range(13):
        device.absorb(u,y)
        if tick in batch.ORDERS:
            j=batch.ORDERS.index(tick)
            goal=vv["ref"][0,tick:20]
            new,k,mask,risk=device.solve(goal,incumbent[tick:],rule,head)
            sent=laws37.reference_action(laws37.CONTINUE,sensed[tick],float(goal[1]),0.,
                                          seq[tick,0],float(new[1]))[0]
            err=abs(sent-seq[tick+1,0])
            out.append((float(err),row,j,k))
            incumbent=a["plans"][row,j]
        u,y=seq[tick,0],sensed[tick]
    return out


def cpu_matrix(dev,ref,before):
    basis0=basis(ref.size(-1),1,before)
    pos=first(before,basis0,1)
    y=dev.preview(ref,pos)
    w=dev.state[0]
    if dev.name=="T_neural":
        w=t.ones_like(w[:,:1])
    more=second("mean_dir",y,w,ref,before,basis0,1)
    return t.cat([pos,more],1),y,w


def rank_cpu(device,ref,options,w):
    y=t.cat((device.preview(ref,options[:,:10]),device.preview(ref,options[:,10:])),1)
    cost=summary(y,ref)
    a=cost[:,:1,:,0]-cost[...,0]
    b=cost[...,1:]-cost[:,:1,:,1:]
    decision,_,gain,pressure=select(a,b,w,b,w,"mean")
    return int(decision[0]),gain[0].numpy(),pressure[0].numpy()


@t.inference_mode()
def investigate(m,info,heads,cpu_nets):
    rule="direction"
    tag,kind=info["group"],info["profile"]
    a=read_cell(rule,m,tag,kind,read(batch.LOCK))
    v,h=run.subset(tag,kind,slice(None))
    seeds=assign(tag)
    tests=[]
    for row in range(16):
        dev=cpu.Device(cpu_nets[m,int(seeds[row])],m)
        tests.extend(single(m,dev,heads,rule,v,h,a,row))
    gap,row,j,chosen=max(tests)
    np.testing.assert_allclose(gap,float(info["command_max_rad"]),rtol=0.,atol=1.e-7)
    tick=batch.ORDERS[j]
    issued=a["trace"][...,:tick,0]
    packets=run.message(a["trace"],h)[:,:tick]
    hist=batch.advance(batch.legal(v),a["trace"][:,:tick],packets)
    seed=int(seeds[row])
    idx=np.flatnonzero(seeds==seed)
    local=int(np.flatnonzero(idx==row)[0])
    net=batch.pred.fetch(m,seed)
    snap=batch.Snapshot(m,net,batch.subset(hist,idx))
    plans=a["plans"][:,j-1]if j else np.zeros((1024,20),"f")
    goal=v["ref"][:,tick:20]
    old=plans[:,tick:]
    trial=batch.p.features(snap,goal[idx],old[idx],1,"mean_dir","sample",True)
    chosen_gpu=batch.p.decision(trial)[1]
    np.testing.assert_array_equal(chosen_gpu[:,0],a["decision"][idx,j,0])
    take=slice(local,local+1)
    options=trial[0][take].cpu()
    path=trial[-1][take,:10].cpu()
    dev=cpu.Device(cpu_nets[m,seed],m)
    dev.warm(batch.legal(v),row)
    dev.absorb(v["cmd"][row,-1],v["packet"][row,-1])
    for u,z in zip(issued[row],packets[row],strict=True):
        dev.absorb(u,z)
    target,before=tomat(goal[row:row+1]),tomat(old[row:row+1])
    y0,base,w=cpu_matrix(dev,target,before)
    choice,gain,press=rank_cpu(dev,target,y0,w)
    fixed,_,_=rank_cpu(dev,target,options,w)
    assert choice==chosen
    gpu=int(chosen_gpu[local,0])
    gpu_rec=a["forecast"][row,j]
    allow=a["allowed"][row,j]
    cpu_mask=(press<=1.e-7).all(1)&(gain>.01)
    cpu_mask[0]=True
    border=int(np.argmax(gpu_rec[choice,1:]))
    flip=[i for i in range(4) if (gpu_rec[choice,1+i]<=1.e-7)!=(press[choice,i]<=1.e-7)]
    if flip:
        border=flip[0]
    # Recompute the direction generator on the exact GPU prefix on the CPU.
    basis0=basis(target.size(-1),1,before)
    cross=second("mean_dir",path,trial[3][take].cpu(),target,before,basis0,1)
    diff=lambda u,v:float((u-v).abs().max())
    tail=trial[-1][local]
    # At tick 0 the continuation and every alternative have the identical lagged command.
    shared_motion=diff(tail[choice,:,0,0],tail[0,:,0,0])
    peak=tail[...,5].abs()
    a0=int(peak[0,0].argmax())
    a1=int(peak[choice,0].argmax())
    common_first=diff(peak[choice,:,0],peak[0,:,0])
    return dict(model=m,group=tag,profile=kind,seed=seed,tick=tick,within_cell_samples=16*4,
         first_command_gap_gpu_rad=shared_motion,first_shaft_gap_gpu_Nm=common_first,
         initial_peak_tick_world0=a0,candidate_peak_tick_world0=a1,
         command_gap_rad=gap,cpu_choice=choice,gpu_choice=gpu,cpu_common_menu=fixed,mask_flips=int((allow!=cpu_mask).sum()),
         gpu_allows_cpu=int(allow[choice]),cpu_allows_gpu=int(cpu_mask[gpu]),
         cpu_own_gain_mrad=float(gain[choice]),gpu_own_gain_mrad=float(gpu_rec[gpu,0]),
         gpu_scores_cpu_gain_mrad=float(gpu_rec[choice,0]),cpu_scores_gpu_gain_mrad=float(gain[gpu]),
         cost_at_cpu_choice=("peak_A","rms_A","peak_Nm","rms_Nm")[border],
         cpu_pressure=float(press[choice,border]),gpu_pressure=float(gpu_rec[choice,1+border]),
         first_ten_plan_gap_rad=diff(y0[:,:10],options[:,:10]),
         first_ten_command_gap_rad=diff(base[...,0],path[...,0]),
         first_ten_load_gap_rad=diff(base[...,4],path[...,4]),
         first_ten_current_gap_A=diff(base[...,6],path[...,6]),
         last_seven_schedule_gap_rad=diff(y0[:,10:],options[:,10:]),
         common_prefix_schedule_gap_rad=diff(cross,options[:,10:]))


def run_audit():
    count=pooled()
    heads=cpu.setup()
    batch.pred.setup()
    names=("neural","T_neural","T_point","worlds","drive")
    nets=run.cpu_models(names)
    records=table("match")
    tests=[]
    for m in names:
        cells=[r for r in records if r["model"]==m and r["rule"]=="direction"]
        worst=max(cells,key=lambda r:float(r["command_max_rad"]))
        row=investigate(m,worst,heads,nets)
        tests.append(row)
        print(row,flush=True)
    export(S/"program_cpu_examples.csv",tests)
    write(S/"cpu_audit.json",dict(sources=signed(__file__,run.__file__,cpu.__file__),
             input=sha(S/"cpu_result.json"),clock_models=count,examples=len(tests),
             hashes={n:sha(S/n)for n in ("program_cpu_examples.csv","program_cpu_pooled.csv")}))


if __name__=="__main__":
    run_audit()
