"""W experiment: measure how an unobserved common suffix changes the paired actuator Jacobians.
No policy sees random draw keys, plant parameters, physical state, truth or the sibling simulation."""
from zs_basis import (GROUP,FILES,EPS,person,prep_code,changes,sw_sample,load_control,weigh,keys,wrap,plant,IDX)
from zk_io import init_world,controller,intervene,probe,report
from jx_episode import NOISE
from mx_flow import Task,dep,verify,result,DIR
from pathlib import Path
import numpy as np,sys,json,os
from qx_stats import export
BLOCKS={"fit":1,"cal":3,"dev":3}
DATA=FILES+("mx_zsdata.py","mx_wameasure.py","wa_pool.py","zk_pool.py","mx_tmux.sh","jx_episode.py","dx_plant.py")
def token(k,j,a):
    return ("a"if k=="fit"else"b"if k=="cal"else"c")+str(a)+"_"+str(j).zfill(4)
def source(k,j):
    return k+str(j//2*2)
def cases():
    return [(k,j,a)for k in GROUP for a in range(BLOCKS[k])for j in range(GROUP[k][1])]
def draw(r,i,v):
    return np.random.default_rng([62501,r,i,v]).normal(size=(39,12))*NOISE
def branch(sample,m,w,r,key,tap,move,suffix,sub=2):
    agent=controller(sample,m,w,geometry=False);world=init_world(sample,r,key,sub,0)
    cmd=[];log=[];sig=[];flags=[]
    try:
        if suffix is not None:
            assert suffix.shape==(39,12)
            # The source tape contains an unused terminal reading after the 64 commands.
            world.c["noise"][25:64]=suffix
        for t in range(64):
            packet=world.sensed(t)
            if not t:agent.start_step(packet,sample[0]["d"]["m0"],sample[3])
            if t==19:probe(agent,tap)
            if t==24:intervene(agent,wrap(move),np.zeros(2))
            u,_,y,clip=agent.step(t,packet);cmd.append(u);sig.append(y);flags.append(clip)
            log.append(world.advance(t,u))
    finally:world.reset_parameters()
    score,seq=report(agent,log,sig,flags,cmd)
    return score,np.stack(cmd),seq[25:]
def data(k,j,a,m,w,full=True):
    r=GROUP[k][0];i=person(k,j);tap=prep_code(k,j);s=sw_sample(r,i)
    name=source(k,j);idx=j%2
    with np.load(verify(DIR/"zsdata"/("p"+name))/"legal.npz")as f:
        grid=f["grid"];prefix=f["cmd"][idx]
        np.testing.assert_array_equal(grid,changes())
    with np.load(verify(DIR/"zsdata"/name)/"teacher.npz")as f:
        old=f["y"][idx];assert f["parent"][idx]==i and f["tap"][idx]==tap
    chosen=np.arange(121)if full else np.r_[0,1,13,60,61,73,120]
    blocks=[];elapsed=[];gaps=[];count=0
    for n,key in enumerate(keys(i)):
        # Verify one complete historical result per mechanism and job, before touching any new suffix.
        ix=(31*j+17*n+43*a)%121
        y,cmd,_=branch(s,m,w,r,key,tap,grid[ix],None)
        np.testing.assert_array_equal(prefix[n],cmd[:25])
        gaps.append(np.abs(y-old[n,0,ix]).max());assert gaps[-1]<1.e-10
        pair=[];hist=[]
        for v in (2*a,2*a+1):
            e=draw(r,i,v)
            row=[];F=[]
            for h in chosen:
                y,cmd,f=branch(s,m,w,r,key,tap,grid[h],e)
                np.testing.assert_array_equal(prefix[n],cmd[:25])
                if not h:start=cmd[:30].copy()
                elif (h-1)%60>=12:np.testing.assert_array_equal(start,cmd[:30])
                row.append(y);F.append(f);count+=1
            pair.append(row);hist.append(F)
        blocks.append(pair);elapsed.append(hist)
    plant.robot.cache_clear()
    Y=np.array(blocks);X=np.array(elapsed)
    assert Y.shape==(2,2,len(chosen),40)and X.shape==(2,2,len(chosen),39,49)
    assert np.isfinite(X).all()and np.isfinite(Y).all()
    W=(X[:,:,1:1+len(chosen)//2]-X[:,:,1+len(chosen)//2:])/(2*EPS)
    assert not W[:,:,1 if not full else 12:,:5].any()
    return dict(y=Y,hold=X[:,:,0],W=W.astype("f")),dict(k=k,j=j,parent=i,block=a,tap=tap,
        calls=count,checks=len(gaps),gap=float(max(gaps)))
def measure(k,j,a,out):
    z,desc=data(k,j,a,load_control(["fuse"]),weigh()[0][0])
    np.savez(out/"response.npz",**z);result(desc)
def close(out):
    rows=[]
    for k,(r,n)in GROUP.items():
        chunk=[]
        for j in range(n):
            for a in range(BLOCKS[k]):
                pair=json.loads((dep(token(k,j,a))/"result.json").read_text())
                assert (pair["k"],pair["parent"],pair["block"],pair["calls"])==(k,person(k,j),a,484)
                chunk.append(pair)
        rows.append(dict(split=k,root=r,n=n,mechanisms=2,draws=2*BLOCKS[k],branches=121,eps_rad=EPS,
            calls=sum(z["calls"]for z in chunk),checks=sum(z["checks"]for z in chunk),gap=max(z["gap"]for z in chunk)))
    export(out/"measure.csv",rows)
    result(dict(n=sum(z["n"]for z in rows),jobs=len(cases()),calls=sum(z["calls"]for z in rows),
                checks=sum(z["checks"]for z in rows),gap=max(z["gap"]for z in rows)))
def plan():
    jobs={}
    for k,j,a in cases():
        ref=tuple(DIR/"zsdata"/(q+source(k,j))/"done.json"for q in ("","p"))
        jobs[token(k,j,a)]=Task("mx_wameasure.py",("eval",k,j,a),files=DATA+ref)
    jobs["summary"]=Task("mx_wameasure.py",("close",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="close":close(out)
    else:measure(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),out)
