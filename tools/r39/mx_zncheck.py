"""Freeze lag-5 and lag-3 CUDA plans before scoring with new futures.
Only the first 48 runs have measured timing. Other runs evaluate trajectory sensitivity."""
from pathlib import Path
import os,sys,csv,json
import numpy as np
import zm_live as live
from zn_graph import Engine,snapshot,attach
from mx_znclock import F,TEST,models_live,sw_sample,systems,ThreadPoolExecutor,episode,wrap,joint_contact,plant
from mx_zmtrial import tag
from mx_flow import Task,verify,result,dep,DIR
from qx_stats import export
from zk_io import controller,init_world,probe
def initial(s,m,w,r,i,tap=0):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    obs=[];cmd=[]
    try:
        for k in range(25):
            y=env.sensed(k);obs.append(y)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            u=a.step(k,y)[0];cmd.append(u)
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return a,obs,cmd
def lock(out):
    prev=verify(DIR/"znclock/stream")
    records=list(csv.DictReader(open(prev/"systems.csv")))
    z=np.load(prev/"tapes.npz")["z"]
    m,ws,n,reader=models_live();engine=Engine(n,reader);live.learned=attach
    errors=[]
    with ThreadPoolExecutor(15)as pool:
        for (r,i),_ in systems():
            s=sw_sample(r,i);moves=[];marks=[]
            for j,w in enumerate(ws):
                packet=snapshot(*initial(s,m,w[0],r,i),engine)
                edits=[]
                for mode,L in TEST:
                    u=live.plan(packet,engine,L,pool,mode)[0]
                    assert not u[:L].any()
                    if j==0:
                        h,d=next((h,d)for h,d in enumerate(records)if
                             (int(d["root"]),int(d["parent"]),int(d["lag"]))==(r,i,L))
                        errors.append(abs(u-z[h]).max());assert not int(d["misses"])
                        marks.append(int(d["active"]));u=z[h]
                    edits.append(u)
                moves.append(edits)
            np.savez(out/(tag(r,i)+".npz"),u=moves,active=marks)
            plant.robot.cache_clear()
    assert len(errors)==48 and max(errors)<1.e-7
    result(dict(verified=len(errors),max_rad=max(errors)))
def evaluate(out,r,i):
    data=np.load(dep("lock")/(tag(r,i)+".npz"))
    from zk_io import load_control,weigh
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    rows=[]
    for j,w in enumerate(ws):
        block=[]
        for rep in (0,1):
            for den in (2,4):
                def forward(z):
                    return episode(s,m,w[0],r,i,z=z,sub=den,rep=rep)
                b=forward(None);row=[b["y"]]
                for h,(_,lag) in enumerate(TEST):
                    f=forward(wrap(data["u"][j,h]))
                    np.testing.assert_array_equal(f["cmd"][:25+lag],b["cmd"][:25+lag])
                    row.append(f["y"])
                block.append(row)
        rows.append(block)
    assert np.isfinite(rows).all()
    np.savez(out/"y.npz",y=rows,active=data["active"])
    result(dict(calls=36,root=r,parent=i))
def close(out):
    d=[np.load(dep(tag(r,i))/"y.npz")for (r,i),_ in systems()]
    y=np.stack([x["y"]for x in d]);active=np.stack([x["active"] for x in d])
    assert y.shape==(24,3,4,3,40)
    rows=[];b=y[:,:,:,0]
    for j,(_,lag) in enumerate(TEST):
        v=y[:,:,:,j+1];s=joint_contact(v,b);g=b[...,1]-v[...,1]
        ok=s["joint"];o=ok.all((1,2))
        rows.append(dict(lag=lag,parents=len(y),first=int(ok[:,0,0].sum()),
               first_on_time=int((ok[:,0,0]*active[:,j]).sum()),
               four=int(ok[:,0].all(1).sum()),task=int(s["task"].all((1,2)).sum()),
               joint=int(o.sum()),joint_if_first_ready=int((o*active[:,j]).sum()),
               large=int((ok&(g>.01)).all((1,2)).sum()),over5=int(s["over5"].any((1,2)).sum()),mean_N=g.mean()))
    export(out/"recheck.csv",rows);result(dict(calls=len(y)*36,parents=len(y),
          **json.loads((dep("lock")/"result.json").read_text())))
def plan():
    jobs={"lock":Task("mx_zncheck.py",("lock",),files=F+("mx_znclock.py","mx_zmtrial.py",DIR/"znclock/stream/done.json"),gpu=6500)}
    for (r,i),_ in systems():jobs[tag(r,i)]=Task("mx_zncheck.py",(r,i),("lock",))
    jobs["summary"]=Task("mx_zncheck.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="lock":lock(out)
    elif sys.argv[1]=="summary":close(out)
    else:evaluate(out,*map(int,sys.argv[1:]))
