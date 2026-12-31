"""Matched probe/no probe crossed with a predicted/arrived upper-level suffix. No later labels."""
import os,sys
from pathlib import Path
from mx_flow import Task,result,dep,verify,DIR
from zr_mask import prefix,blind,before
from zp_move import (ZP_FILES,TAPS,sw_sample,models,load_control,weigh,plant,ensemble,belief,record,
        physics,menu,learned,packseq,collect,np)
GROUP={"fit":(4120011,432),"tune":(4120012,96),"dev":(4120013,96)}
N=4
RF=ZP_FILES+("mx_zrearly.py","zr_mask.py")
def parent(k,t):return t if k=="dev"else (t//2)*4+t%2
def batches(k):return [k+str(j)for j in range(0,GROUP[k][1],N)]
def prep(a,d,nets,reader):
    packet=record(a,d,nets);b,G=physics(packet)
    lift,net,_=learned(packet[0],packet[1],b[0],G,reader)
    q=menu(packet,b,G,lift,net,5,training=False)
    return dict(**q,mu=belief(d,nets)[0],cmd=d["cmd"])
def design(s,m,w,r,i,nets,reader):
    arms=[];check=None
    for tap in TAPS:
        a,b,c=prefix(s,m,w,r,i,tap)
        p=blind(a,b,c)
        actual=collect(s,m,w,r,i,tap)
        values=[]
        for current in (p,actual):
            d=current[1];x,y=before(d)
            if check is None:check=[x,y,d["cmd"][:20],d["meas"][:20]]
            for u,v in zip((x,y,d["cmd"][:20],d["meas"][:20]),check):np.testing.assert_array_equal(u,v)
            values.append(prep(*current,nets,reader))
        np.testing.assert_array_equal(values[0]["history"][:20],values[1]["history"][:20])
        arms.append(packseq(values))
    return packseq(arms)
def run(k,j,out):
    r=GROUP[k][0];m=load_control(["fuse"]);w=weigh()[0][0];reader=models("tangent");nets=ensemble("joint")
    rows=[]
    for t in range(j,j+N):
        i=parent(k,t);s=sw_sample(r,i);rows.append(design(s,m,w,r,i,nets,reader))
        plant.robot.cache_clear()
    d=packseq(rows)
    assert all(np.isfinite(v).all()for v in d.values())
    assert d["move"].shape==(N,2,2,10,39,6)
    # Forecasts at this stage are only used to learn outcome differences, not trajectory labels.
    for key in ("trace","corrected","history"):d[key]=d[key].astype("f")
    np.savez(out/"steps.npz",**d)
    result(dict(part=k,start=j,n=N,valid=int(d["valid"].sum())))
def plan():
    jobs={k+str(j):Task("mx_zrearly.py",(k,j),files=RF)for k,(_,n)in GROUP.items()for j in range(0,n,N)}
    jobs["summary"]=Task("mx_zrearly.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        result(dict(parents=sum(x[1]for x in GROUP.values()),groups=GROUP,branches=4))
    else:run(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
