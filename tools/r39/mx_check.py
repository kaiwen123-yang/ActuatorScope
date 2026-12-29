"""Fast gates for the MX arm simulator. Original B18 trajectory records remain immutable."""
from mx_core import *
import csv
import argparse

import handover39 as b18
import engine26

def b18_case(i,release,mode,method,gain=.14,sub=2,block=50):
    q,delta,W,k,fd,load=b18.signals(i,release)
    obj=Arm(q,delta,sub=sub)
    h=b18.Controller(q,W,method,mode,gain)
    e=env_for(1,len(fd),obj.geo.p0[2],k,5.)
    e[:,1]=load
    cmd=[];hist=[];zs=[];clips=0
    for tick in range(0,len(fd),PERIOD):
        _,_,_,j,p=obj.geo.terms(obj.x[12:18])
        f=b18.force_instant(obj.geo.p0[2]-p[2],j[2]@obj.x[18:24],k)
        u,est,seen,limit=h.step(tick,obj.x[12:18],obj.x[24:30],f if mode=="normal" else None,
                                fd[tick],load[tick] if method=="privileged" else None)
        clips+=int(limit)
        for start in range(tick,tick+PERIOD,block):
            stop=min(start+block,tick+PERIOD)
            z=obj.step(u,e[start:stop]);zs.append(z)
            cmd.append(np.tile(u,(len(z),1)))
            hist.append(np.column_stack((z[:,50],fd[start:stop],load[start:stop],np.full(len(z),est),
                        np.full(len(z),seen),z[:,46]-obj.geo.p0[2])))
    z=np.concatenate(zs)
    return (np.concatenate(hist),np.concatenate(cmd),z[:,44:47]-obj.geo.p0,z[:,24:30],z[:,32:38],
            z[:,12:18],np.any(abs(z[:,38:44])>plant.CAP,axis=1),clips)

def reproduce(i):
    records=SRC.parents[1]/"experiments/r39"
    with (records/"handover_runs.csv").open() as f:
        r=[line for line in csv.DictReader(f) if int(line["parent"])==i]
    out=[];worst=0.
    for release in (False,True):
        for mode in b18.SENSORS:
            for method in b18.METHODS:
                z=b18_case(i,release,mode,method)
                for period,s,t in [("all",0,3800),("taken",1600,2400),("after",2400,3800)]:
                    rows=[a for a in r if (a["suffix"],a["mode"],a["method"],a["period"])==
                          ("handover" if release else "carry",mode,method,period)]
                    assert len(rows)==1
                    m=b18.measures(z,s,t)
                    diff=max(abs(m[k]-float(rows[0][k])) for k in m)
                    worst=max(worst,diff)
                    assert diff<2.e-7,(i,release,mode,method,period,diff)
                    out.append(len(m))
    assert len(out)==60
    return sum(out),worst

def mechanics(i):
    q,F,delta=plant.sample(3991100,i)
    sim=Arm(q,delta)
    t=np.arange(50)
    u=q+.006*np.sin(t[:,None]*.06+np.arange(6))
    e=env_for(0,len(t))
    start=sim.state()
    ref=sim.step(u,e)
    sim.restore(start)
    seg=np.concatenate([sim.step(u[s:z],e[s:z]) for s,z in ((0,1),(1,18),(18,50))])
    np.testing.assert_array_equal(ref,seg)
    sim.restore(start)
    alt=u.copy();alt[20:,1]-=.002
    aft=sim.step(alt,e)
    t0=20+plant.DELAY_MS[1]
    np.testing.assert_array_equal(ref[:t0],aft[:t0])
    np.testing.assert_array_equal(ref[t0,:38],aft[t0,:38])
    assert ref[t0,39]!=aft[t0,39]
    p=plant.Plant(0.,q,delta)
    x,y,b,_=p.trajectory(u,np.zeros((len(t),3)),2)
    err=abs(np.c_[ref[:,:30],ref[:,32:47]]-np.c_[x.reshape(len(t),-1),b,y]).max()
    assert err<1.e-8,err
    direction=F/np.linalg.norm(F)
    wire=env_for(3,len(t),k=1500.,c=10.)
    wire[:,9:12]=direction
    sim.restore(start)
    a=sim.step(u,wire)
    b=engine26.Simulator(0.,q).run(delta,u,wire=np.r_[direction,1500.,10.])
    wt=abs(np.c_[a[:,:30],a[:,32:47],a[:,50]]-b[:,:46]).max()
    assert wt<1e-7,wt
    mass=.2+.2*(i%3);k=1700.
    tab=env_for(2,300,sim.geo.p0[2]+mass*9.81/k,k,12.)
    tab[:,5:9]=[mass,1600.,12.,1.]
    sim.restore(start)
    static=sim.step(q,tab[:50])
    assert abs(static[:,52]-mass*9.81).max()<1e-9 and abs(static[:,51]).max()<1.e-9
    u=q+.025*sim.geo.inv[:,2]*ramp(np.arange(300),0,150)[:,None]
    z=sim.step(u,tab)
    v=np.r_[z[:,31],sim.x[31]]
    bal=abs(mass*(np.diff(v)/.001+9.81)-z[:,72]-z[:,73]).max()
    assert bal<1.e-9 and np.all(z[:,52]>=0.) and np.max(z[:,51])>0
    np.testing.assert_array_equal(z[:,56],-z[:,51])
    return err,wt,bal

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("physics","b18"))
    p.add_argument("begin",type=int)
    p.add_argument("end",type=int)
    p.add_argument("file",type=Path,nargs="?",default=Path(os.environ.get("MX_OUT","."))/"result.json")
    a=p.parse_args()
    rows=[]
    for i in range(a.begin,a.end):
        result=(mechanics if a.kind=="physics" else reproduce)(i)
        row=dict(i=i,values=[float(x) for x in result])
        print(row,flush=True);rows.append(row)
    assert rows
    write(a.file,rows)
