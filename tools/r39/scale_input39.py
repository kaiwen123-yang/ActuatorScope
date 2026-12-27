"""Check the two true unit copies and all earlier calibration windows before trial use."""
from base39 import *
import scale_data39 as d
from scale_data39 import G,ALL,TEST,PILOT,KINDS,SPEC,SCALES,u
from jobs39 import job,run
import alias_data39 as alias
import dual_data39 as dual
import clock_data39 as clock
import ray_data39 as bank

SPLIT=G/"input/split.json"


def census():
    old=alias.probe.previous
    seen,insert=old.all_prior()
    for k in old.REF:
        z,cmd,_,_,noise,*_=u.basic.design(k)
        x=u.previous.simulate(u.previous.parameters(z,k,"standard")[::2],cmd[::2,:48])[1]
        insert(cmd[::2,:48],u.basic.ref.receive(x,noise[::2,:48]))
    for pat in ("*standard.npz","*vary.npz"):
        for f in sorted((old.Q/"data").glob(pat)):
            x=load(f,"cmd","packet")
            insert(x["cmd"][::2],x["packet"][::2])
    for k in (u.PILOT,*u.ACTIVE):
        x=u.data(k)
        if k in u.EXAM:
            insert(x["cmd"][0,::2],x["packet"][0,::2])
        else:
            insert(x["cmd"][::4],x["packet"][::4])
    s=alias.sample
    for tags,getter in ((s.mem.TAGS,s.mem.data),(s.ALL,s.data),(clock.NAMES,clock.get),(bank.TAGS,bank.get)):
        for k in tags:
            x=getter(k)
            insert(x["cmd"][0,::2],x["packet"][0,::2])
    for k in (alias.probe.PILOT,*alias.probe.TAGS):
        x=alias.probe.view(k)
        insert(x["cmd"][0],x["packet"][0])
    for k in alias.ALL:
        x=alias.get(k)
        insert(x["cmd"][::2,0],x["packet"][::2,0])
    for k in dual.ALL:
        x=dual.get(k)
        insert(x["cmd"][::2],x["packet"][::2])
    assert len(seen)==224544,len(seen)
    return seen,insert


def split():
    seen,insert=census()
    n=len(seen)
    records={}
    rows=[]
    for tag in ALL:
        v=d.get(tag)
        cal=d.prior(tag)
        reading=d.read_anchor(tag)
        np.testing.assert_array_equal(reading["estimate"],d.estimate(reading["reading"]))
        np.testing.assert_array_equal(v["packet"][:,0],v["packet"][:,1])
        for item in cal.values():
            np.testing.assert_array_equal(item[:,0],item[:,1])
        insert(v["cmd"],v["packet"][:,0])
        a,f,g=[sha(q(tag)[-1])for q in (d.inputs,d.calibrated,d.anchors)]
        records[tag]=dict(contacts=a,initial=f,anchors=g,driver=KINDS[tag],spec=SPEC[tag])
        for rec in read(d.inputs(tag)[-1])["checks"]:
            rows.append(dict(group=tag,driver=KINDS[tag],case=SPEC[tag][3],scale=rec["scale"],
                parents=rec["parents"],same=rec["same"],**dict(zip(("state","outputs","grid","substates"),
                    rec["max_delta"],strict=True))))
    assert len(seen)==n+4160
    export(G/"report/scale_history.csv",rows)
    write(SPLIT,dict(prior=n,new=len(seen)-n,groups=records,source=signed(__file__,d.__file__)))
    print(n,len(seen),flush=True)


def test():
    v=d.get(PILOT)
    h=d.get(PILOT,True)
    raw=d.read_anchor(PILOT)
    n=16
    alt,effort=d.fixture(PILOT,sub=8,selected=n)
    gap=abs(d.estimate(alt)[...,0]-raw["estimate"][:n,...,0])
    p,cmd,ref,noise=d.devices(PILOT)
    out=[]
    for kind in u.KINDS:
        base=u.simulate(kind,p,cmd,grid=True,states=True)
        for s in SCALES:
            x,w,g=d.factors(s)
            trial=d.physical(kind,p,cmd,s)
            err=[float(abs(z-a*c).max())for z,a,c in zip(trial,base,(x,w,g,x),strict=True)]
            if s in (1.,2.):
                assert not max(err)
            # An unscaled external actuation should be dynamically equivalent to adding T/lambda at reference units.
            ext=d.physical(kind,p,cmd,s,d.WIDTH)
            ref_units=d.physical(kind,p,cmd,1.,d.WIDTH/s)
            force_error=max(float(abs(a-b*c).max())for a,b,c in zip(ext,ref_units,(x,w,g,x),strict=True))
            assert force_error<1.e-8
            pixels=u.basic.ref.receive(ext[1],noise[:,:160])
            neutral=u.basic.ref.receive(trial[1],noise[:,:160])
            out.append(dict(program=kind,scale=float(s),root_count=len(cmd),error=max(err),
              newton_balance=force_error,distinct=int((pixels!=neutral).any((1,2)).sum())))
    write(G/"report/scale_pilot.json",dict(cases=out,smaller_step_roots=n,
          changed=int((gap>0.).sum()),estimates=int(gap.size),mean_gap=float(gap.mean()),
          maximum_gap=float(gap.max()),sources=signed(__file__,d.__file__)))
    print(max(r["error"]for r in out),max(r["newton_balance"]for r in out),gap.max(),flush=True)


def graph():
    a=SRC/"scale_data39.py"
    for tag in TEST:
        yield job(tag,[a.name,"create",tag],d.inputs(tag),sources=[Path(__file__)])
    for tag in TEST:
        yield job("cal_"+tag,[a.name,"fit",tag],d.calibrated(tag),deps=[tag],pool="gpu",sources=[Path(__file__)])
        yield job("anchor_"+tag,[a.name,"anchor",tag],d.anchors(tag),deps=[tag],sources=[Path(__file__)])
    yield job("census",["scale_input39.py","split"],[SPLIT,G/"report/scale_history.csv"],
        deps=[s+k for s in ("cal_","anchor_")for k in TEST],sources=[a],
        inputs=[G/"report/scale_pilot.json",dual.D/"input/split.json",*[f(PILOT)[-1]
            for f in (d.inputs,d.anchors,d.calibrated)]])


if __name__=="__main__":
    if "test"in sys.argv:
        test()
    elif "split"in sys.argv:
        split()
    else:
        run("scaledata",graph(),dict(cpu=5,gpu=1),reserve=11500,check="--check"in sys.argv)
