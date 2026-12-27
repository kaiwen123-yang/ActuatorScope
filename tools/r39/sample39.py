"""Prepare paired synthetic development strata, calibration, future-blind visible and scoring files."""
from base39 import *
from core38 import P1, SPEC
import program_data38 as u
import memory_data38 as mem
import fit37

ROOT=OUT/"data"
ROOT.mkdir(exist_ok=True)
PILOT="newpilot"
CAL=tuple(f"cal{i}" for i in range(8))
TEST=tuple("new_"+k for k in P1)
LOOP=tuple(f"loop{i}"for i in range(8))
ALL=(PILOT,*CAL,*TEST,*LOOP)
FAMILIES=("train","external_mix","future","external")
KINDS=u.KINDS
SPEC[PILOT]=(3900001,64,160,"train")
for group,offset in [(CAL,3901000),(TEST,3902000),(LOOP,3903000)]:
    for j,tag in enumerate(group):
        case=P1[j] if group==TEST else FAMILIES[j%4]
        SPEC[tag]=(offset+j,512,224 if case=="long"else 160,case)


def kinds(tag):
    return KINDS[:2] if tag in CAL else KINDS


def files(tag):
    assert tag in ALL
    return [ROOT/(tag+s)for s in (".view.npz",".label.npz",".json")]


def source():
    return {**mem.source(),**signed(__file__,fit37.motor.__file__,fit37.motor.fit.__file__,
                                    fit37.motor.fit.bank.__file__,u.basic.draw.__file__,u.basic.ref.__file__)}


def data(tag,gold=False):
    last=read(files(tag)[2])
    assert last["version"]==source()and last["spec"]==list(SPEC[tag])
    f=files(tag)[int(gold)]
    assert sha(f)==last["gold"if gold else "visible"]
    return load(f)


def labels(z,states,L):
    q=np.array([L-1])
    x,c,drive=u.teacher_coordinates(z,states,q)
    return dict(teacher=x[:,0],regime=c[:,0],drive=drive[:,0])


def generate(tag):
    fit37.motor.setup()
    seed,n,L,case=SPEC[tag]
    z,cmd,plans,ref,noise,group,gap,restart=u.basic.design(tag)
    visible,hidden=[],[]
    for kind in kinds(tag):
        dev=u.devices(tag,z,kind)
        x,y,_,st=u.simulate(kind,dev,cmd,states=True)
        packet=u.basic.ref.receive(y,noise[:,:L])
        np.testing.assert_array_equal(st[:,-1],x)
        np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
        if kind=="standard":
            nominal=y.copy()
        else:
            if kind=="variable":
                varying=dev
            np.testing.assert_array_equal(varying,dev)
            early=np.arange(L)[None]<dev[:,30,None]
            np.testing.assert_array_equal(nominal[early],y[early])
        if case=="future":
            np.testing.assert_array_equal(x[::2],x[1::2])
            np.testing.assert_array_equal(packet[::2],packet[1::2])
        fit=fit37.calibration(cmd,packet)
        estimates={"fit_"+k:val for k,val in fit.items()if k in ("param","score","normalized","residual")}
        visible.append(dict(cmd=cmd,packet=packet,open=plans,ref=ref,**estimates))
        hidden.append(dict(z=dev,x=x,noise=noise[:,L:],past=y[:,:,:6].astype("f"),
            label=np.repeat([u.basic.LABELS.index(g)for g in group],2),gap=np.repeat(gap,2),
            restart=np.repeat(restart,2),**labels(dev,st,L)))
    v,h,r=files(tag)
    for f,groups in ((v,visible),(h,hidden)):
        save(f,**{k:np.stack([x[k]for x in groups])for k in groups[0]})
    ass=u.assign(tag)
    assert np.array_equal(ass[::2],ass[1::2])
    write(r,dict(visible=sha(v),gold=sha(h),version=source(),spec=SPEC[tag],
              assigned=[int((ass[::2]==s).sum())for s in SEEDS]))
    print(tag,case,n,len(visible),flush=True)


def split():
    import initial_data38 as earlier
    seen,insert=earlier.all_prior()
    for tag in earlier.REF:
        z,cmd,_,_,noise,*_=u.basic.design(tag)
        y=u.previous.simulate(u.previous.parameters(z,tag,"standard")[::2],cmd[::2,:48])[1]
        insert(cmd[::2,:48],u.basic.ref.receive(y,noise[::2,:48]))
    for f in sorted(earlier.Q.joinpath("data").glob("*standard.npz"))+sorted(earlier.Q.joinpath("data").glob("*vary.npz")):
        a=load(f,"cmd","packet")
        insert(a["cmd"][::2],a["packet"][::2])
    assert len(seen)==read(u.S/"split.json")["earlier"]
    for tag in (u.PILOT,*u.ACTIVE):
        v,_,r=u.filenames(tag)
        assert sha(v)==read(r)["visible"]
        x=load(v,"cmd","packet")
        if tag in u.EXAM:
            insert(x["cmd"][0,::2],x["packet"][0,::2])
        else:
            insert(x["cmd"][::4],x["packet"][::4])
    for tag in mem.TAGS:
        x=mem.data(tag)
        insert(x["cmd"][0,::2],x["packet"][0,::2])
    count=len(seen)
    assert count==185120
    hashes={}
    for tag in ALL:
        x=data(tag)
        insert(x["cmd"][0,::2],x["packet"][0,::2])
        assert sha(files(tag)[1])==read(files(tag)[2])["gold"]
        hashes[tag]=sha(files(tag)[2])
    assert len(seen)-count==12352
    write(ROOT/"split.json",dict(inputs=hashes,prior=count,added=len(seen)-count,
            spec={k:SPEC[k]for k in ALL},version=source()))
    print(count,len(seen),flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="queue":
        from jobs39 import job,run
        todo=[job(k,["sample39.py",k],files(k),pool="gpu",deps=[]if k==PILOT else [PILOT])for k in ALL]
        todo.append(job("distinct",["sample39.py","split"],[ROOT/"split.json"],deps=ALL))
        run("sample",todo,dict(cpu=1,gpu=3),check="--check" in sys.argv,reserve=16000)
    elif mode=="split":
        split()
    elif mode in ALL:
        generate(mode)
    else:
        raise ValueError(mode)
