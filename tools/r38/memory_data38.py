"""New M development groups. Same hidden actuator definitions and matched interventions as U."""
import sys
from pathlib import Path
import numpy as np
from core38 import D,DOC,SRC,SEEDS,SPEC,P1,read,load,write,save,signed,sha
from memory_physics38 import M,S
import program_data38 as u
from program_data38 import KINDS,assign
import fit37

TEST=tuple("mm_pred_"+k for k in P1)
LOOP=tuple("mm_loop_"+k for k in ("ordinary","mix","late","moment"))
TAGS=(*TEST,*LOOP)
for i,tag in enumerate(TEST):
    SPEC[tag]=(3806800+i,512,224 if P1[i]=="long"else 160,P1[i])
for i,tag in enumerate(LOOP):
    SPEC[tag]=(3806900+i,512,160,("train","external_mix","future","external")[i])


def source():
    return {**u.signature(),**signed(__file__,fit37.__file__)}


def paths(tag):
    assert tag in TAGS
    f=M/"data"/tag
    return f.with_suffix(".visible.npz"),f.with_suffix(".gold.npz"),f.with_suffix(".json")


def data(tag,gold=False):
    a,b,f=paths(tag)
    target=b if gold else a
    meta=read(f)
    assert meta["source"]==source() and meta["spec"]==list(SPEC[tag])
    assert sha(target)==meta["gold" if gold else "visible"]
    return load(target)


def generate(tag):
    fit37.motor.setup()
    assert read(u.S/"physics.json")["source"]==u.signature()
    seed,n,L,case=SPEC[tag]
    z,cmd,plans,ref,noise,*_=u.basic.design(tag)
    visible,hidden=[],[]
    for kind in KINDS:
        physical=u.devices(tag,z,kind)
        x,y,_,_=u.simulate(kind,physical,cmd)
        packet=u.basic.ref.receive(y,noise[:,:L])
        np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
        if kind=="standard":
            reference=y.copy()
        else:
            if kind=="variable":
                low=physical.copy()
            np.testing.assert_array_equal(low,physical)
            early=np.arange(L)[None]<physical[:,30,None]
            np.testing.assert_array_equal(y[early],reference[early])
        if case=="future":
            np.testing.assert_array_equal(packet[::2],packet[1::2])
            np.testing.assert_array_equal(x[::2],x[1::2])
        fit=fit37.calibration(cmd,packet)
        estimates={"fit_"+k:val for k,val in fit.items()if k in ("param","score","normalized","residual")}
        visible.append(dict(cmd=cmd,packet=packet,open=plans,ref=ref,**estimates))
        hidden.append(dict(z=physical,x=x,noise=noise[:,L:],past=y[:,:,:6].astype("f")))
    a,b,f=paths(tag)
    for q,items in ((a,visible),(b,hidden)):
        save(q,**{k:np.stack([v[k]for v in items])for k in items[0]})
    allocation=assign(tag)
    assert np.array_equal(allocation[::2],allocation[1::2])
    write(f,dict(source=source(),spec=SPEC[tag],visible=sha(a),gold=sha(b),
                selected={str(s):int((allocation[::2]==s).sum())for s in SEEDS}))
    print(tag,n,L,case,flush=True)


def distinct():
    import initial_data38 as earlier
    seen,insert=earlier.all_prior()
    for tag in earlier.REF:
        z,cmd,_,_,noise,*_=u.basic.design(tag)
        y=u.previous.simulate(u.previous.parameters(z,tag,"standard")[::2],cmd[::2,:48])[1]
        insert(cmd[::2,:48],u.basic.ref.receive(y,noise[::2,:48]))
    for f in sorted(earlier.Q.joinpath("data").glob("*standard.npz"))+sorted(earlier.Q.joinpath("data").glob("*vary.npz")):
        a=load(f,"cmd","packet")
        insert(a["cmd"][::2],a["packet"][::2])
    split=read(u.S/"split.json")
    assert split["earlier"]==len(seen)
    for tag in (u.PILOT,*u.ACTIVE):
        v,_,r=u.filenames(tag)
        assert sha(v)==read(r)["visible"]
        x=load(v,"cmd","packet")
        if tag in u.EXAM:
            insert(x["cmd"][0,::2],x["packet"][0,::2])
        else:
            insert(x["cmd"][::4],x["packet"][::4])
    count=len(seen)
    assert count==split["earlier"]+split["additional_parents"]
    records={}
    for tag in TAGS:
        a,b,r=paths(tag)
        x=data(tag)
        insert(x["cmd"][0,::2],x["packet"][0,::2])
        assert sha(b)==read(r)["gold"]
        records[tag]=read(r)
    assert len(seen)-count==6144
    write(S/"distinct.json",dict(rows=records,prior=count,new=len(seen)-count,signature=source()))
    print(count,len(seen),flush=True)


def run():
    # Private coordinator for just the twelve registered inputs. It needs one GPU lane for calibration.
    import fcntl
    p=(M/"state/input.lock").open("a")
    fcntl.flock(p,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for tag in TAGS:
        a,b,q=paths(tag)
        if not q.is_file():
            generate(tag)
        assert read(q)["source"]==source() and read(q)["gold"]==sha(b) and read(q)["visible"]==sha(a)
    distinct()


if __name__=="__main__":
    if sys.argv[1]=="after":
        from after38 import wait_stage
        wait_stage(sys.argv[2])
        run()
    elif sys.argv[1]=="all":
        run()
    elif sys.argv[1]=="distinct":
        distinct()
    else:
        generate(sys.argv[1])
