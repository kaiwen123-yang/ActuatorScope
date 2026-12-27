"""New policy-routing parents. Cold-start signatures are compared before use."""
from base39 import *
import delayed_data39 as past
from delayed_data39 import u,SPEC,KINDS,FAMILIES,fit37
from jobs39 import run,job

D=OUT/"early"
for key in ("input","initial","training","choose","actual","tables","test","locks"):
    (D/key).mkdir(exist_ok=True,parents=True)
PILOT="ahead_pilot"
SPLIT=D/"input/split.json"
CHOOSE=tuple(f"ahead_cal{i}"for i in range(4))
REVIEW=tuple(f"ahead_check{i}"for i in range(4))
TEST=tuple(f"ahead_test{i}"for i in range(8))
GROUPS=(CHOOSE,REVIEW,TEST)
ALL=(PILOT,*CHOOSE,*REVIEW,*TEST)
TRAIN=past.TEST
SPEC[PILOT]=(3917099,64,160,"future")
for group,start in zip(GROUPS,(3917100,3917104,3917200),strict=True):
    for i,key in enumerate(group):
        SPEC[key]=(start+i,1024,160,FAMILIES[i%4])


def programs(tag):
    return KINDS if tag in TEST or tag==PILOT else KINDS[:2]


def sources():
    return {**past.signature(),**signed(__file__)}


def files(tag):
    if tag in TRAIN:
        return past.files(tag)
    assert tag in ALL
    return [D/"input"/(tag+q)for q in (".visible.npz",".plant.npz",".json")]


def generate(tag):
    fit37.motor.setup()
    params,cmd,_,ref,noise,*_=u.basic.design(tag)
    seen=[]
    target=[]
    for program in programs(tag):
        theta=u.devices(tag,params,program)
        state,y,_,_=u.simulate(program,theta,cmd)
        received=u.basic.ref.receive(y,noise[:,:160])
        np.testing.assert_array_equal(received[::2,:48],received[1::2,:48])
        if SPEC[tag][3]=="future":
            np.testing.assert_array_equal(state[::2],state[1::2])
            np.testing.assert_array_equal(received[::2],received[1::2])
        chunks=[fit37.calibration(cmd[j:j+1024],received[j:j+1024])for j in range(0,len(cmd),1024)]
        prior={"fit_"+k:np.concatenate([x[k]for x in chunks])for k in ("param","normalized","residual","score")}
        seen.append(dict(cmd=cmd,packet=received,ref=ref[:,:20],**prior))
        target.append(dict(x=state,z=theta,noise=noise[:,160:180],past=y[:,:,:6].astype("f")))
    v,t,r=files(tag)
    for path,records in ((v,seen),(t,target)):
        save(path,**{k:np.stack([x[k]for x in records])for k in records[0]})
    write(r,dict(sources=sources(),seed=SPEC[tag],programs=programs(tag),seen=sha(v),teacher=sha(t)))
    print(tag,SPEC[tag],len(seen),flush=True)


def get(tag,gold=False):
    if tag in TRAIN:
        # Only the two development programs are available in this role.
        assert not gold
        return {k:x[:2]for k,x in past.get(tag).items()}
    a,b,r=files(tag)
    meta=read(r)
    assert meta["sources"]==sources() and meta["seed"]==list(SPEC[tag])
    f=b if gold else a
    assert meta["teacher"if gold else "seen"]==sha(f)
    return load(f)


def split():
    seen,insert=past.census.census()
    for tag in past.units.ALL:
        a=past.units.get(tag)
        insert(a["cmd"],a["packet"][:,0])
    for tag in past.branch.ALL:
        a=past.branch.get(tag)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    for tag in (past.previous.PILOT,*past.previous.TEST):
        a=past.previous.get(tag)
        insert(a["cmd"][::2],a["packet"][::2])
    for tag in past.ALL:
        a=past.get(tag)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    n=len(seen)
    assert n==247328,n
    ledger={}
    for tag in ALL:
        v=get(tag)
        insert(v["cmd"][0,::2],v["packet"][0,::2])
        ledger[tag]=dict(verified=sha(files(tag)[-1]),design=SPEC[tag])
    assert len(seen)==263776
    write(SPLIT,dict(data=ledger,prior=n,added=16448,total=len(seen)))
    print(n,len(seen),flush=True)


def graph():
    for tag in ALL:
        yield job(tag,["early_data39.py",tag],files(tag),sources=[Path(past.__file__)],
               deps=[]if tag==PILOT else [PILOT],pool="gpu")
    yield job("census",["early_data39.py","split"],[SPLIT],deps=ALL,inputs=[past.LOCK])


if __name__=="__main__":
    if "queue"in sys.argv:
        run("earlydata",graph(),dict(cpu=1,gpu=2),reserve=17800,check="--check"in sys.argv)
    elif sys.argv[1]=="split":
        split()
    else:
        generate(sys.argv[1])
