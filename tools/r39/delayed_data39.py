"""Fresh calibration, review and closed-loop development roots for intervention timing."""
from base39 import *
import recourse_data39 as previous
import branch_data39 as branch
import scale_input39 as census
import scale_data39 as units
from sample39 import SPEC,u,fit37,KINDS,FAMILIES
from jobs39 import job,run

D=OUT/"delay"
for directory in ("input","pilot","select","review","loop","report","score"):
    (D/directory).mkdir(exist_ok=True,parents=True)
PILOT="timelag_pre"
CAL=tuple("timelag_cal%d"%i for i in range(8))
TEST=tuple("timelag_test%d"%i for i in range(8))
ALL=(PILOT,*CAL,*TEST)
SPEC[PILOT]=(3916099,64,160,"future")
for tags,base in ((CAL,3916100),(TEST,3916200)):
    for i,tag in enumerate(tags):
        SPEC[tag]=(base+i,512,160,FAMILIES[i%4])
LOCK=D/"input/split.json"


def signature():
    return {**previous.source(),**signed(__file__,u.__file__,fit37.__file__)}


def kinds(tag):
    return KINDS[:2]if tag in CAL else KINDS


def files(tag):
    return [D/"input"/(tag+ext)for ext in (".visible.npz",".object.npz",".json")]


def create(tag):
    fit37.motor.setup()
    z,cmd,_,ref,noise,*_=u.basic.design(tag)
    rows=[]
    hidden=[]
    for k in kinds(tag):
        dev=u.devices(tag,z,k)
        x,y,_,_=u.simulate(k,dev,cmd)
        a=u.basic.ref.receive(y,noise[:,:160])
        np.testing.assert_array_equal(a[::2,:48],a[1::2,:48])
        if SPEC[tag][3]=="future":
            np.testing.assert_array_equal(x[::2],x[1::2])
            np.testing.assert_array_equal(a[::2],a[1::2])
            assert ((dev[1::2,16]>=160)&(dev[1::2,16]<=168)).all()
        seen=fit37.calibration(cmd,a)
        estimates={"fit_"+name:w for name,w in seen.items()if name in ("param","score","normalized","residual")}
        rows.append(dict(cmd=cmd,packet=a,ref=ref[:,:20],**estimates))
        hidden.append(dict(x=x,z=dev,noise=noise[:,160:180],past=y[:,:,:6].astype("f")))
    f,g,r=files(tag)
    for dest,images in ((f,rows),(g,hidden)):
        save(dest,**{name:np.stack([q[name]for q in images])for name in images[0]})
    write(r,dict(sources=signature(),subject=tag,spec=SPEC[tag],inputs=sha(f),plant=sha(g),programs=kinds(tag)))
    print(tag,SPEC[tag],flush=True)


def get(tag,truth=False):
    f,g,r=files(tag)
    assert tag in ALL
    meta=read(r)
    assert meta["sources"]==signature()and meta["spec"]==list(SPEC[tag]) and meta["programs"]==list(kinds(tag))
    p=g if truth else f
    assert meta["plant"if truth else "inputs"]==sha(p)
    return load(p)


def split():
    seen,insert=census.census()
    for tag in units.ALL:
        a=units.get(tag)
        insert(a["cmd"],a["packet"][:,0])
    for tag in branch.ALL:
        a=branch.get(tag)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    for tag in (previous.PILOT,*previous.TEST):
        a=previous.get(tag)
        insert(a["cmd"][::2],a["packet"][::2])
    before=len(seen)
    assert before==239072
    ids={}
    for tag in ALL:
        a=get(tag)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
        ids[tag]=dict(spec=SPEC[tag],sha=sha(files(tag)[2]))
    assert len(seen)==before+8256
    write(LOCK,dict(prior=before,new=8256,parents=len(seen),groups=ids))
    print(before,len(seen),flush=True)


def graph():
    for tag in ALL:
        yield job(tag,["delayed_data39.py",tag],files(tag),pool="gpu",sources=[Path(previous.__file__)])
    yield job("distinct",["delayed_data39.py","split"],[LOCK],deps=ALL,inputs=[previous.SPLIT])


if __name__=="__main__":
    if "queue"in sys.argv:
        run("delaydata",graph(),dict(cpu=1,gpu=1),reserve=15900,check="--check"in sys.argv)
    elif sys.argv[1]=="split":
        split()
    else:
        create(sys.argv[1])
