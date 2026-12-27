"""Fresh C intervention roots, with the same teacher and shared initial evidence."""
from base39 import *
import alias_data39 as alias
import probe_data39 as probe
import clock_data39 as check
from sample39 import FAMILIES,u,SPEC,KINDS,fit37
from program_predict38 import profile

BASE=OUT/"rays"
BASE.mkdir(exist_ok=True)
TAGS=tuple("bank"+str(i)for i in range(4))
for i,k in enumerate(TAGS):
    SPEC[k]=(3908100+i,512,160,FAMILIES[i])


def files(k):
    assert k in TAGS
    return [BASE/(k+p)for p in (".input.npz",".state.npz",".json")]


def signature():
    return {**alias.version(),**signed(__file__,check.__file__)}


def get(k,gold=False):
    *paths,meta=files(k)
    q=read(meta)
    f=paths[int(gold)]
    assert q["source"]==signature() and q["spec"]==list(SPEC[k]) and sha(f)==q["hash"][int(gold)]
    return load(f)


def create(tag):
    fit37.motor.setup()
    z,cmd,_,ref,noise,*_=u.basic.design(tag)
    base=[]
    labels=[]
    for k in KINDS:
        dev=u.devices(tag,z,k)
        x,y,_,_=u.simulate(k,dev,cmd)
        packet=u.basic.ref.receive(y,noise[:,:160])
        fp=fit37.calibration(cmd,packet)
        np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
        if SPEC[tag][3]=="future":
            np.testing.assert_array_equal(packet[::2],packet[1::2])
            np.testing.assert_array_equal(x[::2],x[1::2])
        base.append(dict(cmd=cmd,packet=packet,ref=ref[:,:20],
                  **{"fit_"+a:b for a,b in fp.items()if a in ("param","score","normalized","residual")}))
        labels.append(dict(past=y[:,:,:6].astype("f"),x=x,z=dev,noise=noise[:,160:180]))
    x,b,r=files(tag)
    for f,rows in ((x,base),(b,labels)):
        save(f,**{k:np.stack([v[k]for v in rows])for k in rows[0]})
    write(r,dict(source=signature(),spec=SPEC[tag],hash=[sha(x),sha(b)]))
    print(tag,flush=True)


def check_split():
    s=alias.sample
    seen=set()
    def insert(cmd,packet):
        for c,x in zip(cmd,packet,strict=True):
            k=digest(c[:48].astype("d")),digest(x[:48].astype("d"))
            assert k not in seen
            seen.add(k)
    for tag in (u.PILOT,*u.ACTIVE):
        a=u.data(tag)
        if tag in u.EXAM:
            insert(a["cmd"][0,::2],a["packet"][0,::2])
        else:
            insert(a["cmd"][::4],a["packet"][::4])
    for tag in s.mem.TAGS:
        a=s.mem.data(tag)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for tag in s.ALL:
        a=s.data(tag)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for tag in (probe.PILOT,*probe.TAGS):
        a=probe.view(tag)
        insert(a["cmd"][0],a["packet"][0])
    for tag in alias.ALL:
        a=alias.get(tag)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    for tag in check.NAMES:
        a=check.get(tag)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    prior=len(seen)
    for tag in TAGS:
        a=get(tag)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    assert len(seen)==prior+2048
    write(BASE/"split.json",dict(prior=prior,new=2048,spec={k:SPEC[k]for k in TAGS},
                 hashes={k:sha(files(k)[2])for k in TAGS}))
    print(prior,len(seen),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="queue":
        from jobs39 import job,run
        jobs=[job(k,["ray_data39.py",k],files(k),pool="gpu",sources=[SRC/"clock_data39.py"])for k in TAGS]
        jobs.append(job("split",["ray_data39.py","split"],[BASE/"split.json"],deps=TAGS))
        run("raydata",jobs,dict(cpu=1,gpu=1),reserve=9500,check="--check"in sys.argv)
    elif sys.argv[1]=="split":
        check_split()
    else:
        create(sys.argv[1])
