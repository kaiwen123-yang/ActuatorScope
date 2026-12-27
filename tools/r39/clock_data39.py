"""Single-device timing roots, calibration-only GPU work and checks of initial histories."""
from base39 import *
import sample39 as s
import alias_data39 as d
from sample39 import u,fit37,SPEC

ROOT=OUT/"clock"
ROOT.mkdir(exist_ok=True)
NAMES=tuple(f"timing_{j}"for j in range(4))
HELD=8
TIMED=48
for j,name in enumerate(NAMES):
    SPEC[name]=(3908000+j,64,160,s.FAMILIES[j])


def names(tag):
    assert tag in NAMES
    return [ROOT/(tag+x)for x in (".visible.npz",".label.npz",".json")]


def get(tag,truth=False):
    p=names(tag)
    assert sha(p[int(truth)])==read(p[-1])["hidden"if truth else "view"]
    return load(p[int(truth)])


def trial(tag):
    z,u0,plans,ref,noise,*_=u.basic.design(tag)
    visible,hidden=[],[]
    for kind in u.KINDS:
        dev=u.devices(tag,z,kind)
        x,y,_,_=u.simulate(kind,dev,u0)
        packet=u.basic.ref.receive(y,noise[:,:160])
        np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
        fit=fit37.calibration(u0,packet)
        visible.append(dict(cmd=u0,packet=packet,ref=ref[:,:20],
                    **{"fit_"+key:a for key,a in fit.items() if key in ("param","score","normalized","residual")}))
        hidden.append(dict(x=x,z=dev,past=y[:,:,:6].astype("f"),noise=noise[:,160:180]))
    a,b,r=names(tag)
    for path,items in ((a,visible),(b,hidden)):
        save(path,**{k:np.stack([v[k]for v in items])for k in items[0]})
    write(r,dict(view=sha(a),hidden=sha(b),spec=SPEC[tag],source={**s.source(),**signed(__file__)}))
    print(tag,flush=True)


def run():
    fit37.motor.setup()
    seen=set()
    for k in (*u.TRAIN,u.VALID,u.PILOT,*s.ALL,*d.ALL):
        if k in s.ALL:
            a=s.data(k)
            x,y=a["cmd"][0,::2,:48],a["packet"][0,::2,:48]
        elif k in d.ALL:
            a=d.get(k)
            x,y=a["cmd"][::2,0,:48],a["packet"][::2,0,:48]
        else:
            a=u.data(k)
            x,y=a["cmd"][::4,:48],a["packet"][::4,:48]
        for i,j in zip(x,y,strict=True):
            seen.add((digest(i),digest(j)))
    count=len(seen)
    for tag in NAMES:
        trial(tag)
        v=get(tag)
        for i,y in zip(v["cmd"][0,::2,:48],v["packet"][0,::2,:48],strict=True):
            sig=digest(i),digest(y)
            assert sig not in seen
            seen.add(sig)
    assert len(seen)==count+256
    write(ROOT/"groups.json",dict(prior=count,added=256,sources={k:sha(names(k)[2])for k in NAMES},
                   profiles=u.KINDS,pilot=HELD,timed=TIMED))


if __name__=="__main__":
    run()
