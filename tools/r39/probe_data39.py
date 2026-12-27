"""Additional A development parents. No paired latent identity is an observer feature."""
from base39 import *
import sample39 as sample
from sample39 import u,fit37,SPEC,mem
from base37 import SIGMA,UNIT
import initial_data38 as previous
from scipy.special import log_ndtr,expit

ROOT=OUT/"probe"
ROOT.mkdir(exist_ok=True)
PILOT="probe0"
GROUPS=("stationary","load","dry","gear","clock","mix","external","late")
TAGS=tuple("probe_"+g for g in GROUPS)
AMPLITUDE=np.array([0.,.003,-.003,.009,-.009])
KIND=("standard","unknown")
SPEC[PILOT]=(3904999,64,160,"load")
for i,g in enumerate(TAGS):
    SPEC[g]=(3905000+i,512,160,GROUPS[i])


def signature():
    return {**sample.source(),**signed(__file__,previous.__file__)}


def files(tag):
    assert tag in (PILOT,*TAGS)
    return [ROOT/(tag+suffix)for suffix in (".view.npz",".label.npz",".json")]


def design(tag):
    seed,n,L,case=SPEC[tag]
    rng=np.random.default_rng([390531,seed])
    raw,u0=u.basic.draw.devices(seed,n,L,rng.random(n)<.35,np.zeros(n,bool))
    u0[:,-20:]=0.
    z=np.column_stack([np.repeat(raw,2,axis=0),np.zeros(n*2)])
    label="load" if case=="late"else case
    u.basic.draw.intervene(z,np.full(n,label),np.full(n,L+4*int(case=="late")),rng)
    if case=="external":
        z[1::2,16]=L
        z[1::2,23]=rng.choice([-1.,1.],n)*rng.uniform(.04,.15,n)
    noise=rng.normal(size=(n,L+20,3))*SIGMA
    amp=rng.uniform(.025,.075,n)*rng.choice([-1.,1.],n)
    tick=np.arange(20)[None]
    delay=rng.permutation(n)%2*4
    first=np.clip((tick+1-delay[:,None])/7.,0.,1.)
    target=(amp[:,None]*(first-1.65*np.clip((tick-10.)/6.,0.,1.))).astype("f")
    plans=target[:,None,:4]+AMPLITUDE[None,:,None]*np.array([0.,1.,-1.,0.])
    assert abs(plans).max()<=.15 and abs(np.diff(plans,axis=2,prepend=0.)).max()<=.047
    assert (plans[:,:,0]==plans[:,:1,0]).all()and(plans[:,:,3]==plans[:,:1,3]).all()
    return z,u0,target,plans,noise,delay


def generate(tag):
    seed,n,L,case=SPEC[tag]
    fit37.motor.setup()
    z,cmd,ref,plans,noise,delay=design(tag)
    assert np.array_equal(cmd[:,-1],np.zeros(n))
    views,labels=[],[]
    for kind in KIND:
        dev=u.devices(tag,z,kind)
        x,past,_,_=u.simulate(kind,dev,np.repeat(cmd,2,0))
        np.testing.assert_array_equal(x[::2],x[1::2])
        np.testing.assert_array_equal(past[::2],past[1::2])
        packet=u.basic.ref.receive(past[::2],noise[:,:L])
        fit=fit37.calibration(cmd,packet)
        visible={"fit_"+k:a for k,a in fit.items()if k in ("param","score","normalized","residual")}
        views.append(dict(cmd=cmd,packet=packet,ref=ref,plans=plans,**visible))
        labels.append(dict(z=dev,x=x,past=past[:,:,:6],noise=np.repeat(noise[:,L:],2,0),delay=delay))
    v,g,p=files(tag)
    for f,rows in ((v,views),(g,labels)):
        save(f,**{k:np.stack([d[k]for d in rows])for k in rows[0]})
    write(p,dict(view=sha(v),hidden=sha(g),spec=SPEC[tag],source=signature()))
    print(tag,case,n,flush=True)


def view(tag,gold=False):
    a,b,r=files(tag)
    rec=read(r)
    assert rec["source"]==signature()and rec["spec"]==list(SPEC[tag])
    x=b if gold else a
    assert rec["hidden"if gold else "view"]==sha(x)
    return load(x)


def distinct():
    seen,insert=previous.all_prior()
    for k in previous.REF:
        z,cmd,_,_,noise,*_=u.basic.design(k)
        y=u.previous.simulate(u.previous.parameters(z,k,"standard")[::2],cmd[::2,:48])[1]
        insert(cmd[::2,:48],u.basic.ref.receive(y,noise[::2,:48]))
    for pat in ("*standard.npz","*vary.npz"):
        for f in sorted((previous.Q/"data").glob(pat)):
            a=load(f,"cmd","packet")
            insert(a["cmd"][::2],a["packet"][::2])
    for k in (u.PILOT,*u.ACTIVE):
        a=u.data(k)
        if k in u.EXAM:
            insert(a["cmd"][0,::2],a["packet"][0,::2])
        else:
            insert(a["cmd"][::4],a["packet"][::4])
    for k in mem.TAGS:
        a=mem.data(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for k in sample.ALL:
        a=sample.data(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    before=len(seen)
    assert before==197472
    for k in (PILOT,*TAGS):
        a=view(k)
        insert(a["cmd"][0],a["packet"][0])
        assert read(files(k)[-1])["hidden"]==sha(files(k)[1])
    assert len(seen)==201632
    write(ROOT/"split.json",dict(source=signature(),prior=before,added=len(seen)-before,
            hashes={k:sha(files(k)[-1])for k in (PILOT,*TAGS)}))
    print(before,len(seen),flush=True)


def log_bin(y,mu):
    # Reflect the positive half line before subtracting CDFs. No cancellation of two ones in the tail.
    distance=abs(y-mu)
    hi=log_ndtr((.5*UNIT-distance)/SIGMA)
    lo=log_ndtr((-.5*UNIT-distance)/SIGMA)
    return hi+np.log(-np.expm1(lo-hi))


def conditional(actual,predicted):
    # input dims: parent, true arm, prefix, packet, channel. Return Pr(H=1 | Y), for each real trace.
    left=log_bin(actual,predicted[:,:1])
    right=log_bin(actual,predicted[:,1:])
    lr=(right-left).sum(-1).cumsum(-1)
    posterior=expit(lr)
    assert np.isfinite(lr).all()
    return np.concatenate([.5*np.ones_like(posterior[...,:1]),posterior],-1)


def pilot():
    from scipy.special import ndtr
    y=np.arange(-100,101)[:,None]*UNIT
    r=log_bin(y,0.)
    assert np.isfinite(r).all()
    np.testing.assert_allclose(np.exp(r).sum(0),1.,rtol=0.,atol=2.e-13)
    direct=ndtr((y+.5*UNIT)/SIGMA)-ndtr((y-.5*UNIT)/SIGMA)
    np.testing.assert_allclose(np.exp(r),direct,rtol=0.,atol=2.e-15)
    a=np.random.default_rng(393311).normal(size=(12,2,5,4,3))*SIGMA
    posterior=conditional(a,a)
    np.testing.assert_allclose(posterior+conditional(a,a[:,::-1]),1.,rtol=0.,atol=3.e-16)
    assert (conditional(a,np.repeat(a[:,:1],2,axis=1))==.5).all()
    print("log bins",r.size,"label symmetry",posterior.size)


if __name__=="__main__":
    if sys.argv[1]=="queue":
        from jobs39 import job,run
        jobs=[job(k,["probe_data39.py",k],files(k),pool="gpu",deps=[]if k==PILOT else [PILOT])
              for k in (PILOT,*TAGS)]
        jobs.append(job("distinct",["probe_data39.py","distinct"],[ROOT/"split.json"],deps=(PILOT,*TAGS)))
        run("probe_inputs",jobs,dict(cpu=1,gpu=1),reserve=8200,check="--check"in sys.argv)
    elif sys.argv[1]=="distinct":
        distinct()
    elif sys.argv[1]=="pilot":
        pilot()
        generate(PILOT)
    else:
        generate(sys.argv[1])
