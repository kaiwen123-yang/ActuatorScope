"""Shared split, visibility and paired mechanism construction. Source labels never enter model.forward."""
from common import *
import b2_plant as b
from concurrent.futures import ProcessPoolExecutor
import sys
# A synthetic parent holds one device and all interventions. Materialize candidate outcomes only for development.
SEEDS=(4101,4102,4103)
OPTIONS=("passive","spread","pulse","smooth","soft","hint")
N=len(OPTIONS)
MECH=(0,1,2,3,4,5,11,13)
def sig():return b.signature()+[sha(Path(__file__))]
def context(raw,fam,act):
    # Estimator knows if the control system was latched or running, not the hidden reset residual.
    act=np.broadcast_to(act,(len(raw["d"]),))
    d,z,c=b.apply_case(raw,fam,np.where(act<4,act,2))
    c[act==4,12:24]*=.38
    c[act==5,12:24]*=.15
    return d,z,c
def noise(seed,i):
    r=np.random.default_rng([seed,i,741])
    high=(r.random(32)<.4)
    std=np.where(high[:,None],np.array([.002,.075]),b.SIGMA)
    return std,r.normal(size=(32,60,2))
def obs(h,sd,eps):
    # Source at the end of each 10 ms bin, available at the next decision boundary.
    return b.quant(h,eps[:,:h.shape[1]],sd[:,None,:])
def data_path(tag,i):
    return b.HOME/"axes"/tag/f"{i:05d}.npz"
def readpath(f):
    with np.load(f) as src:
        np.testing.assert_array_equal(src["sig"],sig())
        return {k:src[k] for k in src if k!="sig"}
def block(job):
    tag,i=job;root,n=b.SPLITS[tag]
    dest=data_path(tag,i)
    if dest.exists():
        check(int(readpath(dest)["root"])==root,"root")
        return
    raw=b.draws(root,i,32)
    rng=np.random.default_rng([root,i,622])
    std,eps=noise(root,i)
    train=tag=='fit'
    if train:
        fam=rng.integers(0,6,size=32)
        # Each row gets one reference and one random other probe. Balance pressure by randomization.
        act=np.stack([np.zeros(32,int),rng.integers(1,N,32)],1)
        bit=rng.choice(MECH,32)
        # When an inactive coordinate is chosen, switch an always-active coordinate instead.
        bit=np.where((bit==11)&~np.isin(fam,[2,4,5]),0,bit)
        bit=np.where((bit==13)&~np.isin(fam,[3,4,5]),2,bit)
        variants=[(fam,act[:,k],rival) for k in range(2) for rival in (False,True)]
    else:
        bit=np.zeros(32,int)
        variants=[(np.full(32,j),np.full(32,k),False) for j in range(6) for k in range(N)]
    rows=[]
    for family,probe,flip in variants:
        d,u,c=context(raw,family,probe)
        if flip:u[np.arange(32),bit]*=-1
        sim=b.outputs(d,u,c,raw["step"])
        sensor=obs(sim["h"],std,eps)
        rows.append(dict(d=d,c=c,z=u,h=sensor,x=sim["state"],y=sim["metrics"],probe=probe,case=family))
    pack={k:np.stack([row[k] for row in rows],axis=1)for k in rows[0]}
    check((pack['h'][:,0,:12]==pack['h'][:,2 if train else 1,:12]).all(),"causal A")
    if train:
        for k in (0,2):
            check(((pack['z'][:,k]!=pack['z'][:,k+1]).sum(1)==1).all(),"paired")
            np.testing.assert_array_equal(pack['c'][:,k],pack['c'][:,k+1])
    else:
        h=pack['h'].reshape(32,6,N,36,2)
        check((h[:,:5,:,24:]==h[:,:5,:1,24:]).all(),"probe leakage")
    save(dest,sig=np.array(sig()),root=root,eps=eps,sd=std,step=raw["step"],bit=bit,**pack)

def keys(tag):
    return [data_path(tag,i) for i in range(0,b.SPLITS[tag][1],32)]
def main(tags):
    verify();b.function()
    check(all(t in ('fit','dev','cal','pilot') for t in tags),"development only")
    jobs=[]
    for tag in tags:
        data_path(tag,0).parent.mkdir(parents=True,exist_ok=True)
        jobs.extend((tag,i) for i in range(0,b.SPLITS[tag][1],32))
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
        for i,_ in enumerate(pool.map(block,jobs)):
            if i%16==0:print("materialized",i+1,len(jobs),flush=True)
    print("complete",tags)
if __name__=="__main__":main(sys.argv[1:])
