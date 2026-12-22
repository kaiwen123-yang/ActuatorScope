"""ABC1O: pair the same history with three amplitude scales in an orthogonal 128-world family."""
from common import *
import abc_plant as p, abc_info as inf, abc_score as sc
import sys,math
from concurrent.futures import ProcessPoolExecutor
DIR=p.BASE/"orthogonal"
DIR.mkdir(exist_ok=True)
ROOTS=(370141,370142)
LABELS=["load_multiplier","delay_and_filter","friction_and_load","stiffness_and_preload","drive_gain","current_limit","damping"]
RATIOS=(.5,1.,1.5)
BS=16
def signature():return [sha(Path(__file__)),p.identity(),sha(Path(inf.__file__))]
def dest(seed,i):return DIR/f"{seed}_{i:04}.npz"
def generate(job):
    root,i=job;f=dest(root,i)
    if f.exists():
        with np.load(f) as x:np.testing.assert_array_equal(signature(),x["sig"])
        return
    par,c,_=p.design(root,i,BS)
    bank=np.tile(par,(1,4,1))
    ids=np.arange(128)
    bank[:,:,9]=par[:,(ids>>5)&1,9]
    bank[:,:,3]=par[:,((ids>>6)&1)*16,3]
    # All original worlds are included, plus previously confounded combinations.
    old=np.arange(32);back=old+32*(old&1)+64*(old>>4)
    np.testing.assert_array_equal(bank[:,back],par)
    plans=[];sats=[]
    for k,r in enumerate(RATIOS):
        cmd=c.repeat(4,0);cmd[:,44]*=r
        h,x,post,y=p.simulate(bank.reshape(-1,32,16),cmd,4)
        if k==0:hist=h.reshape(BS,128,24,2)
        else:np.testing.assert_array_equal(hist,h.reshape(hist.shape))
        plans.append(inf.price(y).mean(-1).reshape(BS,128,9))
        sats.append(y[...,3].reshape(BS,128,9,2).mean((1,2,3)))
    rng=np.random.default_rng([root,i,419])
    truth=rng.integers(128,size=BS);eps=rng.normal(size=(BS,24,2))
    mass=[]
    for ch in ('clean','coarse'):
        s=np.array(inf.CHANNELS[ch])
        obs=hist[np.arange(BS),truth]+eps*s
        y=np.rint(obs/inf.QUANT)*inf.QUANT
        mass.append(inf.softmax(inf.loglike(hist,y,s).sum((-1,-2)),1))
    save(f,sig=np.array(signature()),cost=np.stack(plans,1),w=np.stack(mass,1),sat=np.stack(sats,1))

def decompose(y):
    import torch as t
    # y: joint probability times action cost, grouped for each revealed subset.
    values=[]
    order=np.arange(128)
    for size in range(8):
        keys=[k for k in range(128) if k.bit_count()==size]
        ix=np.stack([np.argsort(order&k) for k in keys])
        if size==0:perm=[]
        perm.extend(keys)
        ix=t.as_tensor(ix,device=y.device)
        q=y[:,ix,:].reshape(len(y),len(keys),2**size,128//(2**size),9)
        values.append(q.sum(3).amin(3).sum(2))
    v=t.cat(values,1)[:,np.argsort(perm)].cpu().numpy()
    credits=[]
    for i in range(7):
        bit=1<<i
        keys=[k for k in range(128) if not (k&bit)]
        effect=v[:,keys]-v[:,np.array(keys)+bit]
        check(effect.min()>-1e-8,"conditioning")
        coeff=np.array([1/(7*math.comb(6,k.bit_count())) for k in keys])
        credits.append(effect@coeff)
    result=np.stack(credits,1)
    np.testing.assert_allclose(result.sum(1),v[:,0]-v[:,-1],atol=1e-9)
    return np.column_stack((v[:,0]-v[:,-1],result,v[:,0,None]-v[:,1<<np.arange(7)]))

def score(root):
    import torch as t
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.14)
    pieces=[];sat=[]
    for i in range(0,2048,BS):
        with np.load(dest(root,i)) as d:
            np.testing.assert_array_equal(d["sig"],signature())
            w,c=d["w"],d["cost"]
            y=w[:,:,None,:,None]*c[:,None,:,:,:]
            flat=y.reshape(-1,128,9)
            v=decompose(t.as_tensor(flat,device='cuda'))
            if i==0:
                # CPU independent binning for marginal and full information.
                for row,u in zip(flat[:12],v[:12]):
                    base=row.sum(0).min()
                    partial=[]
                    for bit in range(7):
                        mask=(np.arange(128)&(1<<bit))!=0
                        partial.append(base-row[mask].sum(0).min()-row[~mask].sum(0).min())
                    np.testing.assert_allclose(u[8:],partial,atol=1e-9)
                    np.testing.assert_allclose(u[0],base-row.min(1).sum(),atol=1e-9)
            pieces.append(v.reshape(BS,2,3,15));sat.append(d['sat'])
    x=np.concatenate(pieces)
    check(x.shape==(2048,2,3,15),"parents")
    draws=sc.draws(2048)
    table={}
    for j,ch in enumerate(("clean","coarse")):
        table[ch]={}
        for k,ratio in enumerate(RATIOS):
            z=x[:,j,k]
            ci=np.quantile(draws@z,[.025,.975],axis=0)
            table[ch][str(ratio)]=dict(total=float(z[:,0].mean()),means=z.mean(0).tolist(),ci=ci.T.tolist(),
                share=(z[:,1:8].mean(0)/z[:,0].mean()).tolist(),positive=int((z[:,0]>1e-7).sum()),
                family=[z[i::4].mean(0).tolist() for i in range(4)])
        diff=x[:,j,2]-x[:,j,0]
        table[ch]["large_minus_small"]=dict(means=diff.mean(0).tolist(),ci=np.quantile(draws@diff,[.025,.975],axis=0).T.tolist())
    report("abc_ortho_"+str(root),parents=2048,root=root,labels=LABELS,summary=table,source=signature(),
           average_saturation=np.concatenate(sat).mean(0).tolist())
if __name__=="__main__":
    verify();p.build()
    if sys.argv[1]=="data":
        with ProcessPoolExecutor(int(os.getenv('AS_WORKERS',19))) as pool:
            for i,_ in enumerate(pool.map(generate,[(k,i) for k in ROOTS for i in range(0,2048,BS)])):
                if i%16==0:print("blocks",i+1,flush=True)
    else:
        for k in ROOTS:score(k)
