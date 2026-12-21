"""AS-R36E2. CPU development teacher. Independent SciPy exponential, known nominal plant, hidden perturbations."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import expm
import synthetic
import sys

PATH=RUN/"er/plant"
PATH.mkdir(exist_ok=True,parents=True)
SPLITS={"fit":(366101,12288),"nominal":(366102,2048),"load":(366103,2048),"stress":(366104,2048)}
H=24
STEP=.0025
SAMPLES=4
FUTURE=20
BLOCK=128

def inputs(tag,block,n=BLOCK):
    rng=np.random.default_rng([SPLITS[tag][0],block])
    u=lambda lo,hi:rng.uniform(lo,hi,n)
    hard=tag in ("load","stress")
    p=np.stack([u(.00085,.0017),u(.003,.009)*(1.65 if hard else 1.),
             u(85,165)*(1.28 if hard else 1.),u(.18,.39),u(.012,.045),u(.01,.06),
             u(.42,.86),u(12,29),u(.16,.35),u(760,1680),u(20,100)],1)
    dr=np.stack([u(-.32,.32),u(-.6,.6)],1)
    if hard:dr*=1.15
    time=np.arange(1,H+FUTURE+1)[None,:]*.01
    w=u(7,33)[:,None]
    goal=u(.015,.094)[:,None]*np.sin(w*time)+u(.004,.027)[:,None]*np.sin(2.4*w*time)
    goal+=u(-.045,.045)[:,None]*(np.arange(H+FUTURE)[None,:]>=rng.integers(2,20,(n,1)))
    # smooth common reference with a second step after the cut
    goal+=u(-.03,.03)[:,None]*(np.arange(H+FUTURE)[None,:]>=rng.integers(25,39,(n,1)))
    actual=goal[:,H:]
    candidates=np.repeat(actual[:,None],3,axis=1)
    candidates[:,:,:2]+=np.array([0.,-.02,.02])[None,:,None]
    ext=np.zeros((n,FUTURE))
    drive=goal[:,:H].copy()
    if tag=="stress":
        # Unobserved load pulse and reference mismatch. No access to future pulses at prediction.
        ext[:,3:11]=rng.choice([-.19,.19],n)[:,None]
    return p,dr,drive,candidates,ext

def reference(p,dr,hist,plan,ext,stress=False,refine=1):
    n=len(p)
    actual=p.copy()
    actual[:,7]*=1.+dr[:,0]
    actual[:,3]*=1.+dr[:,1]
    # State [a,v,q,w,i] and affine inputs [reference,external torque].
    def tick(row):
        a=np.zeros((7,7))
        a[:6,:6]=synthetic.matrix(*row)
        a[3,6]=1/row[1]
        return expm(a*(STEP/refine))[:5]
    P=np.stack(list(map(tick,actual)))
    state=np.zeros((n,1,5))
    memory=[]
    old=np.zeros((n,1))
    def advance(z,ref,ext):
        forcing=P[:,None,:,5]*ref[...,None]+P[:,None,:,6]*ext[:,None,None]
        for _ in range(refine):
            z=np.einsum("nij,nkj->nki",P[:,:,:5],z)+forcing
        return z
    for h in hist.T:
        for k in range(SAMPLES):
            goal=old if stress and k==0 else h[:,None]
            state=advance(state,goal,np.zeros(n))
        old=h[:,None]
        memory.append(state[:,0,[0,4]])
    measured=np.stack(memory,1)
    cut=state[:,0].copy()
    z=state.repeat(3,1)
    path=[]
    for j in range(FUTURE):
        for k in range(SAMPLES):
            goal=old if stress and k==0 else plan[:,:,j]
            z=advance(z,goal,ext[:,j])
            tau=actual[:,None,2]*(z[:,:,0]-z[:,:,2])+actual[:,None,3]*(z[:,:,1]-z[:,:,3])
            path.append(np.stack([z[:,:,2],z[:,:,4],tau],-1))
        old=plan[:,:,j]
    return measured,np.stack(path,2),cut

def generate(job):
    tag,j=job
    f=PATH/f"{tag}_{j:03d}.npz"
    sig=np.array([sha(Path(__file__)),sha(Path(synthetic.__file__))])
    if f.exists():
        check(np.array_equal(np.load(f)["sig"],sig),"stale parent block")
        return
    args=inputs(tag,j)
    p,latent,hist,plans,ext=args
    measured,traces,_=reference(*args,stress=tag=="stress")
    obs=np.rint(measured/[.0005,.01])*[.0005,.01]
    if j==0:
        m,z,c=reference(*(a[:8] for a in args),stress=tag=="stress",refine=4)
        np.testing.assert_allclose(traces[:8],z,rtol=1.e-8,atol=1.e-9)
        np.testing.assert_allclose(measured[:8],m,rtol=1.e-8,atol=1.e-9)
    check(np.isfinite(traces).all(),"teacher")
    save(f,sig=sig,p=p,latent=latent,hist=hist,plan=plans,obs=obs,y=traces)

def assemble(tag):
    _,n=SPLITS[tag]
    files=[PATH/f"{tag}_{j:03d}.npz" for j in range(n//BLOCK)]
    arrays={}
    for path in files:
        with np.load(path) as a:
            check(a["sig"][0]==sha(Path(__file__)),"version")
            for k in ("p","latent","hist","plan","obs","y"):
                arrays.setdefault(k,[]).append(a[k])
    A={k:np.concatenate(z) for k,z in arrays.items()}
    sig=[sha(Path(__file__)),sha(Path(synthetic.__file__))]
    save(PATH/f"{tag}.npz",sig=np.array(sig),**A)
    y=A["y"];r=A["plan"][:,0].repeat(4,1)
    rms=1000*np.square(y[...,0]-r[:,None]).mean(-1)**.5
    score=rms+2*np.abs(y[...,1]).max(-1)+2*np.abs(y[...,2]).max(-1)
    check(y.shape==(n,3,80,3) and np.isfinite(score).all(),"targets")
    return dict(n=n,seed=SPLITS[tag][0],sha=sha(PATH/f"{tag}.npz"),best_action=np.bincount(score.argmin(1),minlength=3).tolist(),
                no_change_regret=float((score[:,0]-score.min(1)).mean()),max_abs=np.abs(y).max((0,1,2)).tolist())

def main():
    verify()
    smoke="smoke" in sys.argv
    jobs=[(k,j) for k,(_,n) in SPLITS.items() for j in range(1 if smoke else n//BLOCK)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
        for i,_ in enumerate(pool.map(generate,jobs)):
            if (i+1)%16==0:print("progress",i+1,len(jobs),flush=True)
    if not smoke:
        info={tag:assemble(tag) for tag in SPLITS}
        report("e2",splits=info,block=BLOCK,dt=STEP,history=H,refine_verified_per_split=8)
    print("validated",len(jobs),flush=True)
if __name__=="__main__":main()
