"""Remove direct task prompts and test the algebraic virtual-work constraint."""
from dx_balance import *

def selftest():
    audit=projection_audit()
    setup(41100)
    path=verify(DIR/"dxtouch/train0")
    with np.load(path/"legal.npz")as f:d={k:torch.from_numpy(v[:6]).flatten(0,1)for k,v in f.items()}
    e=[];w=[]
    for name in BAL_MODELS:
        m=Balance(name).eval()
        with torch.no_grad():
            y,*_=m(**d)
            if name.endswith("_blind"):
                x=d["x"].clone()
                x[:,:,list(REMOVE)]=torch.randn_like(x[:,:,list(REMOVE)])*4.
                z,*_=m(x,d["prior"],d["baseline"])
                torch.testing.assert_close(z,y,rtol=0.,atol=0.)
            h=tare=None
            for t in range(LC):
                z,_,_,h,tare=m(**{k:v[:,t:t+1]for k,v in d.items()},h=h,tare=tare)
                e.append(float(abs(z[:,0]-y[:,t]).max()))
            if m.plain or m.gravity:
                # Audit the one legal tare reconstructed from the original two centered columns.
                # Perturb all other observer channels. Preserve just the static projection if needed.
                x=d["x"].clone();x[:,:,NREAD:]=torch.randn_like(x[:,:,NREAD:])
                if m.gravity:x[:,:,NREAD+3]=d["x"][:,:,NREAD+3]
                z,*_=m(x,torch.randn_like(d["prior"]),d["baseline"],tare=tare)
                w.append(float(abs(z-y).max()))
    assert max(w)==0. and max(e)<1.e-5
    result(dict(**audit,stream=max(e),masked=max(w),removed=REMOVE,methods=BAL_MODELS,n=len(y)))

def plan():
    verify_graph("dxtouch",True)
    jobs={"audit":Task("mx_dxbalance.py",("audit",),files=BAL_FILES)}
    for s in BAL_SEED:
        for name in BAL_MODELS:
            jobs[f"{name}_{s}"]=Task("mx_dxbalance.py",(name,s),("audit",),gpu=4300)
    jobs["summary"]=Task("mx_dxbalance.py",("summary",),tuple(jobs))
    return jobs

def final():
    fits=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])if k!="audit"]
    assert len(fits)==len(BAL_SEED)*len(BAL_MODELS)
    assert all(q["examples"]==8192 and q["steps"]==STEPS_Q for q in fits)
    assert len(set(q["params"]for q in fits))==1
    result(dict(audit=json.loads((dep("audit")/"result.json").read_text()),fits=fits,seeds=BAL_SEED))

if __name__=="__main__":
    k=sys.argv[1]
    if k=="audit":selftest()
    elif k=="summary":final()
    else:fit_state(k,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
