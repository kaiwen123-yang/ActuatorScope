"""Post-hoc control attribution: separately use the world and future-force marginal."""
from common import *
import abc_loop as l, abc_score as sc, subprocess,ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def replace(src,old,new):
    check(src.count(old)==1,old);return src.replace(old,new)
# Preserve the same truth, measurement stream and state update; only replace the
# distribution used to price the next decision. Compare lock, sign, device, full.
SRC=replace(l.SRC,"m=0;m<9","m=0;m<4")
SRC=replace(SRC,"m!=0 && m!=5","m<4")
SRC=replace(SRC,"}else if(m==3){","}else if(m==8){")
SRC=replace(SRC,"}else if(m!=0){","}else{")
SRC=replace(SRC,"int pick=m==0?1:int","int pick=int")
SRC=replace(SRC,"if(m==0||m==1||k==9)","if(m==1||k==9)")
SRC=replace(SRC,"double cost[3]={};",r"""
   if(m==0){
     double s[2]={},z[32],sum=0;
     for(int j=0;j<64;j++) s[j%2]+=w[j];
     double mx=*max_element(start,start+32);
     for(int i=0;i<32;i++){z[i]=exp(start[i]-mx);sum+=z[i];}
     for(int j=0;j<64;j++) w[j]=z[j/2]/sum*s[j%2];
   }
   if(m==3){
     for(int j=0;j<64;j+=2)w[j]=w[j+1]=.5*(w[j]+w[j+1]);
   }
   double cost[3]={};
""")
DIR=l.ROOT/'marginal'
DIR.mkdir(exist_ok=True)
LIB=DIR/("diagnose_"+hashlib.sha256(SRC.encode()).hexdigest()[:12]+".so")
def run(i):
    path=DIR/f"{TAG}_{i}.npz"
    origin=l.ROOT/f"{TAG}_{i:04d}.npz"
    sig=np.append(STAMP,[sha(origin),sha(Path(__file__))])
    if path.exists():
        with np.load(path) as a:check(np.array_equal(a["sig"],sig),"shard")
        return
    fn=ct.CDLL(str(LIB)).trial
    fn.argtypes=[ct.c_void_p]*7;fn.restype=None
    result=np.zeros((8,2,4,2,28))
    for j in range(8):
        for v,ch in enumerate(("clean","coarse")):
            b=i+j
            args=[BANK["par"][b],BANK["cmd"][b],BANK["actual"][b],BANK["weights"][b,v],
                  np.array(l.inf.CHANNELS[ch]),BANK["noise"][b],result[j,v]]
            fn(*[x.ctypes.data for x in args])
    with np.load(origin) as h:
        check(np.array_equal(h["sig"],STAMP),"original")
        np.testing.assert_array_equal(h["rows"][:,:,1:3],result[:,:,1:3])
    np.testing.assert_array_equal(result[:,:,0,:,18:22],result[:,:,1,:,18:22])
    np.testing.assert_array_equal(result[:,:,3,:,18:22],result[:,:,2,:,18:22])
    save(path,rows=result,sig=sig)
def measure(tag):
    global BANK,STAMP,TAG
    TAG=tag;path=l.ROOT/(tag+"_history.npz")
    with np.load(path) as a:
        check(np.array_equal(a["sig"],l.signature()),"signed")
        BANK={k:a[k] for k in a if k!="sig"}
    STAMP=np.append(l.signature(),sha(path))
    n=l.TAGS[tag][1];jobs=range(0,n,8)
    with ProcessPoolExecutor(int(os.getenv('AS_WORKERS',17))) as pool:list(pool.map(run,jobs))
    x=np.concatenate([np.load(DIR/f"{tag}_{i}.npz")["rows"] for i in jobs])
    draws=sc.draws(n)
    summary={}
    for name,q in (("balanced",x),("clean",x[:,:1]),("coarse",x[:,1:])):
        rows=q.mean((1,3))
        diffs={}
        for label,d in (("force",rows[:,1]-rows[:,0]),("device",rows[:,1]-rows[:,3]),
                        ("combined",rows[:,1]-rows[:,2]),("add_device",rows[:,0]-rows[:,2]),
                        ("add_force",rows[:,3]-rows[:,2]),("interaction",rows[:,0]+rows[:,3]-rows[:,1]-rows[:,2])):
            v=d[:,0];diffs[label]=dict(mean=d[:,:5].mean(0).tolist(),ci=np.quantile(draws@v,[.025,.975]).tolist(),
                      better=int((v>1e-7).sum()),worse=int((v< -1e-7).sum()),worst=float(v.min()))
        summary[name]=dict(cost=rows[:,:,0].mean(0).tolist(),gain=diffs)
    report("abc_feedback_"+tag,parents=n,order=["force","lock","full","device"],groups=summary,source=sha(Path(__file__)))
if __name__=="__main__":
    verify()
    if not LIB.exists():
        tmp=LIB.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["g++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC","-x","c++","-","-o",str(tmp)],
                       input=SRC,text=True,check=True)
        tmp.replace(LIB)
    for tag in ("match","offset"):measure(tag)
