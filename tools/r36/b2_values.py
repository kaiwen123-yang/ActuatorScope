"""Read the learned, full-continuation response distribution without using future labels."""
from common import *
import b2_belief as m,b2_plant as b,b2_data as d
import torch as t
import torch.nn.functional as F
import sys
DIR=b.HOME/"costs"
DIR.mkdir(exist_ok=True)
def path(tag,name,s):return DIR/f"{tag}_{name}_{s}.npz"
def src():return [*m.source(),sha(Path(__file__))]
def stamp(tag,name,s):return np.array([*src(),tag,name,str(s),sha(m.path(name,s))])
@t.inference_mode()
def evaluate(tag,storage,name,s):
    f=path(tag,name,s);ids=stamp(tag,name,s)
    if f.exists():
        with np.load(f) as z:np.testing.assert_array_equal(z["sig"],ids)
        return
    model=m.frozen(name,s)
    m.causal(model,m.take(storage,slice(0,32)))
    out=[]
    for j in range(0,len(storage[0]),128):
        x=m.take(storage[:-1],slice(j,j+128))
        pred,utility,risk=model(*x)
        out.append(t.cat([pred,utility.softmax(-1),.025+F.softplus(risk)],-1).cpu().numpy())
    values=np.concatenate(out)
    check(values.shape==(len(storage[0]),12,5,22) and np.isfinite(values).all(),"response")
    np.testing.assert_allclose(values[...,9:13].sum(-1),1,atol=1.e-6)
    save(f,values=values,sig=ids)
    print("pred",tag,name,s,flush=True)
if __name__=="__main__":
    verify();m.old.setup(4101,.15)
    tag=sys.argv[1]
    arr=m.dataset(tag)
    # Explicit information boundary. Traces were generated offline and teacher labels are erased here.
    arr[-1].fill_(float("nan"))
    for name in sys.argv[2:] or m.MODES:
        for s in d.SEEDS:evaluate(tag,arr,name,s)
