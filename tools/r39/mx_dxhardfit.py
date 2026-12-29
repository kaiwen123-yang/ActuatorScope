"""Transfer the same correction network, measurements, losses and sample draws to the hard library."""
import json
import dx_learnrate as trainlib
from mx_dxhardtape import *

HF=trainlib.LEARN_FILES+HSTORE+("mx_dxhardtape.py",DIR/"dxhardtape/summary/done.json")
def load_hard(split,partial=False,device="cuda",train=True):
    assert train and split in ("train","tune")
    data=[]
    for name in (keys_shape(split)[:2]if partial else keys_shape(split)):
        src=verify(DIR/"dxhardtape"/name,False)
        with np.load(src/"input.npz")as f:
            x={k:f[k]for k in ("feat","mask","z","root","objective")}
        with np.load(verify(DIR/"dxshape"/name,False)/"labels.npz")as lab:
            y=lab["Y"][:,POSITIONS,1:5][:,:,:,SEL_Y]
            if split=="train":
                ids=lab["meta"]
                assert np.array_equal(ids[::2,:3],ids[1::2,:3])
        with np.load(src/"tangent.npz")as f:
            x["err"]=f["base"]-y[:,None]
            x["jac"]=f["jac"]
        data.append(trainlib.tens(x,device))
    return {k:trainlib.torch.cat([v[k]for v in data])for k in data[0]}

def net_weights(k,s=40401):
    trainlib.setup(0)
    path=verify(DIR/"dxhardfit"/f"{k}_{s}")/"model.pt"
    m=trainlib.Corrector(k)
    m.load_state_dict(trainlib.torch.load(path,weights_only=True,map_location="cpu"))
    m.eval()
    w={t:v.detach().numpy().copy()for t,v in m.state_dict().items()if t not in ("s","a")}
    if k=="route":
        for name,value in w.items():
            if name.startswith(("slow.","corr.")):value.fill(0.)
    return m,w

def plan():
    verify_graph("dxhardtape",True)
    jobs={f"{k}_{s}":Task("mx_dxhardfit.py",(k,s),files=HF,gpu=10300)for s in trainlib.RSEEDS for k in trainlib.KIN}
    jobs["summary"]=Task("mx_dxhardfit.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1]
    if k=="summary":
        rows=[json.loads((dep(g)/"result.json").read_text())for g in json.loads(os.environ["MX_DEPS"])]
        assert len(rows)==12 and all(r["updates"]==trainlib.STEPS_R for r in rows)
        result(dict(steps=trainlib.STEPS_R,kind="hard",runs=rows))
    else:
        trainlib.from_rows=load_hard
        trainlib.train(k,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
