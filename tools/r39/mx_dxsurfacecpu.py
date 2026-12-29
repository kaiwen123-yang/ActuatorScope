"""Freeze the first surface seed. Check every 700 and 950 ms endpoint against the sequence model."""
from dx_invert import *
from mx_dxinvert import key_shape
from dx_surfacepath import *
SP_FILES=S_FILES+HN_FILES+("mx_dxinvert.py","dx_surfacepath.py","dx_phase.py",
        DIR/"dxinvert/summary/done.json",DIR/"dxhnoise/summary/done.json")
def plan():
    for n in ("dxinvert","dxhnoise"):verify_graph(n,True)
    return {"weights":Task("mx_dxsurfacecpu.py",files=SP_FILES)}
@torch.no_grad()
def export_weight(out):
    setup(S_SEED[0])
    d=load_table("test",False,verify(DIR/"dxinvert/test"))
    x=d["data"];summary=d["summary"]
    report=[]
    for k in TP_SENSORS:
        p=verify(DIR/"dxinvert"/key_shape(k,S_SEED[0]))
        model=open_shape(k,p)
        w={key:v.numpy().copy()for key,v in model.state_dict().items()}
        save(out/(k+".npz"),**w)
        reference=model(torch.from_numpy(x),torch.from_numpy(summary)).numpy()
        gaps=[]
        for i in range(len(x)):
            h=SurfaceFilter(k,w)
            for j in range(20):
                h.add(x[i,j])
                if j in S_CUTS:
                    where=S_CUTS.index(j);v=h.surface(summary[i,where])
                    gaps.append(abs(v-reference[i,where])/AMPLITUDE)
        assert np.max(gaps)<1.e-4
        report.append(dict(method=k,estimates=len(gaps),relative=float(np.max(gaps))))
    result(dict(seed=S_SEED[0],methods=report))
if __name__=="__main__":export_weight(Path(os.environ["MX_OUT"]))
