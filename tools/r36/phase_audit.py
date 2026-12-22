"""Post-hoc E20E witness replay, including the interior of the parameter rectangle. Not used for control."""
from common import *
import phase_check as pc, onset as o, uncertain_fit as uf, coupled as c, reliability as g, fresh
import latemove as fb, torch as t

@t.inference_mode()
def audit(ids,s):
    c.setup(s);nets={k:fresh.load_net(k,s,g.signature()) for k in ("ordinary","weighted","weighted_random")}
    pieces={};choices=[];teachers=[]
    for idx in ids:
        j,i=divmod(idx,128)
        with np.load(pc.ROOT/f"timing_{j:03d}.npz") as a:
            for k in (*uf.KEYS,"force","onset","latent"):pieces.setdefault(k,[]).append(a[k][i])
        with np.load(pc.ROOT/f"picks_{s}_{j}.npz") as a:
            check(np.array_equal(a["sig"],pc.sig()),"decision signature")
            choices.append(a["wide"][i])
        with np.load(pc.ROOT/f"teacher_{j:03d}.npz") as a:teachers.append(a["truth"][i])
    m={k:t.as_tensor(np.stack(v),device="cuda") for k,v in pieces.items()}
    q={k:m[k] for k in uf.KEYS}
    est=uf.estimate(q,nets)
    coef=t.tensor(np.load(uf.ROOT/f"error_{s}.npz")["calibration"],device="cuda")
    res=o.decide(q["p"],q["hist"],q["plan"],q["feed"],est,coef,True)
    output=[]
    for ii,idx in enumerate(ids):
        pre,pick,keep,_,_,new=choices[ii]
        if keep==pre:continue
        tr=teachers[ii]
        inc=tr[:,keep]-tr[:,pre]
        tick=int(inc[:,1:].max(1).argmax())
        col=int(inc[tick,1:].argmax()+1)
        if inc[tick,col]<=1.e-8:continue
        onset=int(m["onset"][ii].item())
        force=float(m["force"][ii].item())
        lo=float(res["low"][ii,onset]);hi=float(res["high"][ii,onset])
        d0=res["center"][ii,1:];radius=res["radius"][ii,1:]
        dt=m["latent"][ii]
        bound=d0.new_tensor([.45,.8])
        pts=(d0+d0.new_tensor([[0.,0.],[-1,-1],[-1,1],[1,-1],[1,1]])*radius).clamp(-bound,bound)
        points=t.cat([dt[None],pts],0)
        z,_,step=fb.paths(*[q["p"][ii:ii+1].expand(6,-1),points,q["hist"][ii:ii+1].expand(6,-1),q["plan"][ii:ii+1].expand(6,-1,-1)])
        ts=t.arange(1,81,device=dt.device)
        line=(step[:,(ts-4*onset).clamp_min(0)]-step[:,(ts-16-tick).clamp_min(0)])[:,:,[2,1,3]]
        def difference(amp):
            peak=(z+line[:,None]*amp).abs().amax(2)
            return (peak[:,keep,col]-peak[:,pre,col]).cpu().numpy()
        gap=difference(force)
        check(abs(gap[0]-inc[tick,col])<1e-8,"true reconstruction")
        output.append(dict(parent=int(idx),seed=s,old=int(pre),picked=int(keep),after_veto=int(new),release_ms=40+2.5*tick,
            port="current" if col==1 else "shaft",onset_ms=onset*10,true_force=force,amp_interval=[lo,hi],
            onset_and_amp=bool(res["valid"][ii,onset]) and lo<=force<=hi,
            true_params=dt.tolist(),estimate=d0.tolist(),normalized_error=((dt-d0).abs()/radius).tolist(),
            in_box=bool(((dt-d0).abs()<=radius).all()),true_gain_in_peak=float(gap[0]),
            center_and_corners_at_true_amp=gap[1:].tolist()))
    return output

if __name__=="__main__":
    verify()
    tab=json.loads((OUT/"e20e.json").read_text())["results"]["wide"]["fine_truth"]
    ids=tab["continuous"]["peak_ids"]
    check(len(ids)==tab["continuous"]["union"],"all witnesses")
    rows=sum([audit(ids,s) for s in SEEDS],[])
    check(sorted(set(x["parent"] for x in rows))==ids,"all found")
    report("e20audit",rows=rows,seed=pc.SEED)
