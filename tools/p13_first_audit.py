"""Check GPU/CPU plan changes against the very same visible input, after rolling."""
from contextlib import nullcontext
import csv
import numpy as np
import torch
from p13_infer import read,read_fresh,OUT
from p13_net_io import restore
from p13_mismatch import readers
from p13_menu_views import read_menu
from fork.p13_model import encode_inputs,costs


@torch.inference_mode()
def audit(panel):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    source="mismatch" if panel=="HM" else "net"
    with np.load(OUT/"p13_roll_stats.npz") as z:
        methods=z[panel+"_names"].tolist()
        live=z[panel+"_actions"][:,:,0]
    with np.load(OUT/f"p13_{source}_stats.npz") as z:
        labels=z["labels"].tolist()
        batch=z[panel[0]+"_pick"][:1024]
        true=z[panel[0]+"_actual"][:1024]
    with readers() if panel=="HM" else nullcontext():
        nets={k:(restore(k,5101)[0],restore(k,5101,"cuda")[0]) for k in methods[3:]}
    blocks=read_menu("repeat") if panel=="HM" else read_fresh() if panel=="H" else read("validation")
    evidence={k:[] for k in nets}
    for block,f in enumerate(blocks):
        if block>=16:
            break
        inp={k:torch.from_numpy(v) for k,v in f.items() if k not in ("truth","signed","score")}
        x=encode_inputs({k:v.cuda() for k,v in inp.items()})
        for name,(cpu,gpu) in nets.items():
            d,w=gpu(*x)
            j=costs(x[2],d,w,inp["ref"].cuda()).cpu().numpy()
            idx=labels.index(name+"_5101")
            i=methods.index(name)
            np.testing.assert_array_equal(j.argmin(1),batch[64*block:64*block+64,idx])
            for r in np.flatnonzero(j.argmin(1)!=live[64*block:64*block+64,i]):
                pos=64*block+r
                q=encode_inputs({k:v[r:r+1] for k,v in inp.items()})
                u,v=cpu(*q)
                score=costs(q[2],u,v,inp["ref"][r:r+1])[0].numpy()
                a,b=int(j[r].argmin()),int(live[pos,i])
                evidence[name].append([pos,a,b,float(j[r,b]-j[r,a]),float(score[a]-score[b]),
                                     abs(true[pos,a]-true[pos,b]),int(score.argmin())==b,
                                     float(np.abs(j[r]-score).max())])
    for name,items in evidence.items():
        z=np.asarray(items).reshape(-1,8)
        worst=z[z[:,5].argmax()] if len(z) else [-1]*8
        yield dict(panel=panel,model=name,segments=1024,id_changes=len(z),replay_same_cpu=int(z[:,6].sum()),
                   above_1e_3_mrad=int((z[:,5]>.001).sum()),actual_max=z[:,5].max(initial=0.),
                   gpu_margin_max=z[:,3].max(initial=0.),cpu_margin_max=z[:,4].max(initial=0.),
                   score_delta_max=z[:,7].max(initial=0.),worst_row=int(worst[0]),
                   gpu_plan=int(worst[1]),cpu_plan=int(worst[2]))


if __name__=="__main__":
    results=[row for panel in ("V","H","HM") for row in audit(panel)]
    with (OUT/"p13_roll_precision.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("CPU rereads",sum(row["replay_same_cpu"] for row in results),
          "of",sum(row["id_changes"] for row in results))
