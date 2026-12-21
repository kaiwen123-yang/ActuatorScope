"""Reconstruct D19 at 96 H files on CUDA and refit the reusable head on separate arrays."""
from common import *
import torch as t
import pilot, roll, longrun as lr, probe, simple, tworeads as d
from localpeak import LocalPeak
from itertools import product
from evidence import CI

@t.inference_mode()
def main():
    verify()
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.2)
    train=pilot.sample("H_train")
    val=pilot.sample("H_validation")
    tr=d.stream(train,probe.segments(train))
    va=d.stream(val,t.tensor(roll.select(),device="cuda"))
    sx,su,sy=pilot.scales(train)
    def obs(data):
        x,u,plan,_,_=data
        return x.cpu().numpy(),u[...,1].cpu().numpy(),plan.cpu().numpy()
    def encoding(net,data):
        x,u=data[:2]
        return t.cat([net((a/sx[:,None]).clamp(-12,12),(b/su).clamp(-12,12),pilot.odds(a)[0])
                   for a,b in zip(x.split(512),u.split(512))]).cpu().numpy()
    def assess(key,p):
        arr=[]
        for i in range(12):
            mask=va[-1].cpu().numpy()==i
            arr.append(simple.metrics(p[mask],va[3].cpu().numpy().astype(float)[mask])[:4])
        rows.setdefault(key,[]).append(np.array(arr))
    x,u,plan=obs(tr);a,b,future=obs(va)
    check(len(x)==2807 and len(a)==367,"full split")
    rows={};worst=0.
    for s in SEEDS:
        for m,arm in product(("signed","plain"),d.increment.ARMS):
            net=probe.frozen(m,s,arm)
            h=encoding(net,tr)
            z=encoding(net,va)
            key=m+"_"+arm
            if arm=="T6":
                path=lr.name(m,s,arm,8)
                check(sha(path)==json.loads((lr.DEST/"manifest_8.json").read_text())[path.stem],"M receipt")
                ck=t.load(path,map_location="cpu",weights_only=True)
                head=pilot.Head(6).cuda()
                head.load_state_dict(ck["head"])
                pred=lr.unroll(net,head.eval(),va[0],va[2],(sx,su,sy))
                trajectory=pred[...,1].cpu().numpy().copy()
                assess(key+"_state",np.abs(trajectory).max(1))
                err=np.abs(rows[key+"_state"][-1][:,1]-np.array(ck["values"])[3,:,2]*1000)
                worst=max(worst,float(np.max(err)))
            for name,P,F in (("cut",None,None),("plan",plan,future)):
                estimator=LocalPeak.fit(x,u,tr[3].cpu().numpy(),h,P)
                plain=estimator.predict(a,b,z,F)
                assess(key+"_"+name,plain)
                if arm=="T6" and F is not None:
                    elevated=estimator.predict(a,b,z,F,trajectory)
                    np.testing.assert_array_equal(trajectory,pred[...,1].cpu().numpy())
                    check((elevated>=np.abs(trajectory).max(1)).all() and (elevated>=plain).all(),"floor")
                    assess(key+"_max",elevated)
        print("matched",s,worst,flush=True)
    data={k:np.stack(v) for k,v in rows.items()}
    check(worst<.001 and len(data)==20 and all(x.shape==(3,12,4) for x in data.values()),"M reproduction")
    cpu=json.loads((OUT/"d19.json").read_text())["groups"]["96"]["means"]
    gap={k:float(abs(a.mean((0,1))-np.array(cpu[k])).max()) for k,a in data.items()}
    pairs={k:CI(v-data["signed_T6_plan"]) for k,v in data.items() if k in
           ("signed_T6_state","signed_rotate_plan","signed_T5_plan","signed_random_plan","plain_T6_plan")}
    report("d19gpu",budget=96,means={k:v.mean((0,1)).tolist() for k,v in data.items()},max_old_diff_mA=worst,
           max_column_gap_to_cpu_mA=gap,against_signed_T6_plan=pairs,
           columns=["per_axis_mA","all_mA","noJ3_mA","under_mA"])
if __name__=="__main__":main()
