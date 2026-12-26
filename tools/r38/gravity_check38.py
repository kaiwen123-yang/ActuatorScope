"""Numeric input overlap and per-direction gravity calibration checks, no raw files released."""
from collections import defaultdict
import csv
import hashlib
import numpy as np
from core38 import DOC,sha,read,write
from gravity38 import inventory,STORE,PUBLIC,TEMP
from training_report38 import emit


def table(name):
    with (STORE/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def check():
    notes={}
    windows=defaultdict(set)
    streams=defaultdict(lambda:defaultdict(list))
    for key,digest in inventory().items():
        group,task,part=key.split("/")[2:5]
        with (PUBLIC/key).open(encoding="utf-8-sig") as f:
            columns=[s.strip() for s in next(csv.reader(f))]
            x=np.loadtxt(f,delimiter=",")
        current=lambda names:x[:,[columns.index(a+str(j)) for a in names for j in range(1,5)]]
        for name,names in (("angle",("pos",)),("command",("goal_pos",)),("current",("current",)),
                          ("joint",("pos","vel","current","goal_pos"))):
            arr=current(names).astype("<d")
            hid=hashlib.sha256(arr.tobytes()).hexdigest()
            streams[name][hid].append((group,part))
        obs=current(("pos","vel","current")).astype("<d")
        keys=np.lib.stride_tricks.sliding_window_view(obs,6,axis=0)
        # Require equality of all 72 floating-point values in the actually observed history.
        F=x[:,columns.index("force_z")]
        a=group+"/"+part
        for j,w in enumerate(keys):
            bit=hashlib.sha256(np.ascontiguousarray(w).tobytes()).digest()
            if group=="weight":
                if (F[j:j+6]==-999.).any():
                    continue
            windows[a].add(bit)
            if group in ("weight","motor_condition") and (F[j:j+6]!=-999.).all():
                windows[a+"#held"].add(bit)
                windows[a+"#"+task].add(bit)
    for label,values in streams.items():
        overlap=sum(len({p for g,p in pairs})>1 for pairs in values.values())
        assert not overlap and len(values)==306
        notes[label]=dict(unique=len(values),cross_split=overlap)
    rates={}
    for left in ("force_unlabeled/train","weight/train","weight/validation","motor_condition/validation#held"):
        for right in ("force_sensor/train","force_sensor/validation","weight/validation#held"):
            if left=="weight/validation" and right=="weight/validation#held":
                continue
            rates[left+" vs "+right]=len(windows[left]&windows[right])
    for left in ("force_unlabeled/train","weight/train","motor_condition/train#held","force_sensor/train"):
        for right in ("motor_condition/validation#held","force_sensor/validation","weight/validation#held"):
            rates[left+" vs "+right]=len(windows[left]&windows[right])
    separate={}
    for one in ("train","validation"):
        for two in ("train","validation"):
            for l in list(windows):
                if l.startswith("motor_condition/"+one+"#pick_place_object_"):
                    for r in list(windows):
                        if r.startswith("weight/"+two+"#") and not r.endswith("#held"):
                            overlap=len(windows[l]&windows[r])
                            if overlap:
                                separate[l+" vs "+r]=[overlap,len(windows[l]),len(windows[r])]
    write(DOC/"gravity_check.json",dict(whole_record=notes,identical_six_step_windows=rates,overlap_by_condition=separate,
          calibration=read(TEMP/"prior.json"),locked=read(TEMP/"locked.json")))
    groups=defaultdict(list)
    for name in ("gravity","gravity_vertical","gravity_inputs"):
        rows=table(name)
        emit(name,rows)
        if name=="gravity":
            for r in rows:
                groups[(r["panel"],r["method"],int(r["damping_mm"]),r["signal"])].append(r)
    results=[]
    for (panel,method,damping,side),rows in sorted(groups.items()):
        n=48 if panel=="training_oof" else 6
        assert len(rows)==n and len(set(r["record"] for r in rows))==n
        rms=[float(r["rmse_N"]) for r in rows] if side=="contact" else []
        above=np.mean([float(r["above_N"])for r in rows])
        if rms:
            ref={r["record"]:float(r["rmse_N"]) for r in groups[panel,"contact_mean",35,side]}
            wins=sum(ref[r["record"]]>float(r["rmse_N"])for r in rows)
        results.append(dict(panel=panel,method=method,damping_mm=damping,source=side,records=len(rows),
                       mean_rmse_N=np.mean(rms) if rms else "",worst_N=max(rms) if rms else "",
                       above_1N=above,vs_contact_mean35_wins=wins if rms else ""))
    emit("gravity_summary",results)
    print(notes,rates,len(results))


if __name__=="__main__":
    check()
