"""Supplementary goal-only sensitivity audit of open simulated P08H/N batches.

No changes to the original commands, response data or primary reference.
Evaluate a counterfactual task family on fixed 7-action menus using an optional
additional smooth reference. Record all amplitudes, both signs and all weak
histories. The goal is known before candidate selection. This study changes only
the scoring target and provides no evidence about predictive accuracy.
"""
import argparse
import csv
import io
import numpy as np
from p09_saturation import OUT, prepare, plant, require, digest
DEST=OUT/'p09_goal_grid.csv'

def evaluate(tag,seed):
    rows, same, strong, cmd, ref, ratio, hz, limit=prepare(tag,seed)
    q,raw,voltage,cut=plant(cmd,ratio,hz,limit)
    for i,r in enumerate(rows):
        require(digest(q[:,i,:])==r['q_sha256'],'wrong original trajectory digest')
    require(np.array_equal(same,(cut[:,:128]==cut[:,128:]).all(0)),'cut mismatch')
    require(np.array_equal(same,~strong[:128]),'wrong matched pairs')
    y=q.astype(float)*1000
    goals=ref.astype(float)*1000
    output=[]
    for duration in [100,150,200]:
        pulse=np.sin(np.pi*np.minimum(1,np.arange(200)/duration))**2
        for magnitude in [0,20,40,60,80,100,120,140,160]:
            trial=[]
            for sign in [1,-1]:
                target=goals+magnitude*sign*pulse[:,None]
                require(np.array_equal(target[:,:128],target[:,128:]),'wrong reference')
                costs=np.sqrt(np.mean((y-target[:,:,None])**2,axis=0)).reshape(2,128,7)[:,same,:]
                opt=costs.min(-1)
                choose=costs.argmin(-1)
                trial.append(((choose[0]!=choose[1]),
                              (costs-opt[...,None]).mean(0).min(-1),
                              (costs[:,:,0]-opt).mean(0)))
            switched,regret,gain=[np.stack(x) for x in zip(*trial)]
            output.append(dict(panel=tag,duration_ms=duration,mag_mrad=magnitude,
                parents=32,pairs=64,signs=2,winner_switches=int(switched.sum()),
                parents_ever_switching=int(switched.reshape(2,32,2).any((0,2)).sum()),
                mean_min_pair_regret_mrad=regret.mean(),
                max_min_pair_regret_mrad=regret.max(),
                mean_oracle_gain_mrad=gain.mean()))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    records=evaluate('hidden',881216)+evaluate('repeat',881221)
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader()
    for row in records:
        writer.writerow({k:format(v,'.10g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    if args.write:
        DEST.write_bytes(buffer.getvalue().encode('utf-8'))
    require(DEST.read_text(encoding='utf-8')==buffer.getvalue(),'summary mismatch')
    print(buffer.getvalue())
