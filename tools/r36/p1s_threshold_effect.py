"""Post-hoc diagnostic. No retraining, new thresholds, edits to the internal transition, or reranking."""
import numpy as np
import p1s_directions as a
from p1s_score import read,co,D,R,raw_file,TEST,validate
def measure(mode):
    raw={}
    for tag in TEST:
        with np.load(raw_file(mode,tag))as z:x=z['cause']
        raw[tag]=x[:,:,-1,0].astype(float)
    positives=np.concatenate([raw[k][:,1::2]for k in ('up','down')],1)
    controls=np.concatenate([raw[k][:,1::2]for k in ('friction','spring')],1)
    mixed=np.concatenate((positives,controls),1)
    label=np.r_[np.ones(positives.shape[1]),np.zeros(controls.shape[1])]
    # Positive-label weight 4. Undoing the weighting changes the nominal 0.5 cutoff to 0.8.
    results={}
    for threshold in (.5,.8):
        yes=positives.mean(0)>threshold
        no=controls.mean(0)>threshold
        out={k:float(np.mean(v[:,1::2].mean(0)>threshold))for k,v in raw.items()}
        results[str(threshold)]=dict(recall=float(yes.mean()),fpr=float(no.mean()),tags=out,
             false_per_seed=[float((x>threshold).mean())for x in controls],
             recall_per_seed=[float((x>threshold).mean())for x in positives])
    return dict(n=len(label),class_balance=label.mean().item(),scores=results,
           positive_quantiles=np.percentile(positives.mean(0),[1,5,50,95]).tolist(),
           negative_quantiles=np.percentile(controls.mean(0),[1,5,50,95]).tolist(),
           auc=a.auc(label,mixed.mean(0)))
if __name__=='__main__':
    co.verify();rows={}
    for method in ('abc','gru'):
        validate(method)
        rows[method]=measure(method)
        print(method,[(k,v['recall'],v['fpr'])for k,v in rows[method]['scores'].items()])
    co.write(R/'threshold_effect.json',dict(source=[co.sha(__file__),co.sha(R/'early.json'),co.sha(a.__file__)],results=rows))
