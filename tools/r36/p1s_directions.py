"""A: separate mechanism discrimination from prehistory correlations using matched twins."""
import json,numpy as np
from scipy.stats import rankdata
from pathlib import Path
import p1s_score as s
from p1s_score import C,d,D,q,tr,read,co,TEST
R=D/'reports'
AXES=('inertia','friction','transmission')
CLASS={'up':(1,0,0),'down':(1,0,0),'joint':(1,1,1),'friction':(0,1,0),'spring':(0,0,1)}
def auc(y,p):
    a=y.astype(bool);m=a.sum();n=len(a)-m
    assert m*n>0
    return float((rankdata(p)[a].sum()-m*(m+1)/2)/(m*n))
def aggregate(label,confidence):
    # Confidence is the uncalibrated internal write score, not an exact cause probability.
    a=label.astype(bool)
    prob=confidence/(4.-3.*confidence)
    return dict(positive=int(a.sum()),negative=int((~a).sum()),auc=auc(a,confidence),
        recall=float((confidence[a]>.5).mean()),false_positive=float((confidence[~a]>.5).mean()),
        raw_brier=float(np.mean((confidence-label)**2)),odds_corrected_brier=float(np.mean((prob-label)**2)))
def analyze(mode):
    info={};early={};late={};records={};examples={}
    for tag in TEST:
        with np.load(s.raw_file(mode,tag))as a:pi=a['cause'].astype(float)
        ids=np.arange(pi.shape[1])
        assert pi.shape[1:]==(2048,112,3)
        raw=d.read(tag,['params'])
        onset=raw['params'][1::2,16].astype(int)
        target=s.tr.A.label(raw['params'])
        if tag in CLASS:
            labels=np.asarray(CLASS[tag])
            np.testing.assert_array_equal(target[1::2,111],np.broadcast_to(labels,(1024,3)))
            assert not target[::2].any()
            np.testing.assert_allclose(pi[:,::2,:44],pi[:,1::2,:44],rtol=1e-5,atol=1e-5)
            series={}
            for n in (0,1,2,4,8,16,32,48):
                k=onset-48+n
                pair=pi[:,1::2][...,np.arange(1024),k,:]
                control=pi[:,::2][...,np.arange(1024),k,:]
                assert pair.shape==(len(pi),1024,3)
                if n==0:np.testing.assert_allclose(pair,control,rtol=1e-5,atol=1e-5)
                p=pair.mean(0);c=control.mean(0)
                series[str(n)]=dict(average=p.mean(0).tolist(),sibling=c.mean(0).tolist(),
                   active=(p>.5).mean(0).tolist(),false_positive=(c>.5).mean(0).tolist(),
                   relative=((p>c+1.e-7)+.5*(abs(p-c)<=1.e-7)).mean(0).tolist())
            info[tag]=series
        else:
            assert not target.any()
        latest=pi[:,:,-1].mean(0)
        examples[tag]=dict(false_positive=(latest>.5).mean(0).tolist()if tag not in CLASS
               else (latest[::2]>.5).mean(0).tolist(),average=latest.mean(0).tolist(),
               gap=np.mean(abs(latest[1::2]-latest[::2]),0).tolist())
        if tag in CLASS:
            early[tag]=(target[:,62],pi[:,:,63].mean(0))
            late[tag]=(target[:,110],latest)
    bytime={}
    for name,batch in [('early',early),('late',late)]:
        labels=np.concatenate([a[0]for a in batch.values()]);scores=np.concatenate([a[1]for a in batch.values()])
        bytime[name]={axis:aggregate(labels[:,j],scores[:,j])for j,axis in enumerate(AXES)}
    # Contrast changed inertia vs friction and transmission. Single arms: no device counted twice.
    known=np.concatenate([late[k][0][1::2,0]for k in ('up','down','friction','spring')])
    raw=np.concatenate([late[k][1][1::2,0]for k in ('up','down','friction','spring')])
    bytime['load_vs_other']=aggregate(known,raw)
    return dict(paired=info,bytime=bytime,all_conditions=examples)
def main():
    co.verify()
    methods=(*q.PRIMARY,'direct','rigid','noquiet','nosense')
    out={}
    for mode in methods:
        s.validate(mode)
        out[mode]=analyze(mode)
        print('A',mode,out[mode]['bytime']['load_vs_other'],flush=True)
    co.write(R/'directions.json',dict(source=[co.sha(__file__),*s.sign()],scope='synthetic pre-assimilation scores, descriptive',results=out))
if __name__=='__main__':main()
