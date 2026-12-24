"""Secondary diagnosis of an absolute-error plateau on identical histories.
This is a scoring decomposition only. It cannot alter any controller or forecast.
"""
from pathlib import Path
import sys
import numpy as np

from base37 import D,SEEDS,sha,load,write,get
from comparison37 import summarize
from table37 import methods
from fresh_predict37 import METHODS,data


def inputs(stage):
    if stage=='primary':
        methods_here=methods('primary')
        pred=D/'forecasts'
        observed=D/'p2'/'future.npz'
        tag='future'
    else:
        methods_here=METHODS
        pred=data.ROOT/'pred'
        observed=data.paths('unannounced')[3]
        tag='unannounced'
    assert get(observed.with_suffix('.json'))['sha']==sha(observed)
    label=load(observed,'sequence','ref')
    ref=label['ref'].astype('d')[:,None]
    actual=1000*np.sqrt(np.square(label['sequence'][...,4]-ref).mean(-1))
    def read(m,seed):
        key=m+'_'+str(seed)
        if stage=='primary':
            p=pred/key/(tag+'.npz')
            head=D/'meta'/('locked_'+key+'.json')
        else:
            p=pred/(key+'_'+tag+'.npz')
            head=pred/(key+'.json')
        assert get(head)['files'][tag]==sha(p)
        z=load(p,'sequence','mass')
        raw=1000*np.sqrt(np.square(z['sequence'][...,4].astype('d')-ref[:,:,None]).mean(-1))
        estimate=(raw*z['mass'].astype('d')[:,None]).sum(2)
        return estimate
    return methods_here,actual,read


def analyze(stage):
    names,true,read=inputs(stage)
    a,b=true[::2],true[1::2]
    left,right=np.minimum(a,b),np.maximum(a,b)
    mid=(a+b)/2
    half=(right-left)/2
    assert len(a)==512
    results=[];paired=[];series={}
    for m,seeds in names.items():
        y=np.stack([read(m,s)for s in seeds])
        gap=np.abs(y[:,::2]-y[:,1::2])
        pred=(y[:,::2]+y[:,1::2])/2
        extra=np.maximum(left-pred,0)+np.maximum(pred-right,0)
        loss=(np.abs(pred-a)+np.abs(pred-b))/2
        square=((pred-a)**2+(pred-b)**2)/2
        np.testing.assert_allclose(loss,half+extra,atol=2.e-13,rtol=1.e-13)
        np.testing.assert_allclose(square,half**2+(pred-mid)**2,atol=2.e-12,rtol=1.e-13)
        # Distinguish any numerical disagreement between predictions for identical
        # twins from the algebraic plateau for an exactly common estimate.
        reported=(np.abs(y[:,::2]-a)+np.abs(y[:,1::2]-b))/2
        flat=(pred>=left)&(pred<=right)
        common=(gap==0)
        certified=(common&flat).all((0,2))
        results.append(dict(sample=stage,model=m,parents=len(a),seeds=len(seeds),laws=a.shape[1],
              left_right_half=half.mean(),extra=extra.mean(),mae=reported.mean(),common_mae=loss.mean(),
              mass_inside=flat.mean(),all_inside=certified.sum(),same=common.mean(),
              maximum_pair_gap=gap.max(),rmse=(square.mean()**.5),floor=(np.mean(half**2)**.5),
              center_rmse=(np.mean((pred-mid)**2)**.5)))
        series[m]=(certified,reported.mean((0,2)),extra.mean((0,2)))
    for method in (['port']if stage=='primary'else['moment','composed']):
        for rival in names:
            if rival==method:continue
            sure_a,x,extra=series[method]
            sure_b,y,other=series[rival]
            joint=sure_a&sure_b
            d=y-x
            if joint.any():
                assert np.max(np.abs(d[joint]))<1.e-12
            paired.append(dict(sample=stage,a=method,b=rival,parents=len(a),
                  proven_ties=int(joint.sum()),roundoff_nonzero=int((joint&(d!=0)).sum()),
                  better_outside=int(((~joint)&(d>0)).sum()),worse_outside=int(((~joint)&(d<0)).sum()),
                  difference=d.mean(),excess_difference=(other-extra).mean()))
    summarize(D/'audit'/('ambiguity_'+stage),dict(plateau=results,ties=paired))


if __name__=='__main__':
    analyze(sys.argv[1])
