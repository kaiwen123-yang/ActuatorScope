"""Independent reader for locked B6 outputs. No refitting and no controller choices here."""
import sys
import numpy as np
from base37 import load,save,sha,get,write,sign
import score37
import split37
from comparison37 import contrast,summarize
from fresh_predict37 import METHODS,ROOT,data


def one(name,seed):
    header=ROOT/'pred'/f'{name}_{seed}.json'
    manifest=get(header)
    assert set(manifest['files'])==set(data.SPEC)
    saved={}
    for tag in data.SPEC:
        f=ROOT/'pred'/f'{name}_{seed}_{tag}.npz'
        r=get(f.with_suffix('.json'))
        assert sha(f)==manifest['files'][tag]==r['sha']
        assert r['initial']==get(data.paths(tag)[2].with_suffix('.json'))
        z=load(f)
        if tag in data.P1:
            gold=data.hidden(tag)
            table=score37.planar(z,gold)
            fields=[]
            for seq in (z['wave'],gold['truth']):
                x=seq[...,3].astype('d')*1000.
                fields.append(x[:,1:]-x[:,:1])
            s=split37.split(*fields)
            np.testing.assert_allclose(s['interaction'],table['interaction'],atol=1.e-8)
            table.update(common_sq=s['common'],contrast_sq=s['difference'],amplitude=s['predicted'])
        else:
            ref=data.paths(tag)[3]
            assert sha(ref)==get(ref.with_suffix('.json'))['sha']
            gold=load(ref)
            table=score37.closed(z,gold)
            mean=(z['sequence'][...,4].astype('d')*z['mass'].astype('d')[:,None,:,None]).sum(2)
            s=split37.split(mean*1000.,gold['sequence'][...,4]*1000.)
            table.update(common_sq=s['common'],contrast_sq=s['difference'])
        assert all(len(v)==data.SPEC[tag][1] and np.isfinite(v).all()for v in table.values())
        file=ROOT/'score'/f.name
        save(file,**table)
        saved[tag]=sha(file)
    write(ROOT/'score'/header.name,dict(lock=sha(header),files=saved,
         source=sign(__file__,score37.__file__,split37.__file__)))


def retrieve(tag,name,seed):
    p=ROOT/'score'/f'{name}_{seed}.json'
    f=p.parent/f'{p.stem}_{tag}.npz'
    r=get(p)
    assert sha(ROOT/'pred'/p.name)==r['lock'] and r['files'][tag]==sha(f)
    return load(f)


def testlist(tag):
    if tag in data.P2:
        return ('q50','track_mrad')
    return ['q','effect']+(['interaction']if tag in ('move','rest','long','exchange')else[])


def table():
    rows=[];tests=[];controllers=[];by_seed=[];decomp=[]
    rivals=[m for m in METHODS if m not in ('moment','composed')]
    assert len(rivals)==12
    issued={tag:get(data.paths(tag)[3].with_suffix('.json'))for tag in data.P2}
    for tag in data.SPEC:
        bank={}
        for m,seedlist in METHODS.items():
            values=[retrieve(tag,m,s)for s in seedlist]
            bank[m]={k:np.stack([x[k]for x in values])for k in values[0]}
            group=bank[m]
            n=data.SPEC[tag][1]
            common=group['common_sq'].mean()
            diff=group['contrast_sq'].mean()
            meta=dict(root=tag,model=m,parents=n,seeds=len(seedlist))
            decomp.append(dict(**meta,shared_rms=common**.5,contrast_rms=diff**.5,
                               fraction=diff/(common+diff),total=(common+diff)**.5))
            for k,x in group.items():
                mean=x.mean(0)
                if k.startswith('law_'):
                    for j,law in enumerate(data.LAWS):
                        a=mean[:,j]
                        controllers.append(dict(**meta,law=law.name,field=k[4:],mean=a.mean(),p95=np.quantile(a,.95)))
                    continue
                assert mean.shape==(n,)
                tail=int(np.ceil(.05*n))
                rows.append(dict(**meta,field=k,mean=mean.mean(),p50=np.median(mean),
                             upper5=np.sort(mean)[-tail:].mean(),lower5=np.sort(mean)[:tail].mean(),
                             maximum=mean.max()))
                if k in (*testlist(tag),'controller_regret','selected_breach','selected_dense_breach',
                        'actual_pair','amplitude','selected_gain','command50','i','shaft'):
                    for i,s in enumerate(seedlist):
                        by_seed.append(dict(root=tag,model=m,parents=n,field=k,seed=s,mean=x[i].mean()))
        for a,others in [('moment',rivals),('composed',['full','moment'])]:
            count=48 if a=='composed'else (192 if tag in data.P1 else 96)
            for b in others:
                for field in testlist(tag):
                    delta=bank[b][field]-bank[a][field]
                    tests.append(dict(root=tag,a=a,b=b,field=field,family=count,
                         direction=int((delta.mean(1)>0).all()),**contrast(delta.mean(0),count)))
    for n in (192,96,48):
        assert sum(k['family']==n for k in tests)==n
    summarize(ROOT/'report',dict(trajectory=rows,checks=tests,controller=controllers,
                components=decomp,seeds=by_seed,numerical=[dict(root=k,**{v:r[v]for v in
                ['half_trajectory_mrad','parents_checked']})for k,r in issued.items()]))


if __name__=='__main__':
    if sys.argv[1]=='table':
        table()
    else:
        one(sys.argv[1],int(sys.argv[2]))
