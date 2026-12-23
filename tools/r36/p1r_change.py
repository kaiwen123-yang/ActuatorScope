"""Additional P1R matched-support study. Shared networks and C loss; no changes to main weights."""
from concurrent.futures import ThreadPoolExecutor
import os,math,json,time,sys,fcntl,subprocess as sp
import numpy as np, torch as t
from scipy.stats import t as student
import p1r_support as a
from p1r_support import co,d,C,D,E,tr,q,read
from p1r_verify import value,contrasts
import p1r_score as s
REG=co.TOP/'experiments/r36/p1r_support.md'
MODES=('joint','gru')
def name(k,j):return f'protected_{k}_{j}'
def path(k,j):return E/'models'/(name(k,j)+'.pt')
def source():return [co.sha(__file__),co.sha(REG),co.sha(E/'state'/'train.json'),*a.sign(),*tr.signature()]
def receipt(k,j):
    f=path(k,j);out=read(f.with_suffix('.json'))
    # Backward compatibility with the six completed P1R5 weights. Their scorer had
    # a local loop variable shadowing name(). Training, inputs and objectives are unchanged.
    expected=source()
    if out['source'][0]=='38ae0539f6cf98648c584c2149649cc63288fb9b1cf0c7710ba6f678bc7b24a0':
        from hashlib import sha256
        from pathlib import Path
        trainer=Path(__file__).read_bytes().rsplit(b'def train(k,j):',1)[1].split(b'def interval(',1)[0]
        assert sha256(trainer).hexdigest()=='fa96071fa2f81c102ff4873366688a6c034a0f0a604c01a35ed7cc17675e7c68'
        expected[0]=out['source'][0]
    assert out['sha']==co.sha(f)and out['source']==expected and len(out['curve'])==16
    assert (out['mode'],out['seed'])==(k,j)
    return out
def load(k,j):
    r=receipt(k,j);model=tr.net.model(k,1).cuda()
    ck=t.load(path(k,j),map_location='cuda',weights_only=True)
    assert ck['source']==r['source']and ck['curve']==r['curve']
    model.load_state_dict(ck['weights']);return model.eval()
def train(k,j):
    tr.setup(j);target=path(k,j)
    if target.with_suffix('.json').exists():receipt(k,j);return
    sig=source()
    assert k in MODES and j in tr.SEEDS
    registered=read(E/'state'/'train.json')
    assert registered['source']==a.sign()
    def dataset(keys):
        for tag in keys:assert registered['tags'][tag]==read(a.path(tag).with_suffix('.json'))['sha']
        return tuple(t.from_numpy(np.concatenate(r)).cuda()for r in zip(*(a.get(tag)for tag in keys)))
    trainset=dataset(d.TRAIN);valid=dataset(['valid'])
    m=tr.net.model(k,1).train().cuda()
    opt=t.optim.AdamW(m.parameters(),lr=.00068,fused=True,weight_decay=.012)
    curve=[];elapsed=0.;resume=E/'resume'/target.name
    if resume.exists():
        ck=t.load(resume,map_location='cuda',weights_only=True)
        assert ck['source']==sig
        m.load_state_dict(ck['weights']);opt.load_state_dict(ck['opt']);curve=ck['curve'];elapsed=curve[-1]['seconds'];del ck
    assert len(trainset[0])==65536 and tr.BATCH==512
    row=tuple(v[:512].clone()for v in trainset)
    step=tr.capture(m,row);start=time.perf_counter()
    print('START',k,j,len(curve),flush=True)
    for epoch in range(len(curve),16):
        out=[]
        for b,idx in enumerate(tr.perm(65536,j,epoch).unbind()):
            i=128*epoch+b
            for v,u in zip(trainset,row):t.index_select(v,0,idx,out=u)
            opt.param_groups[0]['lr']=.00068*min(1.,(i+1)/96)*(.07+.465*(1+math.cos(math.pi*i/2048)))
            r=step();g=t.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
            opt.step();out.append(t.cat([r,g[None]]))
        scores=t.stack(out)
        assert t.isfinite(scores).all()and scores[:,-1].max()>0 and sig==source()
        curve.append(dict(epoch=epoch+1,train=scores.mean(0).tolist(),valid=tr.evaluate(m,valid),seconds=elapsed+time.perf_counter()-start))
        print('EPOCH',epoch+1,'valid',curve[-1]['valid'][1],'seconds',round(curve[-1]['seconds'],1),flush=True)
        meta=dict(source=sig,mode=k,seed=j,params=tr.net.params(m),steps=i+1,curve=curve)
        if epoch==15:
            tr.save(target,dict(**meta,weights=m.state_dict()))
            co.write(target.with_suffix('.json'),dict(**meta,sha=co.sha(target)))
            load(k,j)
        else:tr.save(resume,dict(**meta,weights=m.state_dict(),opt=opt.state_dict()))
def launch(spec):
    k,j=spec
    with (D/'logs'/(name(k,j)+'.log')).open('a')as fp:
        proc=sp.run([sys.executable,'-Bu',__file__,k,str(j)],env=dict(os.environ,R_MEM='.112'),stdout=fp,stderr=fp)
    co.write(E/'state'/(name(k,j)+'.json'),dict(rc=proc.returncode))
    if proc.returncode:raise RuntimeError(spec)
    r=receipt(k,j);print('SIGNED',name(k,j),time.strftime('%T'),flush=True);return r['sha']
def queue():
    with (E/'state'/'training.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
        lanes=min(3,free//14500);assert lanes>0
        print('LANES',lanes,free,flush=True)
        tasks=[(k,j)for j in tr.SEEDS for k in MODES]
        with ThreadPoolExecutor(lanes)as pool:hashes=list(pool.map(launch,tasks))
        co.write(E/'state'/'trained.json',dict(hashes=hashes,tasks=tasks))
def interval(base,model):
    x=base-model;n=len(x)
    assert n==512
    lo=x.mean()+student.ppf(.025/36,n-1)*x.std(ddof=1)/np.sqrt(n)
    return dict(gain=float(x.mean()),lower=float(lo),worse=int((x<-1.e-6).sum()))
@t.inference_mode()
def score():
    tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    assert read(E/'state'/'trained.json')['hashes']==[receipt(k,j)['sha']for j in tr.SEEDS for k in MODES]
    old={k:[tr.load(q.spec(k,j))for j in tr.SEEDS]for k in MODES}
    new={k:[load(k,j)for j in tr.SEEDS]for k in MODES}
    signed=read(E/'state'/'test.json')
    table={};count=ok=0;summary={}
    for tag in d.TEST:
        assert signed['tags'][tag]==co.sha(a.path(tag))
        c,x,o,p,goal,x0,o0,p0,pf=a.get(tag,('context','x','o','f','target','x_normal','o_normal','f_normal','f_fixed'))
        def run(net,x,o,p):
            tensors=[t.from_numpy(v).cuda()for v in (c,x,o,p)]
            z=t.cat([net(*row)[1]for row in zip(*(v.split(256)for v in tensors))])
            assert t.isfinite(z).all()
            t.testing.assert_close(z[:,:,1,:2],z[:,:,3,:2],atol=.00012,rtol=.00012)
            return z.cpu().numpy()*d.SCALE
        pred={'prior':p[None,...,1:7]*d.SCALE,'fixedphys':pf[None,...,1:7]*d.SCALE,
              'soft':p0[None,...,1:7]*d.SCALE}
        for k in MODES:
            pred['before_'+k]=np.stack([run(model,x0,o0,p0)for model in old[k]])
            pred['after_'+k]=np.stack([run(model,x,o,p)for model in new[k]])
        # Use exact archived teacher precision, not the normalized training target.
        with np.load(E/'raw'/(tag+'.npz'))as ar:y=ar['truth'].astype(float)
        np.testing.assert_allclose(goal*d.SCALE,y,atol=2e-6)
        records={}
        for method,z in pred.items():
            rec=[C.metrics(y,yp)for yp in z]
            records[method]={k:np.mean([g[k]for g in rec],0)for k in rec[0]}
            for yy,r in zip(z,rec):
                for key,v in contrasts(value(yy)-value(y)).items():np.testing.assert_allclose(v,r[key],atol=1.e-7)
        out=E/'pred'/(tag+'.npz');co.save(out,**pred)
        summary[tag]=dict(seed=a.SEEDS[tag],sha=co.sha(out),n=512,methods={method_id:{k:v.mean(0).tolist()for k,v in z.items()}for method_id,z in records.items()})
        for case,field,idx in s.cases(tag):
            arr={k:v[field][:,idx]for k,v in records.items()}
            if field=='interaction':arr['zero']=records['prior']['zero'][:,idx]
            checks={}
            if tag!='exact':
                for k in ('before_joint','after_gru','fixedphys','prior'):
                    checks[k]=interval(arr[k],arr['after_joint'])
                    count+=1;ok+=int(checks[k]['lower']>0)
            table[tag+'_'+case]=dict(values={k:float(v.mean())for k,v in arr.items()},checks=checks)
            print(tag,case,{k:round(float(v.mean()),4)for k,v in arr.items()},flush=True)
    assert count==36
    result=E/'reports'/'result.json'
    co.write(result,dict(source=source(),scope='P1R new diagnostic roots only',tests=count,positive=ok,metrics=summary,table=table,
                     training={path(k,j).stem:receipt(k,j)for k in MODES for j in tr.SEEDS}))
    co.write(E/'state'/'scored.json',dict(sha=co.sha(result),positive=ok))
if __name__=='__main__':
    co.verify()
    if sys.argv[1]=='queue':queue()
    elif sys.argv[1]=='score':score()
    else:train(sys.argv[1],int(sys.argv[2]))
