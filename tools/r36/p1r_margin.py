"""Post hoc C diagnostic. Calibrate a joint max error on validation, never on the evaluated roots."""
import numpy as np,torch as t
from p1r_score import C,co,tr,d,D,q,A,read,path,SCALE
from p1r_report import table
R=D/'reports'
def difference(y):
    z=C.burden(y)[...,:4]
    return z-z[:,:1]
def plan(y,margin):
    d=difference(y)
    keep=(d+margin<=1.e-8).all(2);keep[:,0]=True
    return np.where(keep,C.load_cost(y),np.inf).argmin(1)
@t.inference_mode()
def main():
    co.verify();tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    x=[t.from_numpy(a).cuda()for a in A.get('valid',True,False)]
    target=d.load('valid',['truth'])['truth'][:,2].astype(float)
    unit=np.array([1.7,1.7,1.5,1.5])
    rows={};slacks=[]
    for seed in tr.SEEDS:
        spec=q.spec('joint',seed)
        m=tr.load(spec)
        y=t.cat([m(*b)[1][:,2]for b in zip(*(z.split(256)for z in x))]).cpu().numpy()*SCALE
        diff=(difference(target)-difference(y))/unit
        worst=diff.reshape(1024,2,4,4).max((1,2,3))
        margin=np.quantile(worst,.95,method='higher')*unit
        assert (margin>=0).all()
        slacks.append(margin.tolist())
        with np.load(path(spec))as f:
            for tag in d.TEST:
                truth=d.load(tag,['truth'])['truth'][:,2].astype(float)
                pred=f[tag][:,2]
                for key,rate in [('plain',0.),('adjusted',1.)]:
                    pick=plan(pred,rate*margin)
                    if rate==0:np.testing.assert_array_equal(pick,C.choose(pred,True))
                    info=C.outcome(truth,pick)
                    row=rows.setdefault(tag,{}).setdefault(key,{k:[]for k in ('nonzero','exceeded','gain','regret')})
                    for k in row:row[k].append(float(info[k].mean()))
    results={k:{mode:{key:float(np.mean(x))for key,x in v.items()}for mode,v in r.items()}for k,r in rows.items()}
    txt=['# 预测约束和真实模拟负担之间的距离',
         '事后诊断，使用已在训练中监测的验证根，不能当成独立校准或安全认证。只评第 160 拍，三个主 B 权重不变。各根每父两臂平均。任务段为十拍。相对回零，用验证对象中两臂、四案、四负担的最大低估量计算第 95 百分位。电流以 1.7 A、轴矩以 1.5 N·m 为单位。候选预测负担加上相应裕量仍未超过回零才可换案。实际越界指仿真中有任一项比回零大，按全部对象计算。',
         table(['分组','原换案率','原越界率','原增益 mrad','加裕量换案率','加裕量越界率','加裕量增益 mrad'],
               [[tag,*[r[m][k]for m in ('plain','adjusted')for k in ('nonzero','exceeded','gain')]]for tag,r in results.items()]),
         '若换案率也变为零，越界减少来自回退。该结果不能证明模型能安全利用更好的动作。']
    (R/'margin.md').write_text('\n\n'.join(txt)+'\n')
    co.write(R/'margin.json',dict(source=co.sha(__file__),seed_margins=slacks,results=results,
               scope='post hoc development signal only',weights=[tr.receipt(q.spec('joint',j))['sha']for j in tr.SEEDS]))
    print('MARGIN',slacks,flush=True)
if __name__=='__main__':main()
