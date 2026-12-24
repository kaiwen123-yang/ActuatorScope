"""Verify both captured backpropagation graphs against ordinary autograd on the same paired batch."""
import sys
import torch as t
import learn37 as tr
from base37 import D,write


def compare(name):
    tr.setup(6100)
    model=tr.model.build(name).cuda()
    datasets=[tr.data(tag) for tag in ('train00','train02')]
    runs=[tr.materialize(model,x)for x in datasets]
    update=t.optim.AdamW(model.parameters(),lr=.0002,fused=True)
    def vec():
        return t.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    size=tr.micro(name)
    rows=[]
    for i,j in enumerate([0,1,0]):
        ids=t.arange(tr.BATCH)+i*tr.BATCH
        model.zero_grad(set_to_none=False)
        values=runs[j](ids)
        first=vec()
        model.zero_grad(set_to_none=False)
        batch=[]
        for k in ids.split(size):
            step=[a.index_select(0,k).cuda()for a in datasets[j]]
            batch.append(tr.train_step(model,step,tr.BATCH//size))
        second=vec()
        ref=t.stack(batch).mean(0)
        diff=float(t.linalg.norm(first-second)/t.linalg.norm(second))
        assert diff<.002 and t.isfinite(first).all()
        t.testing.assert_close(values,ref,atol=.0001,rtol=.0001)
        rows.append(dict(length=int(datasets[j][1].size(1)),relative_gradient=diff,
                         max_metric=float(abs(values-ref).max())))
        update.step()
    write(D/'meta'/('gradient_'+name+'.json'),dict(model=name,measurements=rows))
    print(name,rows)


if __name__=='__main__':
    compare(sys.argv[1])
