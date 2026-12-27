"""Post-hoc opportunity for revising the prefix. Limited to identical initial histories."""
from base39 import *
import recourse_score39 as original
from recourse_score39 import TEST,d,sim,choice,ROUTES
from jobs39 import job,run

R=original.R
RECEIPT=OUT/"state/recourse.report.json"
LOCK=R/"recourse_bound.json"
FIELDS=("shared","full","readable","shared_own","read_own","menu_premium","observation_loss",
        "premium_after_direct","advantage_over_natural","direct_read_gain",
        "positive_premium","changed_prefix","extra_over_direct","extra_over_natural")


def value(table,identical):
    # table (parent,law,prefix,suffix). B and H share a common prefix per initial history.
    paired=table.mean(1).max(2)
    supplied=table.max(3).mean(1)
    attainable=np.where(identical,paired,supplied)
    assert (paired<=attainable+1.e-10).all()and(attainable<=supplied+1.e-10).all()
    ref=paired.max(1)
    best=supplied.max(1)
    full=attainable.max(1)
    # On a tie in direct performance choose the prefix with the largest readable value.
    winners=paired>=ref[:,None]-1.e-12
    direct=np.where(winners,attainable,-np.inf).argmax(1)
    ix=np.arange(len(table))
    same=attainable[ix,direct]
    left=full-same
    right=same-ref
    np.testing.assert_allclose(left+right,full-ref,atol=1.e-12)
    assert left.min()>=-1.e-11 and right.min()>=-1.e-11
    return dict(shared=ref,full=best,readable=full,shared_own=paired[:,0],read_own=attainable[:,0],
          menu_premium=best-ref,observation_loss=best-full,premium_after_direct=left,
          advantage_over_natural=full-attainable[:,0],direct_read_gain=right,
          positive_premium=(best-ref>.01),changed_prefix=(left>1.e-10),
          extra_over_direct=left>.01,extra_over_natural=(full-attainable[:,0])>.01),paired,attainable


def group(k):
    v=d.get(k)
    actual=sim.truth(k)
    rx=sim.observed(k)
    h=v["packet"]
    same=(h[::2]==h[1::2]).all((1,2))
    assert (v["cmd"][::2]==v["cmd"][1::2]).all()
    keep=(actual["amplitude"]>0.)&same
    count=keep.sum()
    assert count>1
    obs=(rx[::2]==rx[1::2]).all((2,3))[keep]
    price=actual["cost"]
    n=len(h)//2
    delta=(price-price[:,:1,:1]).reshape(n,2,7,17,13)[keep]
    gain=-delta[...,0]
    useful=np.where((delta[...,1:]>1.e-7).any(4),0.,gain)
    assert (useful[:,:,0,0]==0).all()
    bound,constant,adapt=value(useful,obs)
    route,first,post=choice.fetch(k,"inside")
    ix=np.arange(n*2)
    results={}
    gap=0.
    row0=np.arange(count)
    for j,m in enumerate(ROUTES):
        p=route["route"][:,j]
        action=p[::2][keep]
        np.testing.assert_array_equal(action,p[1::2][keep])
        block={}
        for i,name in ((0,"masked"),(3,"read")):
            sel=post["index"][ix,p,i].reshape(n,2)[keep]
            equal=obs[row0,action] if i else np.ones(count,bool)
            np.testing.assert_array_equal(sel[equal,0],sel[equal,1])
            y=useful[row0[:,None],np.arange(2),action[:,None],sel].mean(1)
            top=(adapt if i else constant)[row0,action]
            assert (y<=top+1.e-10).all()
            block[name]=y
        results[m]=dict(blind=block["masked"],with_feedback=block["read"],
             available=adapt[row0,action],initial_loss=bound["readable"]-adapt[row0,action],
             further_loss=adapt[row0,action]-block["read"],information=block["read"]-block["masked"],
             overlap=(adapt[row0,action]-constant[row0,action])>.01)
        np.testing.assert_allclose(results[m]["initial_loss"]+results[m]["further_loss"]+block["read"],
               bound["readable"],atol=1.e-12)
    base=dict(tag=k,tier=d.TIER[k],task=d.TASKS[k],program=d.K[k],parents=int(count),positive=int((actual["amplitude"]>0).sum()))
    def means(data):
        return {name:float(a.mean())for name,a in data.items()}
    return dict(**base,**means(bound)),[dict(**base,method=m,**means(r))for m,r in results.items()]


def reduce_rows(raw):
    result=[]
    for tier in ("original","mixed"):
        for task in (*d.TASK,"all"):
            use=[q for q in raw if q["tier"]==tier and task in ("all",q["task"])]
            for name in dict.fromkeys(q.get("method","bound")for q in use):
                x=[q for q in use if q.get("method","bound")==name]
                n=sum(q["parents"] for q in x)
                p=sum(q["positive"] for q in x)
                avg={v:sum(q[v]*q["parents"]for q in x)/n for v in x[0]
                     if v not in ("tier","task","tag","program","method","parents","positive")}
                result.append(dict(tier=tier,task=task,method=name,parents=n,positive=p,groups=len(x),**avg))
    return result


def test():
    a=np.zeros((3,2,2,3))
    a[:,:,0,0]=.7
    a[:,0,1,1]=1.
    a[:,1,1,2]=1.
    a[2,:,0,0]=.4
    obs=np.array([[True,True],[True,False],[True,False]])
    v,s,r=value(a,obs)
    np.testing.assert_allclose(v["menu_premium"],[.3,.3,.5])
    np.testing.assert_allclose(v["premium_after_direct"],[0.,.3,0.])
    np.testing.assert_allclose(v["direct_read_gain"],[0.,0.,.5])
    print("cases",v["readable"],flush=True)


def report():
    test()
    values=[]
    orders=[]
    for k in TEST:
        data,route=group(k)
        values.append(data)
        orders.extend(route)
    paired=reduce_rows(values)
    models=reduce_rows(orders)
    assert [x["parents"]for x in paired if x["task"]=="all"]==[2668,2033]
    for label,cells in (("origins",values),("available",paired),("allocation",orders),("loss",models)):
        export(R/f"recourse_{label}.csv",cells)
    write(LOCK,dict(source={**original.source(),**signed(__file__)},input=sha(RECEIPT),
         fresh=0,groups=len(values),conditions=len(orders),same=4701))
    print(len(values),len(orders),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        items=[job("all",["recourse_bound39.py","report"],[LOCK,*[R/f"recourse_{k}.csv"
            for k in ("origins","available","allocation","loss")]],
            sources=[Path(v.__file__)for v in (original,choice,sim,d)],inputs=[RECEIPT,d.FIRST,d.LATER])]
        run("recoursebound",items,dict(cpu=1,gpu=1),check="--check"in sys.argv)
