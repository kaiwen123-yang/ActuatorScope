"""All 17 physical counterfactuals per label cut. Scoring data are generated only behind the prospect lock."""
from base39 import *
import alias_data39 as d
from alias_data39 import PILOT,TRAIN,VALID,TEST,K,F,CUTS,PHASE,screen,sim,audit,laws37,u
import torch as t


def menu():
    return actions(20)


def actions(H):
    base=t.zeros(1,H)
    basis=screen.search.basis(H,1,base)
    x=screen.search.first(base,basis,1)
    b=screen.search.second("stencil",None,None,None,base,basis,1)
    return t.cat([x,b],1)[0].numpy()


def run(kind,parameters,start,x,previous,packet,ref,noise,offsets,sub=4):
    # Separate low-level decisions respect actual measurements throughout each suffix.
    n,k=len(x),len(offsets)
    repeat=lambda b:np.repeat(b,k,0)
    z,now,prev,y=map(repeat,(parameters,x,previous,packet))
    record=[]
    law=laws37.CONTINUE
    assert law.current==law.integral==0.
    for j in range(20):
        target=repeat(ref[:,j]).astype("d")
        cmd,_=laws37.reference_action(law,y,target,0.,prev,np.tile(offsets[:,j],n))
        assert abs(cmd).max()<=.1500001 and abs(cmd-prev).max()<=.0470001
        now,a,b,_=d.simulate(kind,z,cmd[:,None],now,prev,start+j,sub)
        prev=cmd
        y=u.basic.ref.receive(a[:,0],repeat(noise[:,j]))
        record.append(np.column_stack((cmd,a[:,0,:6],b[:,0])).reshape(n,k,13))
    seq=np.stack(record,2)
    assert (seq[:,:,0]==seq[:,:1,0]).all()
    return seq


def paths(tag):
    return [F/"label"/(tag+ext)for ext in (".npz",".json")]


def generate(tag):
    if tag in TEST:
        assert (F/"pred/locked.json").is_file()
    v,h=d.get(tag),d.get(tag,True)
    offsets=menu()
    n=len(v["cmd"])
    data=[]
    for j,(arm,cut) in enumerate(CUTS):
        ref=v["ref"].astype("d")
        prior=h["tape"][:,arm,:cut,:6]
        last=h["x"][:,arm,cut-160]
        packet=v["packet"][:,arm,cut-1]
        cmd=v["cmd"][:,arm,cut-1]
        seq=run(K[tag],h["z"],cut,last,cmd,packet,ref,h["noise"],offsets)
        np.testing.assert_array_equal(seq[:,0],seq[:,1])
        np.testing.assert_array_equal(seq[::2][h["load"]==0],seq[1::2][h["load"]==0])
        cost=sim.costs(seq,ref,prior)
        for i in range(17):
            np.testing.assert_allclose(cost[:,i],audit.recompute(seq[:,i],prior,ref),atol=1.e-9,rtol=0.)
        effect=sim.effects(cost)
        gain=effect[...,0]
        unsafe=(effect[...,1:]>sim.EPS).any(-1)
        utility=np.where(unsafe,0.,gain)
        assert (utility[:,:2]==0.).all()
        full=.5*(utility[::2].max(1)+utility[1::2].max(1))
        same=.5*(utility[::2]+utility[1::2]).max(1)
        assert (full>=same-1.e-10).all()
        check=(v["packet"][::2,arm,:cut]==v["packet"][1::2,arm,:cut]).all((1,2))
        np.testing.assert_array_equal(full[h["load"]==0],same[h["load"]==0])
        if tag==PILOT:
            fine=run(K[tag],h["z"],cut,last,cmd,packet,ref,h["noise"],offsets,sub=8)
            level=sim.costs(fine,ref,prior)
            estimate=np.where((sim.effects(level)[...,1:]>sim.EPS).any(-1),0.,sim.effects(level)[...,0])
            print(PHASE[j],"same",int(check.sum()),"full",full.mean(),"difference",(full-same).mean(),
                  "half-step max change",abs(cost[:,:,0]-level[:,:,0]).max(),
                  "index changes",int((estimate.argmax(1)!=utility.argmax(1)).sum()),flush=True)
        data.append(dict(sequence=seq[...,:11].astype("f"),cost=cost,identical=check,
                  common=same,individual=full,decision_gap=full-same))
    f,r=paths(tag)
    save(f,**{key:np.stack([a[key]for a in data])for key in data[0]})
    write(r,dict(version=d.version(),source=sha(__file__),output=sha(f),input=sha(d.paths(tag)[2]),
                rows=n,plans=n*17*3,prospective=sha(F/"pred/locked.json")if tag in TEST else None))
    print(tag,n,3*17*n,flush=True)


def get(tag):
    f,r=paths(tag)
    record=read(r)
    assert record["output"]==sha(f) and record["input"]==sha(d.paths(tag)[2])and record["source"]==sha(__file__)
    return load(f)


if __name__=="__main__":
    generate(sys.argv[1])
