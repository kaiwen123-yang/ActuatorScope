"""Check for actual paired transfers between joints; marginals need not be paired switches."""
from mx_dxspread import *
def plan():
    verify_graph("dxspread",True)
    return {"summary":Task("mx_dxburden.py",files=EXTRA_FILES+("mx_dxspread.py",DIR/"dxspread/summary/done.json"))}

def main(out):
    a=np.concatenate([np.load(verify(DIR/f"dxspread/p{i}")/"cases.npz")["y"]for i in range(0,ALLOC_N,BLOCK)])
    rows=[]
    for old,new in (("boost","yaw"),("boost","ends"),("boost","weighted"),("physical","physical_yaw"),
                    ("physical","physical_all"),("neural","neural_all"),("neural_all","neural_cost"),
                    ("neural_all","neural_limit")):
        idx=[CONTROLS_X.index(k)for k in (old,new)]
        for level in (0.,.05):
            base=a[:,:,:,0,16:]
            excess=(a[:,:,:,idx,16:]>(1.+level)*base[:,:,:,None]+DRY)
            high=excess.reshape(ALLOC_N,len(PHASES),2,2,4,6).any((2,4))
            y=high[:,:,0];z=high[:,:,1]
            source=y[:,:,0]&~y[:,:,1:].any(2)
            lost=source&~z[:,:,0]
            new_others=~y[:,:,1:].any(2)&z[:,:,1:].any(2)
            transfer=lost&new_others
            saved=lost&~z[:,:,1:].any(2)
            assert (saved|transfer==lost).all() or not lost.any()
            assert int(source.sum())==int((source&z[:,:,0]).sum()+transfer.sum()+saved.sum())
            tasks=joint_contact(a[:,:,:,idx[1]],a[:,:,:,0])["task"].all(2)
            rows.append(dict(before=old,after=new,tolerance=level,n=source.size,first_only=int(source.sum()),
                retained_first=int((source&z[:,:,0]).sum()),new_other=int(new_others.sum()),
                first_replaced=int(transfer.sum()),clear=int(saved.sum()),also_task=int((saved&tasks).sum()),
                **{f"to_J{i+1}":int((transfer&z[:,:,i]).sum())for i in range(1,6)}))
    export(out/"transfer.csv",rows)
    result(dict(conditions=ALLOC_N*len(PHASES),checks=len(rows)))
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
