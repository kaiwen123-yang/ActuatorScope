"""Offline arm geometry and observability diagnostic. No real device endpoints."""
from common import *
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET

def geometry():
    f=DATA/"h/piper_h_description.urdf"
    check(sha(f)=="e4a25bf410c2ec9529abeeb11df7e2e95fccf6e52d3224bf318c6c5763a409a8","P11 geometry")
    robot=ET.parse(f)
    xyz=[];rpy=[]
    for i in range(6):
        joint=robot.find(f"./joint[@name='joint{i+1}']")
        check(joint.find("axis").get("xyz")=="0 0 1","axis")
        origin=joint.find("origin")
        xyz.append(np.fromstring(origin.get("xyz"),sep=" "))
        rpy.append(np.fromstring(origin.get("rpy"),sep=" "))
    return np.array(xyz),Rotation.from_euler("xyz",rpy).as_matrix()

def fk(q):
    xyz,rot=geometry()
    q=np.atleast_2d(q)
    T=np.broadcast_to(np.eye(3),(len(q),3,3))
    p=np.zeros((len(q),3));cent=[];axes=[]
    for i in range(6):
        p=p+T@xyz[i];cent.append(p)
        T=T@rot[i]@Rotation.from_euler("z",q[:,i:i+1]).as_matrix()
        axes.append(T[:,:,2])
    p=p+.1425*T[:,:,2]
    J=np.cross(np.stack(axes,1),p[:,None]-np.stack(cent,1))
    return p,J

def sweep(j):
    rng=np.random.default_rng([361411,j])
    q=rng.uniform([-.36,.21,-.85,-.4,-.52,-.3],[.36,.68,-.34,.4,-.12,.3],(128,6))
    direction=rng.normal(size=(128,3))
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    # Matched Gaussian increments scaled to one radius. Axis reach gains are not real torque limits.
    delta=rng.normal(size=(128,127,6));delta*=.11/np.linalg.norm(delta,axis=2,keepdims=True)
    z=np.concatenate([q[:,None],q[:,None]+delta],axis=1)
    p,J=fk(z.reshape(-1,6));p=p.reshape(128,128,3)
    M=J.reshape(128,128,6,3)
    a=np.einsum("nkij,nj->nki",M,direction)
    arm=abs(a).max(2);info=np.square(a).sum(2)
    ok=np.linalg.norm(p-p[:,:1],axis=2)<=.04
    i=np.arange(128)
    best=np.where(ok,arm,np.inf).argmin(1)
    dual=np.where(ok&(info>=info[:,:1]),arm,np.inf).argmin(1)
    return np.column_stack([arm[:,0],arm[i,best],arm[i,dual],info[:,0],info[i,best],info[i,dual],ok.sum(1)])

def main():
    verify()
    q0=np.array([.1,.55,-.65,.15,-.2,.2])
    q=np.tile(q0,(2,1));q[0,1]=.2
    p,J=fk(q)
    fd=np.stack([(fk(q+d)[0]-fk(q-d)[0])/2.e-6 for d in np.eye(6)*1.e-6],1)
    err=float(abs(J-fd).max());check(err<2.e-9,"Jacobian")
    np.testing.assert_allclose(J[:,2,0],[.30830508,.158077482],atol=2e-8)
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",10))) as ex:
        data=np.vstack(list(ex.map(sweep,range(64))))
    save(DATA/"geo.npz",rows=data)
    check((data[:,1]<=data[:,2]).all() and (data[:,2]<=data[:,0]).all() and (data[:,5]>=data[:,3]).all(),"ordering")
    report("geo",parents=len(data),candidates=128,seed=361411,fd_error=err,J3_per_unit_X=J[:,2,0].tolist(),
        candidate_count_min_med_p95_max=stats(data[:,6]),mean_max_arm_m=data[:,:3].mean(0).tolist(),
        lowered_info=int((data[:,4]<data[:,3]-1e-12).sum()),dual_strict_improvement=int((data[:,2]<data[:,0]-1e-12).sum()),
        mean_information_m2=data[:,3:6].mean(0).tolist())
if __name__=="__main__":main()
