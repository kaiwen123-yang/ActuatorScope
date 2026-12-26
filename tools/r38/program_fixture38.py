"""Independent synthetic fixture for the score and command-to-packet interfaces. No assessment data."""
import program_score38 as a
import numpy as np


def test():
    D=a.data
    tag=D.PILOT
    z,u,b,r,n,*_=D.basic.design(tag)
    v=D.data(tag);q=np.arange(256).reshape(64,4)[:,:2].flatten()
    assert np.array_equal(u,v["cmd"][q])
    for kind in D.KINDS:
     dev=D.devices(tag,z,kind)
     x,y,_,_=D.simulate(kind,dev,u)
     packets=D.basic.ref.receive(y,n[:,:160])
     views=dict(cmd=u,packet=packets,ref=r)
     truth=dict(z=dev,noise=n[:,160:],x=x)
     for law in (*a.HELD,a.laws37.CONTINUE):
      row,obs,end=a.execute(kind,views,truth,law,np.zeros((len(x),50)),0,a.start(views,truth))
      x2,y2,g2,_=D.simulate(kind,dev,row[...,0],x,u[:,-1],160,grid=True)
      np.testing.assert_array_equal(y2[:,:,:6],row[:,:,1:7])
      np.testing.assert_array_equal(g2,row[:,:,7:])
      np.testing.assert_array_equal(x2,end[0])
      np.testing.assert_array_equal(D.basic.ref.receive(y2,n[:,160:210]),obs)
      if law.integral==0.:
       s,t,state=a.execute(kind,views,truth,law,np.zeros((len(x),4)),0,a.start(views,truth))
       j,k,state=a.execute(kind,views,truth,law,np.zeros((len(x),46)),4,state)
       np.testing.assert_array_equal(np.concatenate([s,j],1),row)
     print(kind,row.shape)
    v=np.zeros((4,8,10,6));u=v.copy()
    u[:,1:,:,3]=np.arange(4)[:,None,None]
    np.testing.assert_allclose(a.difference(u,v,3,1000.),[500,2500])
    np.testing.assert_allclose(a.difference(u,u,3,1000.),0)
    M=np.arange(512)
    assert a.compare_case("unit","A","q",[M]*3,[M+1]*3,1120)["low"]==1.


if __name__=="__main__":
    test()
