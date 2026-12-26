"""R38 persistent electromechanical observer. No teacher attributes or policy labels as inputs."""
import torch as t
from torch import nn

from core38 import SEEDS, D
import motor37 as base
import learn37 as old
from motor37 import FAST, LOCAL, N, DT, mlp, weighted

METHODS = ("joint", "plain", "direct", "unpaired", "gru", "retain", "fixedmass")
# Four local correction coordinates: effective inertia, resisting torque,
# transient friction and drive bias. Only the external moment has an absolute label.
LIMIT = .19


def project(v, innovation):
    """V^T (I + V V^T)^(-1) innovation. Explicit symmetric 3x3 adjugate in FP32."""
    a,b,c = v.unbind(-2)
    xx = 1.+(a*a).sum(-1)
    yy = 1.+(b*b).sum(-1)
    zz = 1.+(c*c).sum(-1)
    xy,xz,yz = (a*b).sum(-1),(a*c).sum(-1),(b*c).sum(-1)
    d = yy*zz-yz*yz
    e = xz*yz-xy*zz
    f = xy*yz-xz*yy
    g = xx*zz-xz*xz
    h = xy*xz-xx*yz
    i = xx*yy-xy*xy
    det = xx*d+xy*e+xz*f
    x,y,z = innovation.unbind(-1)
    w = t.stack((d*x+e*y+f*z,e*x+g*y+h*z,f*x+h*y+i*z),-1)/det[...,None]
    return (v*w[...,None]).sum(-2)


class Revision(base.Port):
    """Retain the same local mechanical state through a real update and a counterfactual rollout."""
    def __init__(self, method):
        super().__init__("port",576)
        self.method = method
        self.mode = "unpaired" if method=="unpaired" else "port"
        # Basis is a function of the prior hypothesis; no current measurement enters it.
        self.basis = mlp(LOCAL+FAST+8+6+4,128,17)
        with t.no_grad():
            self.basis[-1].weight.mul_(.15)
            self.basis[-1].bias.zero_()

    def initial(self, c):
        return (*super().initial(c),c.new_zeros(len(c),N,4))

    def update(self, state, evidence, taps):
        return (*super().update(state[:7],evidence,taps),state[7])

    def receive(self, state, actual, y):
        # Only here does an actual packet change the persistent correction.
        _,s,h,e,prior,_,_,z = state
        raw = self.basis(t.cat([s,h,e,y,z],-1)).float()
        columns,gates,confidence = raw.split([12,4,1],-1)
        v = columns.unflatten(-1,(3,4)).tanh()
        r = (12.*(actual[:,None]-y[...,:3])).asinh()
        if self.method=="direct":
            # Same number of learned coefficients and the same innovation. No ridge solve.
            dz = (v*r[...,None]).sum(-2)
        else:
            dz = project(v,r)
        alpha = (.03+.62*gates.sigmoid())*(2.*dz).tanh()
        z = z + alpha-alpha.abs()*z
        g,s,h,e,lp,j,c = super().receive(state[:7],actual,y)
        if self.method!="fixedmass":
            # Flat evidence cannot favour any explanation. Centering only shifts the normalizer.
            loss = r.square().mean(-1)
            mean = (loss*prior.softmax(1)).sum(-1,keepdim=True)
            eta = 1.6*confidence[...,0].sigmoid()
            lp = lp + eta*(mean-loss)/(1.+mean+loss)
        return g,s,h,e,lp,j,c,z

    def advance_worlds(self, state, cmd, r):
        g,s,h,e,odds,J,c,z = state
        # Same pretrained constitutive map for both sides of the transmission.
        local = t.cat((s,h,e,cmd.expand(-1,N)[...,None],r),-1)
        hnew,rate,raw = self.mechanics(local).float().split((FAST,FAST,16),-1)
        h = h+rate.sigmoid()*(hnew.tanh()-h)
        a,v,q,w,di,z1,z2,old_q = e.unbind(-1)
        motor,load,bias,K,B,pre,am,ex,dr,fr1,fr2,lam1,lam2,cap,delay,sv = raw.unbind(-1)
        inertia,external,transient,drive = z.unbind(-1)
        travel = .08*(r[...,3]-old_q)+DT*3.*w
        slip = travel.abs()
        quiet = DT/(1.+100.*(travel/DT).square())

        def bristle(x,length,rate):
            relax = quiet*rate
            decay = (-(slip/length+relax)).exp()
            target = travel/(slip+length*relax+1.e-7)
            return x*decay+(1.-decay)*target

        z1 = bristle(z1,.012,.08+7.5*lam1.sigmoid())
        z2 = bristle(z2,.043,.005+1.5*lam2.sigmoid())
        if self.method!="retain":
            # Only the transient coordinate is allowed to wash out with sliding distance.
            transient = transient*(-slip/.018-1.8*quiet).exp()
        z = t.stack((inertia,external,transient,drive),-1)
        a,v,q,w = .08*a,3.*v,.08*q,3.*w
        j = J*(1.+.48*am.tanh())*(1.+.45*inertia)
        current = di+((motor+.32*drive).tanh()-di)*(.25+.74*delay.sigmoid())
        avg = 1.7*(.5*(current+di)+.38*dr.tanh())
        friction = .21*(fr1.tanh()*z1+fr2.tanh()*z2)+.14*transient
        damping = .017+.14*sv.sigmoid()
        dm = .00145/(DT*DT)+.155/DT+18.
        dl = j/(DT*DT)+damping/DT
        free_m = (.00145*v/DT+.60*avg-18.*a)/dm
        free_l = (j*w/DT+.86*load.tanh()-friction-.85*q-LIMIT*external)/dl
        stiffness = 5.+178.*K.sigmoid()
        coupling = stiffness+(.02+.53*B.sigmoid())/DT
        elastic = stiffness*(a-q-.011*bias.tanh())+.46*pre.tanh()
        shaft = (elastic+coupling*(free_m-free_l))/(1.+coupling*(1./dm+1./dl))
        da,dq = free_m-shaft/dm,free_l+shaft/dl
        va,vl = da/DT,dq/DT
        new_e = t.stack(((a+da)/.08,va/3.,(q+dq)/.08,vl/3.,current,z1,z2,r[...,3]),-1)
        end_current = current-.23*cap.tanh()*va
        packet_current = current+.37*ex.tanh()
        inc = t.stack((new_e[...,0],new_e[...,1],packet_current,new_e[...,2],shaft/1.5,end_current),-1)
        return (g,s,h,new_e,odds,J,c,z), r+inc

    def external(self, state):
        return LIMIT*(self.forecast_weights(state)*state[7][...,1]).sum(1)


class Plain(base.Port):
    """B1 continued under exactly the new losses. Auxiliary torque never changes a rollout."""
    def __init__(self):
        super().__init__("port",576)
        self.method = "plain"
        self.readout = mlp(LOCAL+FAST+8,144,1)

    def external(self, state):
        value = self.readout(t.cat(state[1:4],-1)).float().squeeze(-1)
        return LIMIT*(self.forecast_weights(state)*value.tanh()).sum(1)


class Recurrent(base.Recurrent):
    def __init__(self):
        super().__init__()
        self.method = "gru"
        self.readout = mlp(2*self.layers.hidden_size+3,24,1)

    def external(self, state):
        return LIMIT*self.readout(t.cat((state[0].flatten(1),state[1][:,:3]),-1)).float().squeeze(-1).tanh()


def outputs(net, c, x, rx, evidence, taps, f):
    state,prior = net.scan(c,x,rx,evidence,taps)
    torque = net.external(state)
    if net.separate:
        worlds = net.scenarios(state,f)
        mass = net.forecast_weights(state)
        y = (worlds*mass[:,None,None,:,None]).sum(3)
    else:
        y = net.roll_open(state,f)
        worlds,mass = y.unsqueeze(3),y.new_ones((len(c),1))
    return (prior,y,worlds,mass),torque


def build(method, seed, initialize=True):
    assert method in METHODS and seed in SEEDS
    t.manual_seed(seed)
    net = Recurrent() if method=="gru" else Plain() if method=="plain" else Revision(method)
    if initialize:
        name = "gru37" if method=="gru" else "port"
        warm = old.load_model(old.key(name,seed))
        missing,unused = net.load_state_dict(warm.state_dict(),strict=False)
        assert len(missing)==4 and not unused
        assert all(k.startswith(("basis.","readout.")) for k in missing)
    return net.cuda()


def fetch(method, seed):
    from core38 import read, sha
    f = D/"models"/f"{method}_{seed}.pt"
    m = read(f.with_suffix(".json"))
    assert sha(f)==m["sha"] and m["method"]==method and m["seed"]==seed
    net = build(method,seed,False)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.eval()
