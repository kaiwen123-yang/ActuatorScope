"""Pilot-only crosscheck of the first issuable action over four decision times."""
import numpy as np
import torch as t
import program_service38 as u
from core38 import write,sha
from program_data38 import S


def fixture():
 c=u.c
 output=[]
 heads=u.cpu.setup()
 c.pred.setup()
 cuda=c.swap.gate()
 v,h=c.pilot_case()
 for m,rule in (("drive","guard"),("T_point","direction"),("T_neural","fixed"),("worlds","native"),("neural","direction")):
  t.manual_seed(6101)
  if m in c.pred.OLD or m=="drive":
   cpu=u.cpu.fetch(m,6101)
   gpu=c.pred.fetch(m,6101)
  else:
   cpu=c.pred.model.Joint(m).eval();gpu=c.pred.model.Joint(m).eval().cuda()
   gpu.load_state_dict(cpu.state_dict())
  a=c.episode(m,gpu,rule,cuda,v,h,"standard",True)
  data=[]
  for j in (0,2,4,6):
   b=[c.subset(x,slice(j,j+1))for x in (v,h)]
   data.append(u.confirm(m,rule,cpu,heads,*b,*[a[k][j]for k in ("trace","plans","decision","allowed","risk")]))
  d=np.concatenate(data)
  print(m,rule,len(d),d[:,:4].sum(0).astype(int),d[:,4:].max(0),flush=True)
  output.append(dict(model=m,rule=rule,requests=len(d),choice=int(d[:,0].sum()),mask=int(d[:,1].sum()),
         risk_threshold=int(d[:,3].sum()),risk_max=d[:,4].max(),plan_max_rad=d[:,5].max(),
         command_max_rad=d[:,6].max(),above_1urad=int((d[:,6]>1.e-6).sum())))
 write(S/"cpu_command_pilot.json",dict(program=sha(__file__),source=u.version(),cases=output,
         drive=c.pred.checkpoint("drive",6101),old={m:c.pred.checkpoint(m,6101)for m in c.pred.OLD}))


if __name__=="__main__":
 fixture()
