"""Cut-time warmup, state quality and complete scoring use separate controller inputs."""
from mx_tkcheck import plan as base_plan,DIR,POP,link,Task,transfer,Path,os,setup
def plan():
    code=base_plan()["cal"].files
    live=(DIR/"tgref/summary/done.json",*(link(r,i)for r,i in POP),
          *(DIR/"tgref"/(f"p{r}_{i}")/"done.json"for r,i in POP))
    return {"summary":Task("mx_tkread.py",files=code+live+("mx_tkread.py",))}
if __name__=="__main__":
    setup(84899);transfer(Path(os.environ["MX_OUT"]))
