"""Reproducible descriptive charts from public aggregate CSV. No platform fonts required to generate."""
from dx_registry import REPORT,table,require
from html import escape
import sys
INK="#122d43"
MUTED="#456171"
BLUE="#2466a3"
GREEN="#007768"
GREY="#5d7284"
RUST="#a45127"
def one(name,**conditions):
    items=[v for v in table(REPORT/("jx_"+name+".csv"))if all(v[k]==s for k,s in conditions.items())]
    require(len(items)==1,(name,conditions))
    return items[0]
class Chart:
    def __init__(self,title,desc):
        self.items=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 664" width="1080" height="664" role="img">',
         '<title>'+escape(title)+'</title><desc>'+escape(desc)+'</desc>',
         '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" fill="'+INK+'">']
        self.rect(0,0,1080,664,"#f3f7fa")
        self.rect(0,0,1080,7,GREEN)
        self.text(42,57,title,30,INK,700);self.text(43,96,desc,19,MUTED)
    def rect(self,x,y,w,h,c,r=0):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}" rx="{r}"/>')
    def text(self,x,y,s,size=18,c=INK,bold=400,anchor="start"):
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{c}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def panel(self,x,title,unit):
        self.rect(x,126,494,420,"#ffffff",14)
        self.text(x+24,167,title,22,INK,700)
        self.text(x+24,201,unit,16,MUTED)
    def row(self,x,y,name,value,limit,color,label):
        require(0<=value<=limit,(name,value))
        self.text(x+24,y,name,18);self.text(x+470,y,label,19,color,700,"end")
        self.rect(x+24,y+12,445,11,"#e9eff4",3)
        self.rect(x+24,y+12,445*value/limit,11,color,3)
    def finish(self,a,b):
        self.text(44,592,a,19,INK,600);self.text(44,627,b,17,MUTED)
        return "\n".join(self.items+["</g></svg>",""])
def force():
    c=Chart("同一批实测记录，三维力和力的大小给出不同结论","OpenManipulator-X  ·  六条有标签验证记录等权，3634 个计分时刻  ·  误差越低越好")
    for x,title,key in ((36,"三维力向量","vector_rmse_N"),(550,"力的大小","magnitude_rmse_N")):
        c.panel(x,title,"RMSE  /  N     从 0 到 1.2，左右同尺度")
        for j,(k,name,col)in enumerate((("NeuralActuator","NeuralActuator  官方默认",GREY),("raw","原遥测 GRU",BLUE),
              ("informed","同物理输入 GRU",BLUE),("linked","四关节联合读出  linked",GREEN),("project","仅力矩逆解  project",GREEN))):
            v=float(one("omx_summary",window="official_stream",method=k)[key])
            c.row(x,246+62*j,name,v,1.2,col,f"{v:.4f}")
    return c.finish("联合读出的向量误差均值比官方低 16.9%，力的大小仍由官方估得更准。",
                    "作者发布权重与自研单任务重训的开发对照。没有开封正式测试，也没有验证跨设备迁移。")
def control():
    c=Chart("能按时发令，哪些结果真正改善了？","左图复跑 36 个旧系统各两种未来。右图为 72 个新系统按真实软件时钟运行的一种未来。")
    c.panel(36,"旧系统  ·  同一内环和命令空间","同时满足任务和逐轴要求的次数，分母 72")
    for j,(k,n,col)in enumerate((("true_nominal","已知仿真对象，单情景",GREY),("true_stacked","已知仿真对象，多情景",GREY),
         ("estimated_stacked","估计模型，多情景",GREEN),("known_gain","估计模型，另告知真实增益类别",RUST))):
        v=int(one("bridge_summary",policy=k)["joint"])
        c.row(36,251+78*j,n,v,72,col,f"{v} / 72")
    c.panel(550,"新系统  ·  B 加共同方向","相对 B 仅反馈，两种积分密度均需满足")
    data=one("clock_results",mode="timed",method="fuse_stack",reference="fuse_stay")
    for j,(k,n)in enumerate((("force","全程与沿面力跟踪同时改善"),("kinematic","再要求位置不恶化"),
                           ("task","再保接触峰值和退出"),("timely_joint","再保 24 项逐轴负担"))):
        v=int(data[k]);c.row(550,251+78*j,n,v,72,GREEN if j<3 else RUST,f"{v} / 72")
    return c.finish("右图 72 个系统的计划全部按时返回，69 个实际改令。两图的样本不同。",
       "逐轴增加不等于发生过流。这里只对比原始指标，最新学习修正的独立结果见同页表格。")
if __name__=="__main__":
    emit=sys.argv[1:]==["--write"]
    for file,data in (("jx_forces.svg",force()),("jx_control.svg",control())):
        path=REPORT/file
        if emit:
            require(not path.exists(),file);path.write_bytes(data.encode())
        require(path.read_bytes()==data.encode(),file)
        print(file,len(data))
