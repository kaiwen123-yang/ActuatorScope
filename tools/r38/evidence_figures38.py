"""Rebuild evidence diagrams from public summaries with Python's standard library."""
from pathlib import Path
from collections import defaultdict
from html import escape
from xml.etree import ElementTree as ET
from statistics import mean
from hashlib import sha256
import sys,csv,json

ROOT=Path(__file__).resolve().parents[2]
E=ROOT/"experiments/r38"
sys.path.insert(0,str(ROOT/"tools/r37"))
from figures37 import SVG

INK="#102F3E"
TEXT="#3E5869"
MUTED="#5A6F7D"
GREEN="#007660"
ORANGE="#AB431F"
BLUE="#1E5F9C"
LIGHT="#D9E5E8"
PALE="#F1F6F7"
WHITE="#FFFFFF"
TEAL="#E7F5F1"
SAND="#FDF1E9"
PURPLE="#694B92"
OUTPUT={}
SOURCES={}


def table(key,**where):
    p=E/(key+".csv")
    SOURCES[p.name]=sha256(p.read_bytes()).hexdigest()
    with p.open(encoding="utf-8",newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v)for k,v in where.items())]


def number(key,col,**where):
    data=table(key,**where)
    assert data and all(r[col] for r in data)
    return mean(float(r[col]) for r in data)


def word(x,decimals=2):
    return f"{x:.{decimals}f}".replace("-","−")


def arrow(s,x,y,x2,y2,color):
    s.line(x,y,x2,y2,color,2)
    a=8
    u=1 if x2>x else -1
    s.line(x2-u*a,y2-5,x2,y2,color,2)
    s.line(x2-u*a,y2+5,x2,y2,color,2)


def begin(section,title,subtitle,height,description):
    s=SVG(1200,height,title,description)
    s.rect(0,0,1200,8,GREEN)
    s.txt(42,49,"ActuatorScope   /   "+section,16,GREEN,weight=650)
    s.txt(1158,49,"R38     ·     开发证据     /     2026.12.26",15,MUTED,"end")
    s.txt(42,100,title,33,INK,weight=650)
    s.txt(42,137,subtitle,18,TEXT)
    return s


def save(s,name,caption,ref):
    s.line(42,s.h-81,1158,s.h-81,LIGHT,1.7)
    s.txt(42,s.h-48,caption,16,TEXT)
    s.txt(42,s.h-19,"依据   "+ref,14,MUTED)
    b=("\n".join(s.a+["</svg>"])+"\n").encode("utf-8")
    root=ET.fromstring(b)
    assert not any(z.tag.split("}")[-1] in ("script","image","foreignObject") for z in root.iter())
    path=E/(name+".svg")
    path.write_bytes(b)
    OUTPUT[path.name]=sha256(b).hexdigest()


def loop():
    s=begin("01    联合算法","一次收包，怎样改变还来得及发出的命令",
        "候选来自同一份历史。每个试算分支自己产生反馈，最终只有一条真实指令回到电机。",718,
        "按 A 证据、B 机电状态、C 约束动作三步展开。实测只在收到后写入一次。")
    s.rect(42,177,1116,55,PALE,7)
    s.txt(62,212,"合法输入",19,INK,weight=650)
    s.txt(199,212,"已发命令序列   ·   已到驱动角、速度和电流   ·   48 拍初标   ·   当前参考及可选外环",18,TEXT)
    cases=[(42,316,GREEN,"A","判断证据","过去能约束什么","① 看已到报文的差异","② 区分外矩、摩擦与驱动","③ 检查下一次可改令时刻"),
           (407,377,BLUE,"B","恢复与推进","同一状态预报运动和力矩","① 恢复状态及多种相容解释","② 沿每个候选推进驱动和负载","③ 输出角度、传动轴矩和虚拟报文"),
           (833,325,ORANGE,"C","比较并执行","哪条策略值得换","① 比较机理与动作的双差","② 检查跟踪、电流和轴矩","③ 无合格方案时沿用原策略")]
    for x,w,c,k,label,question,*items in cases:
        s.rect(x,264,w,219,PALE,7)
        s.rect(x,264,w,5,c,2)
        s.txt(x+20,307,k,25,c,weight=700)
        s.txt(x+62,307,label,23,INK,weight=650)
        s.txt(x+20,343,question,18,c,weight=550)
        for j,line in enumerate(items):
            s.txt(x+20,383+34*j,line,17,INK)
    for x in (367,793):
        arrow(s,x,374,x+31,374,MUTED)
    s.line(1003,486,1003,516,GREEN,2)
    s.line(1003,516,180,516,GREEN,2)
    s.line(180,516,180,488,GREEN,2)
    s.line(174,496,180,488,GREEN,2)
    s.line(186,496,180,488,GREEN,2)
    s.rect(380,498,425,35,WHITE)
    s.txt(592,522,"实际发令 → 等待回包 → 仅用新证据更新",17,GREEN,"middle",600)
    s.rect(42,560,1116,50,SAND,6)
    s.txt(61,592,"只供训练或评分",17,ORANGE,weight=650)
    s.txt(260,592,"内部状态真值   ·   配对臂   ·   改变时刻   ·   未来实测电流与真实命令   ·   事后最佳动作",17,TEXT)
    save(s,"method","核心是部分可观测的神经物理机电模型。当前状态修订、未来预报与实际控制必须在同一时间线上验证。",
         "研究定义 abc3_joint.md    /    latent_train.md    /    latent_control_plan.md")


def arrival():
    a=table("arrival",method="joint",lag=4,rule="mean")[0]
    examples=table("arrival_examples")
    assert len(examples)==2 and int(a["records"])==1536
    s=begin("02    A   时间与作用","报文已经不同，上层校正还要等多久",
        "未通知变化组的 512 个模拟父，各三种子。以下只看发生变化的第二臂。每拍 20 ms。",800,
        "两条有相反收益的中位样本展示从切换到命令生效的延迟。")
    for j,(v,txt) in enumerate([(int(a["first_packet_on_time"]),"第一份回包出现差异"),
             (int(a["prompt_request"]),"首次可用请求即换方案"),
             (int(a["command_count"]),"到结束前实际改变发令")]):
        x=42+379*j
        s.rect(x,165,358,105,TEAL if j==2 else PALE,6)
        s.txt(x+18,211,f"{v:,}",32,GREEN if j==2 else INK,weight=700)
        s.txt(x+130,210,"/  1,536",17,MUTED)
        s.txt(x+18,248,txt,17,TEXT)
    s.txt(42,316,"两条中位轨迹",21,INK,weight=650)
    s.txt(1158,316,"改善与退步分别取中位附近样本，种子 6101",16,MUTED,"end")
    x=lambda step:208+step*46
    for tick in range(0,21,2):
        s.line(x(tick),369,x(tick),633,LIGHT)
        s.txt(x(tick),356,tick,15,TEXT,"middle")
    s.txt(42,356,"任务拍数",16,MUTED)
    for i,ex in enumerate(examples):
        center=431+141*i
        sign=1 if i==0 else -1
        c=GREEN if i==0 else ORANGE
        s.txt(42,center-1,"父 "+ex["parent"],20,INK,weight=600)
        amt=float(ex["improvement_mrad"])
        assert sign*amt>0
        s.txt(42,center+28,("改善 "if i==0 else "退步 ")+word(abs(amt),3),17,c)
        points=[(int(ex[k]),label,c0)for k,label,c0 in
            (("onset","突变",ORANGE),("received","已收到",BLUE),("proposal","改计划",PURPLE),
             ("command","改命令",GREEN),("beneficial_frame","首次受益",MUTED))]
        s.line(x(0),center,x(20),center,LIGHT,5)
        s.line(x(points[0][0]),center,x(points[3][0]),center,INK,3)
        for j,(tick,label,c0) in enumerate(points):
            above=j in (0,2,4)
            y=center+(-1 if above else 1)*30
            s.line(x(tick),center,x(tick),y,c0,1.8)
            s.point(x(tick),center,c0,"box"if j==3 else "solid",5)
            s.txt(x(tick),y+(-9 if above else 23),label+" "+str(tick),16,c0,"middle",600)
    s.rect(42,653,1116,45,PALE,6)
    s.txt(60,682,"有改令的 "+a["command_count"]+" 条，平均间隔 "+word(float(a["delivery_ms"]),1)+
          " ms。全体平均跟踪额外改善 "+word(float(a["gain_mrad"]),4)+" mrad，校正区间含零。",18,INK)
    save(s,"decision_time","相对另一臂的高层校正，用同一个变化对象作事后重演。单位为 mrad，首次受益一帧不保证全段改善。",
       "AS-R38I6    /    arrival.csv    /    arrival_examples.csv")


def force():
    s=begin("03    B   负载侧外矩","外矩读出改善最大的一段在变化后的第 3–10 拍",
        "新八组试验中两个外矩组。每个模拟父只取真实注入外矩的一条臂，三个种子先平均。",752,
        "六个分层的绝对外矩误差，旧 joint 和新 belief 配对展示，并列出新模型的方向正确率。")
    x=lambda a:310+6.25*a
    s.point(56,182,ORANGE,"open",6)
    s.txt(72,188,"旧 joint",17,INK)
    s.point(194,182,GREEN,"solid",6)
    s.txt(210,188,"新 belief",17,INK)
    s.txt(639,188,"外矩绝对误差   /   mN·m，越低越好",17,TEXT,"middle")
    s.txt(1148,188,"新模型符号正确",16,TEXT,"end")
    for i in range(0,101,20):
        s.line(x(i),236,x(i),625,LIGHT)
        s.txt(x(i),225,i,15,TEXT,"middle")
    for j,tag in enumerate(("np_external","np_external_mix")):
        top=262+j*204
        s.txt(42,top+10,"独立外矩" if j==0 else "混合变化",18,INK,weight=650)
        for k,age in enumerate(("1-2","3-10","11-64")):
            def get(m,key):
                return number("latent_age",key,group=tag,model=m,seen=age)
            a,b=[get(m,"changed_MAE_Nm")*1000 for m in ("joint","belief")]
            n=int(get("belief","parents"))
            y=top+56*k
            s.txt(155,y+6,age.replace("-","–")+" 拍",17,INK)
            s.txt(282,y+6,"n="+str(n),14,MUTED,"end")
            s.line(x(b),y,x(a),y,"#A7B7BF",3)
            s.point(x(a),y,ORANGE,"open",6)
            s.point(x(b),y,GREEN,"solid",6)
            s.txt(x(a)+12,y+6,word(a,1),16,ORANGE)
            s.txt(x(b)-12,y+6,word(b,1),16,GREEN,"end",600)
            s.txt(1139,y+6,word(100*get("belief","sign_correct"),1)+"%",18,INK,"end")
    s.line(42,421,1158,421,LIGHT)
    s.txt(42,648,"前两拍仍偏弱。混合变化下，125 个父的方向正确率只有 68.5%。",18,ORANGE,weight=600)
    save(s,"moment_age","每一行来自不同父。新模型还有额外内部监督和训练数据，图中的改善不能归给单一结构，也不等于真实接触力精度。",
         "AS-R38N8    /    latent_age.csv    /    mN·m 为千分之一牛顿米")



def risk_chart():
    s=begin("04    C   控制与风险","两套时钟下，控制收益和改令风险分别有多大",
        "新策略独立复查   /   未通知未来变化   /   各 1,024 个模拟父，两个时钟使用同一批父。",806,
        "两图显示十九个策略的跟踪收益与改令后任一负担上升的比例。已选策略在独立复核均过线，但覆盖不同。")
    for j,(color,symbol,name) in enumerate(((GREEN,"box","校准时选定"),(BLUE,"open","严格检查"),(ORANGE,"solid","平均筛选"),("#9BABB4","solid","其余策略"))):
        xx=59+171*j
        s.point(xx,182,color,symbol,5.4)
        s.txt(xx+16,188,name,16,TEXT)
    s.txt(1150,188,"纵轴为负担事件数 ÷ 实际改令父数",16,TEXT,"end")
    for j,lag in enumerate((1,4)):
        left=92+579*j
        x=lambda a:left+437*a/4.2
        y=lambda a:575-269*a/.60
        s.txt(left-42,253,str(lag*20)+" ms 后生效",24,INK,weight=650)
        s.txt(left+440,253,"跟踪改善越大越靠右",15,MUTED,"end")
        for tick in (0,.2,.4,.6):
            s.line(left,y(tick),x(4.2),y(tick),ORANGE if tick==.2 else LIGHT,1.3)
            s.txt(left-13,y(tick)+6,str(round(tick*100))+"%",14,TEXT,"end")
        for tick in range(5):
            s.line(x(tick),y(.60),x(tick),575,LIGHT)
            s.txt(x(tick),601,tick,15,MUTED,"middle")
        s.txt(left+220,631,"相对原外环的跟踪改善  /  mrad",16,TEXT,"middle")
        r=table("policy_review",group="nstress",lag=lag)
        assert len(r)==19
        chosen=next(z for z in r if int(z["selected"]))
        styles={"mean":(ORANGE,"solid"),"strict":(BLUE,"open"),chosen["rule"]:(GREEN,"box")}
        for z in sorted(r,key=lambda z:(z["rule"] in styles,z["selected"])):
            xx,yy=x(float(z["gain_mrad"])),y(float(z["risk"]))
            hot=z["rule"] in styles
            color,sym=styles.get(z["rule"],("#9BABB4","solid"))
            if hot:
                s.point(xx,yy,WHITE,"solid",9)
            s.point(xx,yy,color,sym,6 if hot else 3.1)
        s.rect(left-40,654,500,46,TEAL,5)
        description="选定   "+word(float(chosen["gain_mrad"]),3)+" mrad      事件 "+chosen["failures"]+" / "+chosen["triggers"]
        s.txt(left-24,684,description,17,INK,weight=600)
        s.txt(left+445,684,word(float(chosen["risk"])*100,2)+"%",17,GREEN,"end",650)
    save(s,"policy_risk","橙色线为 20% 开发目标。点在下方仍需同时检验覆盖和事件率。只对事先选定的规则作复核，不凭散点挑选。",
         "AS-R38J7    /    policy_review.csv    /    名义时钟，实际 CPU 时延另测")


def program():
    s=begin("05    泛化   隐藏驱动程序","运动预报明显变差，平均跟踪收益仍相近",
        "四个工况、2,048 个独立模拟父。每个程序重做相同 48 拍初标，观察器和风险判别器的权重不变。",731,
        "内环偏移后模型的反馈预报误差变大，控制器实际平均跟踪改善相近，但发生跟踪退步的父比例变高。")
    for x,title in ((47,"程序"),(317,"负载角预报误差"),(687,"控制跟踪改善"),(1054,"跟踪受损父")):
        anchor="start" if x==47 else "middle"
        s.txt(x,206,title,19,INK,anchor,630)
        if x!=47:
            s.txt(x,236,"RMS  /  mrad" if x==317 else "下降量  /  mrad" if x==687 else "至少一臂退步",15,TEXT,anchor)
    axes=((188,310,10),(557,285,2.5),(920,218,15))
    for i,(x,w,limit) in enumerate(axes):
        for q in (0,.5,1):
            s.line(x+w*q,270,x+w*q,578,LIGHT)
            val=q*limit
            s.txt(x+w*q,603,format(val,"g")+("%" if i==2 else ""),14,TEXT,"middle")
    names=(("base","原程序"),("drive","换内环"),("clock","时移变化"),("both","两者同时"))
    for j,(profile,name) in enumerate(names):
        y=302+j*78
        s.txt(47,y+6,name,18,INK,weight=600 if j in (0,3) else 400)
        pred=number("firmware_prediction","feedback_q_mrad",profile=profile,method="belief")
        control=lambda k:number("firmware_policy",k,profile=profile,primary=1,lag=1)
        for i,((x,w,lim),v,color) in enumerate(zip(axes,(pred,control("gain_mrad"),100*control("harm")),
                                                         (ORANGE,GREEN,PURPLE))):
            s.rect(x,y-12,w*v/lim,24,color,2)
            s.txt(x+w*v/lim+9,y+6,word(v,2)+("%"if i==2 else ""),16,INK)
    save(s,"firmware_change","左列为给定外环的 50 拍轨迹预报。中右两列为一拍后生效的策略实际执行，不能用预报精度替代控制效果。",
         "AS-R38X6 / X7    ·    firmware_prediction.csv    /    firmware_policy.csv")


def workload():
    s=begin("06    实现   同一时钟","减少观察器计算，超时和机械负担怎么变",
        "单例 CPU 仿真   /   一拍 20 ms   /   128 个父、两套程序，模型顺序按父随机交叉。",724,
        "两种观察器的服务耗时、超时次数和负担反例。简化版在这些样本上没有迟到，负担增加的记录更多。")
    s.point(55,182,BLUE,"box",6)
    s.txt(74,189,"belief   每八拍重估",17,TEXT)
    s.point(289,182,GREEN,"solid",6)
    s.txt(308,189,"signals   初标及原始回包",17,TEXT)
    s.txt(1154,189,"实测计算时间，不含现场通信",16,MUTED,"end")
    x=lambda n:243+638*n/30.
    for tick in (0,5,10,15,20,25,30):
        s.line(x(tick),253,x(tick),485,ORANGE if tick==20 else LIGHT,1.7 if tick==20 else 1)
        s.txt(x(tick),239,tick,15,ORANGE if tick==20 else TEXT,"middle")
    s.txt(50,239,"服务时长  /  ms",16,INK,weight=600)
    s.txt(1021,239,"P50   /   P95   /   P99",16,TEXT,"middle")
    for i,(part,label) in enumerate((("update","更新状态"),("search","动作搜索"),("all","请求全程"))):
        y=291+i*76
        s.txt(50,y+5,label,19,INK,weight=600)
        for j,(model,color) in enumerate((("belief",BLUE),("signals",GREEN))):
            pos=y-14+27*j
            r=table("light_latency",group="all",model=model,part=part)[0]
            med,high,upper=(float(r[k])for k in ("p50","p95","p99"))
            s.line(x(med),pos,x(upper),pos,color,2)
            s.line(x(med),pos,x(high),pos,color,7)
            s.point(x(med),pos,color,"box" if j==0 else "solid",4)
            s.line(x(upper),pos-5,x(upper),pos+5,color,1.9)
            s.txt(1021,pos+5,"   /   ".join(word(q,2)for q in (med,high,upper)),16,color,"middle",600)
    for i,m in enumerate(("belief","signals")):
        r=table("light",model=m,timing="measured")
        value=lambda k:sum(int(z[k])for z in r)
        num=value("late")+value("skipped")
        v=value("burden_parents")
        xx=42+i*566
        s.rect(xx,522,548,89,TEAL if i else PALE,7)
        s.txt(xx+20,554,m+"     迟到或跳过 "+str(num)+" / 2,048",19,INK,weight=600)
        s.txt(xx+20,587,"负担增加 "+str(v)+" / 256     ·     跟踪改善 "+word(mean(float(z["gain_mrad"])for z in r),3)+" mrad",18,TEXT)
    save(s,"latency_cost","粗线至 P95，细线至 P99。红线标出 20 ms。256 为父和程序组合，改令后的条件事件率另算。",
         "AS-R38J16    /    light_latency.csv    /    light.csv    /    所有结果均为开发记录")


def measurements():
    s=begin("07    实测   公开 OMX","平均力误差降低，主要来自一个施力方向",
        "每个方向一条开发验证轨迹。三维力误差按整条记录取向量 RMSE，单位 N，越低越好。",765,
        "对照砝码与自由运动标定、固定空载偏置在六个施力方向的误差。移除负 z 方向后两者顺序反转。")
    for j,(text,color) in enumerate((("旧标定，使用另两轴的测力记录",BLUE),("自由运动和砝码，不用接触测力标签",GREEN))):
        x=50+j*412
        s.point(x+6,185,color,"open" if j==0 else "solid",5)
        s.txt(x+23,192,text,17,TEXT)
    x=lambda q:175+(q-1.)/1.6*702
    for t in (1.,1.4,1.8,2.2,2.6):
        s.line(x(t),258,x(t),598,LIGHT)
        s.txt(x(t),244,word(t,1),15,TEXT,"middle")
    s.txt(961,244,"旧标定",16,BLUE,"middle")
    s.txt(1100,244,"砝码标定",16,GREEN,"middle")
    values=[]
    for i,d in enumerate(("x_minus","x_plus","y_minus","y_plus","z_minus","z_plus")):
        if d=="z_minus":
            s.rect(40,488,1118,52,TEAL,4)
        y=278+59*i
        s.txt(55,y+7,d[0].upper()+(" 负"if "minus"in d else " 正"),19,INK,weight=600)
        sel=dict(panel="validation",signal="contact",damping_mm=35,direction="force_"+d)
        a,b=[number("gravity","rmse_N",method=m,**sel)for m in ("contact_mean","gravity_free_motion")]
        s.line(x(a),y,x(b),y,MUTED,2.6)
        s.point(x(a),y,BLUE,"open",6)
        s.point(x(b),y,GREEN,"solid",5.5)
        s.txt(961,y+6,word(a,3),17,BLUE,"middle")
        s.txt(1100,y+6,word(b,3),17,GREEN,"middle",600)
        values.append((a,b))
    joint=lambda data:"  →  ".join(word(mean(v),3)for v in zip(*data))+" N"
    s.txt(50,647,"全部六条     "+joint(values),19,INK,weight=600)
    s.txt(608,647,"去掉 Z 负方向     "+joint(values[:4]+values[5:]),19,ORANGE,weight=600)
    save(s,"actual_force","去掉单方向只用于敏感性检查。分组轴是夹具施力标签。砝码给的是已知重量，查询误差用独立力传感器计算。",
         "AS-R38R17    /    gravity.csv    /    未开启官方测试")




def horizon():
    s=begin("08    B   公平对照","训练也延长至 50 拍以后，反馈预报的排名发生变化",
        "测试始终是 50 拍自主反馈。原权重、额外 10 拍监督和额外 50 拍监督，在相同的 4,096 个新父上评分。",728,
        "两图用斜率展示 neural、belief 和 point 的反馈角度误差、传动轴矩误差随训练时域变化，延长训练后 neural 的角度更准。")
    legend=(("neural",ORANGE,"递归对照 neural"),("belief",BLUE,"多解推进 belief"),("point",GREEN,"先平均状态 point"))
    for j,(model,color,desc) in enumerate(legend):
        x=56+286*j
        s.point(x,183,color,"solid" if j==0 else "box" if j==1 else "open",5)
        s.txt(x+18,189,desc,17,INK)
    for panel,(column,label,factor,bottom,top) in enumerate((
             ("feedback_q_mrad","负载角误差  /  mrad",1.,2.,5.5),
             ("feedback_shaft_Nm","传动轴矩误差  /  mN·m",1000.,42.,82.))):
        x0=56+570*panel
        s.txt(x0,249,label,21,INK,weight=600)
        s.txt(x0+515,249,"越低越好",15,MUTED,"end")
        x=lambda j:x0+51+151*j
        y=lambda v:552-(v-bottom)*252/(top-bottom)
        ticks=(2.,3.,4.,5.) if panel==0 else (45,55,65,75)
        for tick in ticks:
            s.line(x0+27,y(tick),x0+406,y(tick),LIGHT)
            s.txt(x0+11,y(tick)+6,format(tick,"g"),15,TEXT,"end")
        for k,desc in enumerate(("原权重","短监督","长监督")):
            s.txt(x(k),592,desc,17,TEXT,"middle")
        for j,(model,color,desc) in enumerate(legend):
            values=[number("duration",column,model=model,version=version)*factor
                    for version in ("initial","short","long")]
            for q in (0,1):
                s.line(x(q),y(values[q]),x(q+1),y(values[q+1]),color,2.2)
            for q,val in enumerate(values):
                s.point(x(q),y(val),color,"solid" if j==0 else "box" if j==1 else "open",5)
            yend=y(values[2])
            loc=446+((2,0,1) if panel==0 else (0,2,1))[j]*34
            s.line(x(2)+8,yend,x0+436,loc-5,color,1.5)
            s.txt(x0+507,loc,word(values[2],3 if panel==0 else 2),17,color,"end",600)
            if model=="neural":
                for q in (0,1):
                    s.txt(x(q),y(values[q])-17,word(values[q],2),16,ORANGE,"middle")
    s.txt(42,625,"点位按原误差绘制。蓝绿两法在部分位置重叠，右侧数值保留差异。",16,MUTED)
    save(s,"training_horizon","两种补训各 16 轮、4,096 次更新。比较的是给定外环的自主预报，不能从这里直接推出实际控制器的性能。",
        "AS-R38T5    /    duration.csv    /    等时域后，保留普通递归作为主对照")


def roles():
    s=begin("09    C   三处切换","逐世界计算改变了哪一步的控制收益",
        "同一组机电估计，在生成、排序和负担筛选中分别换用单状态或六份解释。横轴为跟踪改善的变化量。",789,
        "六组同时区间。80 ms 名义等待下，逐解释生成在五组改善跟踪，而逐解释负担筛选六组跟踪均退步，排序接近零。")
    for j,(code,label,color) in enumerate((("generate","生成方向",GREEN),("rank","跟踪排序",BLUE),("screen","负担筛选",ORANGE))):
        x=54+175*j
        s.point(x,180,color,"box" if j==1 else "solid",5)
        s.txt(x+16,186,label,17,TEXT)
    s.txt(1150,186,"80 ms 等待，未加额外判别器    /    mrad",17,TEXT,"end")
    axis=lambda v:268+(v+.75)*795
    for v in (-.7,-.5,-.3,-.1,0,.1,.3):
        s.line(axis(v),251,axis(v),628,INK if v==0 else LIGHT,1.5 if v==0 else 1.)
        s.txt(axis(v),235,str(v).replace("-","−"),15,TEXT,"middle")
    groups=(("track","普通"),("heavy","重载"),("restart","重启多变"),
            ("future","未来变化"),("mix","混合外矩"),("moment","独立外矩"))
    for j,(code,label) in enumerate(groups):
        y=280+63*j
        s.txt(49,y+6,label,18,INK,weight=550)
        for i,(role,color)in enumerate((("generate",GREEN),("rank",BLUE),("screen",ORANGE))):
            row=table("factor_effects",group="role_"+code,effect=role,metric="gain_mrad",lag=4,guard=0)[0]
            l,x,u=[axis(float(row[k])) for k in ("low","benefit","high")]
            yy=y+(i-1)*14
            assert l>=228 and u<=1152
            s.line(l,yy,u,yy,color,2.)
            s.point(x,yy,color,"box" if i==1 else "solid",4)
    s.txt(265,671,"←  跟踪变差",17,ORANGE)
    s.txt(1100,671,"跟踪变好  →",17,GREEN,"end")
    save(s,"role_effect","点为保持其余两处等权时，改用六世界相对先平均状态的差。线为 630 项族校正区间，每组 512 父。",
       "AS-R38J17    /    factor_effects.csv    /    受损概率和条件风险另判")


def main():
    loop()
    arrival()
    force()
    risk_chart()
    program()
    workload()
    measurements()
    horizon()
    roles()
    info=dict(figures=OUTPUT,inputs=SOURCES,
           code={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in
                   (Path(__file__).resolve(),ROOT/"tools/r37/figures37.py")})
    (E/"figure_inputs.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("verified vector summaries",len(OUTPUT),len(SOURCES))


if __name__=="__main__":
    main()
