"""AS-P08G. Build a small self-contained, offline figure from simulated contrasts."""
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from p08_predict import checked, records, DATA, OUT
from p08_hidden_test import inputs
from p08_score import effects, rms


def examples():
    rows, _, _, match = inputs()
    q = checked(loadmat(DATA/"h_labels.mat")["q"], rows, "q")
    d = 1000*effects(q.astype(float))
    split = rms(d[:128]-d[128:])
    eligible = np.flatnonzero(match)
    ranked = eligible[np.argsort(split[eligible, 4], kind="stable")]
    summary = records(OUT/"p08_hidden_summary.csv")
    for k, rec in enumerate(summary):
        np.testing.assert_allclose(split[eligible, 2*k:2*k+2].mean(), float(rec["separation"]))
    sample = []
    for i in (ranked[len(ranked)//2], ranked[0], ranked[-1]):
        sample.append(dict(id=rows[i]["parent_id"]+" · "+rows[i]["member"],
                           peak=1000*float(rows[i]["pulse_rad"]),
                           a=d[i].round(5).tolist(), b=d[128+i].round(5).tolist(),
                           separation=split[i].tolist()))
    return dict(samples=sample, lower=[float(r["lower_matched"]) for r in summary])


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一段历史，换一个动作 · ActuatorScope</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f2;color:#142f38;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1100px;margin:auto;padding:34px 26px 48px}header{display:flex;justify-content:space-between;align-items:center;gap:12px;font-size:14px}
b{font-weight:650}header b{letter-spacing:.1em;color:#116a62}header span{color:#56696c}
h1{font-size:clamp(25px,4vw,38px);letter-spacing:-.025em;line-height:1.25;margin:24px 0 12px}p{margin:0 0 18px;color:#466068}
section{border:1px solid #d8e1da;background:white;border-radius:16px;padding:20px 24px}
nav,.row,.line,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:10px}nav{justify-content:space-between;border-bottom:1px solid #e5e8e6;padding-bottom:18px}
button,select{font:inherit;font-size:15px;cursor:pointer;background:white;color:#254750;border:1px solid #c4d3cf;padding:6px 13px;border-radius:8px}
button:hover{background:#e7f1ee}button[aria-pressed=true]{background:#163e45;color:white;border-color:#163e45}
select{max-width:100%}label{font-size:14px;color:#50656a}.legend{justify-content:space-between;margin:16px 0 6px;font-size:14px}
i{display:inline-block;width:26px;border-bottom:3px solid #007c76;vertical-align:middle;margin-right:6px}
.b{border-bottom:3px dashed #c45513}svg{display:block;width:100%;height:auto;overflow:visible}.fig{padding:2px}
.line{justify-content:space-between;padding:12px 2px 2px;font-variant-numeric:tabular-nums}
input[type=range]{accent-color:#17635f;width:100%;margin:0 0 12px;cursor:pointer}.metrics{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid #e5e8e6;gap:15px;padding-top:18px}
.metrics strong{display:block;font-size:clamp(19px,3vw,27px);font-variant-numeric:tabular-nums}.metrics small{color:#52666b;font-size:14px}
aside{font-size:15px;margin:16px 2px}footer{border-top:1px solid #d1dbd7;color:#566b70;padding-top:14px;font-size:13px}
@media(max-width:650px){main{padding:18px 13px}section{padding:14px}nav{align-items:start;flex-direction:column}.metrics{grid-template-columns:1fr;gap:7px}.metrics div{display:flex;justify-content:space-between;align-items:center}.line,.legend{font-size:13px}}
</style><main>
<header><b>ACTUATORSCOPE</b><span>单轴仿真　/　AS-P08H</span></header>
<h1>历史反馈完全相同，换个动作会怎样？</h1>
<p>两个模拟关节回传了逐值相同的 120 ms 历史，内部限幅不同。改变同一个修正脉冲，看未来 200 ms 内，输出轴相对原指令多走了多少。</p>
<section><nav><div class="row"><label for="sample">示例</label><select id="sample"></select></div>
<div class="row" id="level"><label>幅度</label><button>1 倍</button><button>3 倍</button><button>5 倍</button></div>
<div class="row" id="sign"><label>方向</label><button>正向</button><button>反向</button></div></nav>
<div class="legend"><div class="row"><span><i></i>限幅 2.835 N·m</span><span><i class="b"></i>限幅 2.268 N·m</span></div><span id="pulse"></span></div>
<div class="fig"><svg id="plot" viewBox="0 0 960 368" role="img" aria-label="两条动作响应差曲线和逐时刻绝对间距"></svg></div>
<div class="line" id="moment"></div><input id="time" aria-label="查看时刻，毫秒" type="range" min="1" max="200" value="50">
<div class="metrics" aria-live="polite">
<div><small>该例的曲线间距 RMS</small><strong id="dist"></strong></div>
<div><small>该例的单点误差下界</small><strong id="bound"></strong></div>
<div><small>匹配组的平均下界</small><strong id="group"></strong></div>
</div></section>
<aside><b>读图方法　</b>从小幅修正切换到大幅修正。两条曲线分开时，只根据相同历史输出一条预测曲线，无法同时贴合两种结果。对两种机制等权，平均误差至少为曲线间距的一半。额外的设备信息会改变这个下界。</aside>
<footer>曲线为模拟对象的响应差，未使用预测值。横轴是指令发出后的时间。脉冲分三段，各 17 ms，幅值系数为 0.5、1、0.5。每次切换会重设纵轴。示例按正向五倍时的间距排序，选第 33、1、64 项。匹配组包含 32 个独立父、64 对历史、正反共 128 个方向，随滑块变化的读数不参与重新评分。数据来自 P08H，不作硬件配置建议。</footer>
</main><script>
const data=__DATA__, $=id=>document.getElementById(id), labels=['中位附近','最小','最大'];
let level=2,sign=0;
data.samples.forEach((s,k)=>$('sample').add(new Option(labels[k]+' · '+s.id,k)));
const fmt=v=>v.toFixed(4)+' mrad';
function buttons(id,sel){[...$(id).querySelectorAll('button')].forEach((b,i)=>b.setAttribute('aria-pressed',i===sel))}
function draw(){
const s=data.samples[+$('sample').value],j=2*level+sign,a=s.a[j],b=s.b[j],t=+$('time').value;
buttons('level',level);buttons('sign',sign);
$('pulse').textContent='修正峰值 '+(sign?'−':'+')+(s.peak*(2*level+1)).toFixed(2)+' mrad';
$('dist').textContent=fmt(s.separation[j]);$('bound').textContent=fmt(s.separation[j]/2);$('group').textContent=fmt(data.lower[level]);
const min=Math.min(0,...a,...b),max=Math.max(0,...a,...b),pad=(max-min)*.09;
const gap=a.map((v,i)=>Math.abs(v-b[i])),peak=Math.max(...gap);
const X=i=>75+i*4.27,Y=v=>204-170*(v-min+pad)/(max-min+2*pad),D=v=>312-67*v/Math.max(.02,peak);
let plot='<g font-family="system-ui,Microsoft YaHei" font-size="16" fill="#4b676f"><text x="4" y="19">相对原案的角度变化 (mrad)</text>';
for(let i=0;i<=4;i++){const v=min+(max-min)*i/4,y=Y(v);
plot+='<path d="M75 '+y+'H929" stroke="#dfe7e5"/><text x="65" y="'+(y+6)+'" text-anchor="end">'+v.toFixed(1)+'</text>'}
for(const i of [0,50,100,150,200])plot+='<text text-anchor="middle" x="'+X(i)+'" y="336">'+i+'</text>';
plot+='<text text-anchor="middle" x="502" y="361">时间 (ms)</text><path d="M75 '+Y(0)+'H929" stroke="#89a39f"/>';
for(const [c,color,dash] of [[a,'#007c76','none'],[b,'#c45513','8 5']]){
const path=c.map((v,i)=>X(i+1)+','+Y(v)).join(' ');
plot+='<polyline points="'+path+'" stroke="'+color+'" stroke-width="3" fill="none" stroke-dasharray="'+dash+'"/><circle cx="'+X(t)+'" cy="'+Y(c[t-1])+'" r="5" fill="'+color+'" stroke="white"/>'}
plot+='<text x="4" y="231">两条曲线的绝对间距 (mrad)</text><text x="929" y="231" text-anchor="end">最大间距 '+peak.toFixed(4)+' mrad</text>';
plot+='<path d="M75 312H929M75 245H929" stroke="#dfe7e5"/><text x="65" y="251" text-anchor="end">'+Math.max(.02,peak).toFixed(2)+'</text><text x="65" y="316" text-anchor="end">0</text>';
plot+='<polygon points="75,312 '+gap.map((v,i)=>X(i+1)+','+D(v)).join(' ')+' 929,312" fill="#e5def8" stroke="#7551aa" stroke-width="2"/><circle cx="'+X(t)+'" cy="'+D(gap[t-1])+'" r="4" fill="#543384"/>';
$('plot').innerHTML=plot+'<path d="M'+X(t)+' 31V204M'+X(t)+' 245V313" stroke="#173d45" stroke-dasharray="3 3"/></g>';
$('moment').innerHTML='<b>'+t+' ms</b><span style="color:#007c76">高限幅　'+fmt(a[t-1])+'</span><span style="color:#ac4a11">低限幅　'+fmt(b[t-1])+'</span><span>瞬时间距　'+fmt(Math.abs(a[t-1]-b[t-1]))+'</span>'}
for(const id of ['level','sign'])[...$(id).querySelectorAll('button')].forEach((b,i)=>b.onclick=()=>{if(id==='level')level=i;else sign=i;draw()});
$('sample').onchange=draw;$('time').oninput=draw;draw();
</script></html>
"""

if __name__ == "__main__":
    page = PAGE.replace("__DATA__", json.dumps(examples(), separators=(",", ":"), ensure_ascii=False))
    path = Path(__file__).resolve().parents[1]/"docs/动作预测演示.html"
    path.write_bytes(page.encode())
    print(path.name, len(page.encode()))
