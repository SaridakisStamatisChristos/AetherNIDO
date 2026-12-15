"""Local-only experimental workstation. No arbitrary code or remote execution."""
import argparse
from dataclasses import replace
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import secrets
from threading import Lock,Thread
from urllib.parse import urlparse
import numpy as np
from .core import Config,optimize
from .bayesian import BayesianConfig,bayesian_optimize
from .portfolio import PortfolioConfig,optimize_portfolio
from .hybrid import auto_optimize
from .designer import problem_from_spec
from .registry import ExperimentRegistry
from .problems import zdt1,zdt2,dtlz2,shifted_sphere,truss_toy
from .engineering import rc_lowpass,cantilever

FACTORIES={"zdt1":zdt1,"zdt2":zdt2,"dtlz2":dtlz2,"sphere":shifted_sphere,
           "truss":truss_toy,"rc":rc_lowpass,"cantilever":cantilever}
ALGORITHMS=("auto","nsga2","nsga2-fast","nsga3","de","moead","surrogate","random","bayesian","portfolio")

def validate(settings):
    if not isinstance(settings,dict) or set(settings)-{"problem","algorithm","dim","population","generations","seed","spec"} or not {"problem","algorithm","dim","population","generations","seed"}<=set(settings):
        raise ValueError("invalid settings")
    if settings["problem"] not in (*FACTORIES,"custom") or settings["algorithm"] not in ALGORITHMS:
        raise ValueError("unknown problem or optimizer")
    if settings["problem"]=="custom":problem_from_spec(settings.get("spec"))
    elif "spec" in settings:raise ValueError("spec is only allowed for a custom problem")
    for k,a,b in [("dim",3,24),("population",4,128),("generations",0,200),("seed",0,2**32-1)]:
        if type(settings[k]) is not int or not a<=settings[k]<=b:raise ValueError("invalid "+k)
    budget=settings["population"]*(1+settings["generations"])
    if budget>10000 or (settings["algorithm"]=="bayesian" and budget>256):raise ValueError("evaluation limit")
    return budget

class Workstation:
    def __init__(self,registry=None):
        self.lock=Lock();self.registry=registry;self.runs=registry.load() if registry else {}
        for row in self.runs.values():
            if row["state"]=="running":row.update(state="interrupted",error="previous workstation exited")
        self._persist()
    def _persist(self):
        if self.registry:self.registry.save(self.runs)
    def submit(self,settings):
        budget=validate(settings)
        with self.lock:
            if any(r["state"]=="running" for r in self.runs.values()):
                raise ValueError("one active run allowed")
            while len(self.runs)>=12:self.runs.pop(next(iter(self.runs)))
            key=secrets.token_hex(8)
            self.runs[key]=dict(state="running",settings=settings.copy(),evaluations=0,budget=budget,trace=[])
            self._persist()
        Thread(target=self._run,args=(key,settings.copy(),budget),daemon=True).start()
        return key
    def _run(self,key,s,budget):
        try:
            p=problem_from_spec(s["spec"]) if s["problem"]=="custom" else FACTORIES[s["problem"]]() if s["problem"] in ("rc","cantilever") else FACTORIES[s["problem"]](s["dim"])
            def observer(row):
                with self.lock:self.runs[key]["trace"].append(row)
            def update():
                with self.lock:self.runs[key]["evaluations"]+=1
            if p.joint is None:
                original=p.objective
                def objective(x):
                    y=original(x);update();return y
                p=replace(p,objective=objective)
            else:
                original=p.joint
                def joint(x):
                    y=original(x);update();return y
                p=replace(p,joint=joint)
            if s["algorithm"]=="auto":
                a,meta=auto_optimize(p,budget=budget,seed=s["seed"],observer=observer)
                history=meta.get("history",[])
            elif s["algorithm"]=="portfolio":
                pr=optimize_portfolio(p,PortfolioConfig(budget=budget,population=s["population"],seed=s["seed"],arms=("nsga2-fast","de","random","bayes")),observer=observer)
                a=pr.result;history=pr.history
            elif s["algorithm"]=="bayesian":
                # A fixed, deliberately broad reference for the built-in ZDT tests;
                # use scalarized EI elsewhere, not arbitrary inferred HV references.
                mode="auto" if s["problem"] in ("zdt1","zdt2","dtlz2") else "parego"
                ref=[1.1,10.1] if s["problem"] in ("zdt1","zdt2") else None
                a=bayesian_optimize(p,BayesianConfig(budget=budget,initial=min(12,budget),pool=128,seed=s["seed"],acquisition=mode),reference=ref,observer=observer)
                history=[]
            else:
                a=optimize(p,Config(population=s["population"],generations=s["generations"],seed=s["seed"],
                                    algorithm=s["algorithm"],archive=True),observer=observer)
                history=[]
            out=dict(x=a.x.tolist(),f=a.f.tolist(),violation=a.violation.tolist(),history=history)
            with self.lock:
                self.runs[key].update(state="completed",result=out)
                self._persist()
        except Exception as exc:
            with self.lock:
                self.runs[key].update(state="failed",error=str(exc))
                self._persist()
    def snapshot(self):
        with self.lock:return json.loads(json.dumps(self.runs,allow_nan=False))

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AetherNIDO Workstation</title>
<style>body{font:16px system-ui;max-width:1060px;margin:auto;padding:24px;color:#17233b;background:#f4f6fa}h1{margin-bottom:4px}small{color:#59677c}section{background:white;border:1px solid #dce3ed;border-radius:12px;padding:20px;margin:18px 0}form{display:flex;flex-wrap:wrap;gap:12px;align-items:end}label{display:grid;gap:5px;font-size:13px;font-weight:600}select,input,button{padding:9px;border:1px solid #b8c5d6;border-radius:6px;background:white}input{width:85px}button{background:#194f87;color:white;cursor:pointer}canvas{width:100%;height:auto;border:1px solid #e0e5ed;background:white}pre{white-space:pre-wrap;overflow:auto;max-height:300px}progress{width:100%}td,th{text-align:left;padding:7px;border-bottom:1px solid #eee}table{width:100%;border-collapse:collapse}</style>
<h1>AetherNIDO</h1><small>Local scientific inverse-design workstation · trusted built-in problems · first two objective projection</small>
<section><form id="form"><label>Problem<select name="problem">PROBLEM_OPTIONS</select></label><label>Algorithm<select name="algorithm">ALGORITHM_OPTIONS</select></label><label>Dimension<input name="dim" type="number" value="4" min="3" max="24"></label><label>Population<input name="population" type="number" value="20" min="4" max="128"></label><label>Generations<input name="generations" type="number" value="20" min="0" max="200"></label><label>Seed<input name="seed" type="number" value="42" min="0"></label><button>Run optimization</button></form><details><summary>Custom mathematical design</summary><p>Select custom in the problem menu and edit the JSON specification. Expressions use only numeric variables and approved mathematical operators/functions.</p><textarea id="spec" rows="9" style="width:100%;font:13px monospace">{"name":"custom-tradeoff","variables":[{"name":"x","lower":0,"upper":1}],"objectives":["x*x","(1-x)**2"],"constraints":[]}</textarea></details><p id="status"></p><progress id="progress" max="1" value="0"></progress></section>
<section><h2>Experiment comparison</h2><table><thead><tr><th>Experiment</th><th>Algorithm</th><th>Status</th><th>Evaluations</th><th>Feasible points</th></tr></thead><tbody id="rows"></tbody></table></section>
<section><h2>Live convergence</h2><canvas id="convergence" width="900" height="250"></canvas><p><small>First objective best value, or portfolio coverage score when using a hybrid operator portfolio.</small></p></section><section><h2>Pareto front</h2><label>Experiment<select id="pick"></select></label><canvas id="chart" width="900" height="420"></canvas><p><button id="export" type="button">Export selected experiment JSON</button></p><pre id="details"></pre></section>
<script>
const token="TOKEN";let runs={},selected="";
const $=id=>document.getElementById(id);
$("form").onsubmit=async e=>{e.preventDefault();const s=Object.fromEntries(new FormData(e.target));for(const k of ["dim","population","generations","seed"])s[k]=Number(s[k]);try{if(s.problem==="custom")s.spec=JSON.parse($("spec").value);const r=await fetch("/run",{method:"POST",headers:{"Content-Type":"application/json","X-NIDO-Token":token},body:JSON.stringify(s)});const d=await r.json();if(!r.ok)throw Error(d.error);selected=d.id;await poll()}catch(err){$("status").textContent=err.message}};
$("pick").onchange=()=>{selected=$("pick").value;draw()};
$("export").onclick=()=>{if(!runs[selected])return;const u=URL.createObjectURL(new Blob([JSON.stringify(runs[selected],null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=u;a.download="nido-"+selected+".json";a.click();URL.revokeObjectURL(u)};
async function poll(){try{const r=await fetch("/runs");runs=await r.json();if(!runs[selected])selected=Object.keys(runs).at(-1)||"";$("rows").replaceChildren();$("pick").replaceChildren();for(const [id,v] of Object.entries(runs)){let tr=document.createElement("tr");for(const a of [v.settings.problem,v.settings.algorithm,v.state,v.evaluations+"/"+v.budget,v.result?v.result.violation.filter(x=>x===0).length:"—"]){let td=document.createElement("td");td.textContent=a;tr.append(td)}$("rows").append(tr);let op=document.createElement("option");op.value=id;op.textContent=v.settings.problem+" / "+v.settings.algorithm+" / "+id.slice(0,6);$("pick").append(op)}$("pick").value=selected;draw()}catch(e){$("status").textContent=e.message}}
function convergence(v){const c=$("convergence"),ctx=c.getContext("2d");ctx.clearRect(0,0,c.width,c.height);const p=(v?.trace||[]).map(r=>[r.evaluations,r.best_objectives?.[0]??r.score]).filter(r=>Number.isFinite(r[1]));if(!p.length)return;let lo=Math.min(...p.map(r=>r[1])),hi=Math.max(...p.map(r=>r[1]));if(lo===hi)hi=lo+1;ctx.strokeStyle="#aab4c3";ctx.strokeRect(70,20,800,195);ctx.fillStyle="#22334d";ctx.font="14px system-ui";ctx.fillText(hi.toPrecision(4),4,30);ctx.fillText(lo.toPrecision(4),4,215);ctx.fillText("Evaluations",425,242);ctx.strokeStyle="#194f87";ctx.beginPath();for(let i=0;i<p.length;i++){const x=70+800*p[i][0]/v.budget,y=215-195*(p[i][1]-lo)/(hi-lo);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)}ctx.stroke()}
function draw(){const v=runs[selected];convergence(v);const c=$("chart"),ctx=c.getContext("2d");ctx.clearRect(0,0,c.width,c.height);if(!v)return;$("status").textContent=v.error||v.state;$("progress").value=v.evaluations/v.budget;$("details").textContent=v.result?JSON.stringify({settings:v.settings,points:v.result.f.length,history:v.result.history},null,2):"";if(!v.result)return;const p=v.result.f,cv=v.result.violation;if(!p.length)return;const xs=p.map(a=>a[0]),ys=p.map(a=>a[1]);let xl=Math.min(...xs),xh=Math.max(...xs),yl=Math.min(...ys),yh=Math.max(...ys);if(xl===xh)xh=xl+1;if(yl===yh)yh=yl+1;ctx.strokeStyle="#aab4c3";ctx.strokeRect(70,20,800,345);ctx.fillStyle="#22334d";ctx.font="14px system-ui";ctx.fillText("Objective 1",430,405);ctx.fillText("Objective 2",5,15);ctx.fillText(xl.toPrecision(4),70,385);ctx.fillText(xh.toPrecision(4),815,385);ctx.fillText(yl.toPrecision(4),4,365);ctx.fillText(yh.toPrecision(4),4,35);for(let i=0;i<p.length;i++){ctx.beginPath();ctx.fillStyle=cv[i]===0?"#1269a0":"#c15b38";ctx.arc(70+800*(xs[i]-xl)/(xh-xl),365-345*(ys[i]-yl)/(yh-yl),3.5,0,2*Math.PI);ctx.fill()}}
poll();setInterval(poll,700);
</script></html>"""

def serve(port=8765,registry_path=None):
    ws=Workstation(ExperimentRegistry(registry_path) if registry_path else None);token=secrets.token_hex(24)
    def options(vals):return "".join(f"<option>{v}</option>" for v in vals)
    html=PAGE.replace("PROBLEM_OPTIONS",options((*FACTORIES,"custom"))).replace("ALGORITHM_OPTIONS",options(ALGORITHMS)).replace("TOKEN",token).encode()
    class Handler(BaseHTTPRequestHandler):
        def allowed_host(self):
            return self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}"
        def send(self,status,data,mime):
            self.send_response(status);self.send_header("Content-Type",mime);self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers();self.wfile.write(data)
        def json(self,status,d):self.send(status,json.dumps(d,allow_nan=False).encode(),"application/json")
        def do_GET(self):
            if not self.allowed_host():return self.json(403,{"error":"local host required"})
            if self.path=="/":self.send(200,html,"text/html; charset=utf-8")
            elif self.path=="/runs":self.json(200,ws.snapshot())
            else:self.json(404,{"error":"not found"})
        def do_POST(self):
            if not self.allowed_host() or self.headers.get("X-NIDO-Token")!=token or self.headers.get("Origin") not in (None,f"http://127.0.0.1:{self.server.server_port}"):
                return self.json(403,{"error":"local session required"})
            if self.path!="/run":return self.json(404,{"error":"not found"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=4096:raise ValueError("invalid request size")
                self.json(202,{"id":ws.submit(json.loads(self.rfile.read(n)))})
            except (ValueError,TypeError) as e:self.json(400,{"error":str(e)})
    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        print(f"AetherNIDO: http://127.0.0.1:{server.server_port}",flush=True)
        server.serve_forever()

def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8765);p.add_argument("--registry",default="runs/workstation.json")
    args=p.parse_args();serve(args.port,args.registry)

if __name__=="__main__":main()
