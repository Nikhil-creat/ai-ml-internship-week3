"""
Builds dashboard/index.html: the Churn Intelligence Console (simulator, model results, monitoring, API guide).
The simulator runs entirely in the browser using a compact Logistic Regression (9 inputs) whose maths is embedded as JSON.
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("customer_churn_cleaned.csv")
y = (df["Churn"] == "Yes").astype(int)
meta = json.load(open("models/model_metadata.json"))
cats = {"Contract": ["Month-to-month", "One year", "Two year"], "InternetService": ["DSL", "Fiber optic", "No"],
        "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]}
bins = ["TechSupport", "OnlineSecurity", "PaperlessBilling"]
nums = ["tenure", "MonthlyCharges"]

X = pd.DataFrame({"tenure": df.tenure, "MonthlyCharges": df.MonthlyCharges, "SeniorCitizen": df.SeniorCitizen})
for b in bins: X[b] = (df[b] == "Yes").astype(int)
for c, levels in cats.items():
    for lv in levels[1:]: X[f"{c}={lv}"] = (df[c] == lv).astype(int)
mu, sd = X[nums].mean(), X[nums].std(ddof=0)
Xs = X.copy(); Xs[nums] = (X[nums] - mu) / sd
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=42)
lr = LogisticRegression(max_iter=1000, C=1.0).fit(Xs.iloc[tr], y.iloc[tr])
auc = roc_auc_score(y.iloc[te], lr.predict_proba(Xs.iloc[te])[:, 1])
print("compact simulator model test ROC-AUC:", round(auc, 3))

model = {"intercept": float(lr.intercept_[0]), "coef": dict(zip(Xs.columns, map(float, lr.coef_[0]))),
         "mean": {c: float(Xs[c].mean()) for c in Xs.columns}, "mu": mu.to_dict(), "sd": sd.to_dict(),
         "cats": cats, "bins": bins, "auc": round(float(auc), 3), "base": round(float(y.mean()), 3),
         "high": meta["thresholds"]["high_risk"], "medium": meta["thresholds"]["medium_risk"], "q": meta["conformal"]["qhat"]}

html = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="Churn Intelligence Console: interactive churn risk simulator, model results, drift monitoring and API guide.">
<title>Churn Intelligence Console</title>
<style>
:root{color-scheme:dark;--bg:#0B1020;--p:#111832;--l:#1F2A4D;--t:#E5E7EB;--m:#94A3B8;--cy:#22D3EE;--mg:#F472B6;--li:#A3E635;--am:#FBBF24}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 12% -5%,#1a2658 0,var(--bg) 42%) fixed;color:var(--t);font:15px/1.55 system-ui,Segoe UI,Roboto,sans-serif;padding:max(14px,env(safe-area-inset-top)) 14px 40px}
.w{max-width:1040px;margin:auto}header{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:10px}
h1{font-size:20px;margin:0}h1 b{color:var(--cy)}.chip{font-size:11px;padding:3px 10px;border:1px solid var(--l);border-radius:99px;color:var(--m)}
nav{display:flex;gap:6px;overflow-x:auto;margin:10px 0 14px;padding-bottom:4px}nav button{flex:none;background:var(--p);color:var(--m);border:1px solid var(--l);border-radius:10px;padding:9px 16px;font:inherit;font-weight:600;cursor:pointer}
nav button.on{color:#0B1020;background:var(--cy);border-color:var(--cy)}h2{font-size:12px;letter-spacing:.09em;text-transform:uppercase;color:var(--cy);margin:0 0 10px}
.card{background:linear-gradient(160deg,var(--p),#0d1430);border:1px solid var(--l);border-radius:16px;padding:16px;margin-bottom:12px}.g2{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.res{position:sticky;top:0;z-index:5;display:flex;gap:14px;align-items:center;flex-wrap:wrap;backdrop-filter:blur(10px);background:rgba(11,16,32,.92);box-shadow:0 8px 24px rgba(0,0,0,.4)}
.big{font-size:44px;font-weight:800;line-height:1;min-width:92px}.pill{padding:3px 12px;border-radius:99px;font-weight:800;font-size:12px;letter-spacing:.05em}.meter{flex:1;min-width:150px}
.bar{height:12px;border-radius:6px;background:linear-gradient(90deg,#22D3EE,#FBBF24,#F472B6);position:relative;margin:8px 0 2px}.bar i{position:absolute;top:-5px;width:4px;height:22px;background:#fff;border-radius:2px;transition:left .3s}
small,.m{color:var(--m)}label{display:block;font-size:12px;color:var(--m);margin:14px 0 5px}label b{color:#fff}input[type=range]{width:100%;accent-color:#22D3EE;height:28px}
select{width:100%;background:var(--bg);color:var(--t);border:1px solid var(--l);border-radius:10px;padding:10px;font:inherit}
.sw{display:flex;justify-content:space-between;align-items:center;padding:9px 0;border-bottom:1px solid var(--l)}.sw input{appearance:none;width:44px;height:24px;border-radius:12px;background:var(--l);position:relative;cursor:pointer;transition:.2s}
.sw input:after{content:"";position:absolute;top:3px;left:3px;width:18px;height:18px;border-radius:50%;background:#fff;transition:.2s}.sw input:checked{background:var(--cy)}.sw input:checked:after{left:23px}
.pre{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:4px}.pre button{background:var(--bg);color:var(--t);border:1px solid var(--l);border-radius:99px;padding:6px 14px;font:inherit;font-size:13px;cursor:pointer}
.row{display:grid;grid-template-columns:120px 1fr 54px;gap:8px;align-items:center;margin:8px 0;font-size:12px}.tr{height:12px;background:var(--l);border-radius:6px;position:relative}.tr i{position:absolute;top:0;height:100%;border-radius:6px}.tr:after{content:"";position:absolute;left:50%;top:-2px;width:1px;height:16px;background:var(--m)}
.act{border-left:3px solid var(--cy);padding:6px 12px;background:rgba(34,211,238,.07);border-radius:0 10px 10px 0;margin-top:10px}
.k{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-bottom:12px}.k div{background:var(--p);border:1px solid var(--l);border-radius:14px;padding:12px}.k b{display:block;font-size:24px;color:var(--li)}.k small{font-size:12px}
img{width:100%;border-radius:12px;border:1px solid var(--l);background:var(--bg)}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:7px 6px;border-bottom:1px solid var(--l);text-align:left}th{color:var(--m)}
code,pre{background:#0a0f24;border:1px solid var(--l);border-radius:8px;font:12px/1.5 ui-monospace,Menlo,monospace}code{padding:1px 6px}pre{padding:12px;overflow-x:auto}a{color:var(--cy)}.v{display:none}.v.on{display:block}footer{color:var(--m);font-size:12px;margin-top:18px}
</style></head><body><div class="w">
<header><h1>Churn <b>Intelligence</b> Console</h1><span class="chip">v1.0.0 · synthetic data · educational demo</span></header>
<div class="m" style="font-size:13px">Week 3 · AI/ML Internship, Next Gen Software Hub · Nikhil Chary Sriramoju</div>
<nav id="tabs"><button class="on" data-tab="sim">Simulator</button><button data-tab="model">Model</button><button data-tab="mon">Monitoring</button><button data-tab="api">API</button></nav>

<section class="v on" id="v-sim">
<div class="card res"><div class="big" id="p">--</div><div><span class="pill" id="tier"></span><div class="m" id="conf" style="font-size:13px;margin-top:6px"></div></div>
<div class="meter"><div class="bar"><i id="needle"></i></div><small>0% to 100% · average customer <span id="base"></span></small></div></div>
<div class="g2"><div class="card"><h2>Customer profile</h2><div class="pre"><button data-pre="risk">High-risk</button><button data-pre="typ">Borderline</button><button data-pre="loyal">Loyal</button></div>
<label>Tenure: <b id="vt"></b> months</label><input id="tenure" type="range" min="0" max="72" value="12">
<label>Monthly charges: <b id="vm"></b></label><input id="MonthlyCharges" type="range" min="18" max="120" value="85">
<label>Contract</label><select id="Contract"></select><label>Internet service</label><select id="InternetService"></select><label>Payment method</label><select id="PaymentMethod"></select>
<div style="margin-top:10px"><div class="sw"><span>Has tech support</span><input type="checkbox" id="TechSupport"></div><div class="sw"><span>Has online security</span><input type="checkbox" id="OnlineSecurity"></div>
<div class="sw"><span>Paperless billing</span><input type="checkbox" id="PaperlessBilling" checked></div><div class="sw"><span>Senior citizen</span><input type="checkbox" id="SeniorCitizen"></div></div></div>
<div><div class="card"><h2>Why this prediction</h2><div id="drivers"></div><small>Pink raises risk, cyan lowers it, compared with an average customer. Computed from the model's own coefficients.</small>
<div class="act" id="act"></div><small>Suggested actions are hypotheses to test, not proven causes.</small></div>
<div class="card"><h2>About this simulator</h2><small>Compact logistic regression with 9 inputs (test ROC-AUC <b id="auc"></b>) running in your browser; nothing is sent anywhere. Confidence uses the full model's conformal cut-offs, so it is approximate here. The full calibrated pipeline sits behind the API.</small></div></div></div></section>

<section class="v" id="v-model"><div class="k"><div><b>0.79</b><small>ROC-AUC (95% CI 0.76 to 0.83)</small></div><div><b>78%</b><small>of churners caught</small></div><div><b>0.48</b><small>precision at that threshold</small></div><div><b>2.1x</b><small>lift in the top 20% of customers</small></div><div><b>0.167</b><small>Brier score (calibrated)</small></div><div><b>67%</b><small>decisive predictions, 83% accurate</small></div></div>
<div class="card"><h2>Model comparison (test set, 700 customers)</h2><table><tr><th>Model</th><th>Recall</th><th>Precision</th><th>F1</th><th>AUC</th></tr>
<tr><td>Logistic Regression (chosen)</td><td>0.76</td><td>0.49</td><td>0.60</td><td>0.792</td></tr><tr><td>Gradient Boosting</td><td>0.79</td><td>0.48</td><td>0.60</td><td>0.791</td></tr><tr><td>Voting Ensemble</td><td>0.73</td><td>0.54</td><td>0.62</td><td>0.791</td></tr><tr><td>Random Forest</td><td>0.74</td><td>0.51</td><td>0.60</td><td>0.788</td></tr><tr><td>Neural Network</td><td>0.48</td><td>0.59</td><td>0.53</td><td>0.771</td></tr></table>
<small>Threshold 0.5. The top models are statistically tied in cross-validation, so the simplest was chosen.</small></div>
<div class="g2"><img loading="lazy" alt="Cumulative gains and net benefit" src="../visualizations/08_gains_and_net_benefit.png"><img loading="lazy" alt="Conformal prediction" src="../visualizations/12_conformal_prediction.png"><img loading="lazy" alt="Cross-validation comparison" src="../visualizations/01_cv_model_comparison.png"><img loading="lazy" alt="Calibration" src="../visualizations/04_calibration.png"></div></section>

<section class="v" id="v-mon"><div class="card"><h2>Drift monitoring</h2><p>New data is compared with the training data, feature by feature, using the <b>Population Stability Index</b> (below 0.10 stable, 0.10 to 0.25 watch, above 0.25 alert) and the KS test. <code>python monitor.py --new batch.csv</code> exits with code 1 on any alert.</p>
<table><tr><th>Simulated scenario</th><th>Alerts</th><th>Warnings</th><th>Max PSI</th></tr><tr><td>No drift (test set)</td><td>0</td><td>0</td><td>0.02</td></tr><tr><td>Mild drift</td><td>1</td><td>3</td><td>0.79</td></tr><tr><td>Strong drift</td><td>6</td><td>0</td><td>3.15</td></tr></table><small>Scenarios are simulated to show the tool works; no real production drift was observed.</small></div>
<img loading="lazy" alt="PSI per feature" src="../visualizations/14_drift_monitoring.png"></section>

<section class="v" id="v-api"><div class="card"><h2>REST API</h2><table><tr><th>Endpoint</th><th>Purpose</th></tr><tr><td><code>GET /health</code></td><td>liveness and model checksum</td></tr><tr><td><code>GET /model-info</code></td><td>metrics, thresholds, input contract</td></tr><tr><td><code>POST /predict</code></td><td>probability, tier, confidence, reasons</td></tr><tr><td><code>POST /drift</code></td><td>drift report for a batch</td></tr><tr><td><code>GET /metrics</code></td><td>Prometheus-style counters</td></tr><tr><td><code>GET /openapi.json</code></td><td>API description</td></tr></table></div>
<div class="card"><h2>Example</h2><pre>curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $CHURN_API_KEY" \
  -d '{"tenure": 11, "Contract": "Month-to-month", ...}'</pre>
<p class="m" style="font-size:13px">Input is validated (HTTP 422 with details), the model file is checked against a SHA-256 checksum, and an optional API key protects <code>/predict</code> and <code>/drift</code>. Measured on a 1-CPU development sandbox: about 26 ms per single prediction with reasons (p50), about 3,800 customers per second in batch. 23 automated tests.</p>
<a href="https://github.com/Nikhil-creat/ai-ml-internship-week3">Source code, model card and tests on GitHub</a></div></section>

<footer>Educational demo on synthetic Telco-style data. Not a tool for decisions about individual customers. See the model card for limits.</footer></div>
<script>
const M=__MODEL__,$=id=>document.getElementById(id);
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>{document.querySelectorAll("[data-tab]").forEach(x=>x.classList.toggle("on",x===b));document.querySelectorAll(".v").forEach(v=>v.classList.toggle("on",v.id==="v-"+b.dataset.tab))});
for(const k in M.cats)$(k).innerHTML=M.cats[k].map(v=>`<option>${v}</option>`).join("");
const PRE={risk:{tenure:8,MonthlyCharges:95,Contract:"Month-to-month",InternetService:"Fiber optic",PaymentMethod:"Electronic check",TechSupport:0,OnlineSecurity:0,PaperlessBilling:1,SeniorCitizen:0},
 typ:{tenure:24,MonthlyCharges:70,Contract:"Month-to-month",InternetService:"DSL",PaymentMethod:"Bank transfer (automatic)",TechSupport:0,OnlineSecurity:1,PaperlessBilling:1,SeniorCitizen:0},
 loyal:{tenure:60,MonthlyCharges:45,Contract:"Two year",InternetService:"DSL",PaymentMethod:"Credit card (automatic)",TechSupport:1,OnlineSecurity:1,PaperlessBilling:0,SeniorCitizen:0}};
const ACT={Contract:"offer an incentive to move to a longer contract",tenure:"start an onboarding and check-in programme",PaymentMethod:"encourage automatic payment",InternetService:"review fiber service quality and price",MonthlyCharges:"review the plan price or offer a bundle",TechSupport:"offer a free tech-support trial",OnlineSecurity:"bundle online security",PaperlessBilling:"review billing communication",SeniorCitizen:"offer a dedicated support line"};
function setPre(n){const p=PRE[n];for(const k in p){const e=$(k);if(e.type==="checkbox")e.checked=!!p[k];else e.value=p[k]}draw()}
document.querySelectorAll("[data-pre]").forEach(b=>b.onclick=()=>setPre(b.dataset.pre));
function vec(){const x={tenure:(+$("tenure").value-M.mu.tenure)/M.sd.tenure,MonthlyCharges:(+$("MonthlyCharges").value-M.mu.MonthlyCharges)/M.sd.MonthlyCharges,SeniorCitizen:+$("SeniorCitizen").checked};
 M.bins.forEach(b=>x[b]=+$(b).checked);for(const c in M.cats)M.cats[c].slice(1).forEach(l=>x[c+"="+l]=+($(c).value==l));return x}
const grp=k=>k.includes("=")?k.split("=")[0]:k;
function draw(){$("vt").textContent=$("tenure").value;$("vm").textContent="$"+$("MonthlyCharges").value;
 const x=vec();let z=M.intercept;const g={};for(const k in x){z+=M.coef[k]*x[k];g[grp(k)]=(g[grp(k)]||0)+M.coef[k]*(x[k]-M.mean[k])}
 const p=1/(1+Math.exp(-z));$("p").textContent=(p*100).toFixed(0)+"%";$("needle").style.left=`calc(${p*100}% - 2px)`;
 const t=p>=M.high?["HIGH RISK","#F472B6"]:p>=M.medium?["MEDIUM RISK","#FBBF24"]:["LOW RISK","#22D3EE"];const e=$("tier");e.textContent=t[0];e.style.background=t[1];e.style.color="#0B1020";
 $("conf").textContent=p>M.q?"Confident: likely to churn":p<1-M.q?"Confident: likely to stay":"Uncertain: review manually";
 const arr=Object.entries(g).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,6),mx=Math.max(...arr.map(a=>Math.abs(a[1])),.1);
 $("drivers").innerHTML=arr.map(([k,v])=>`<div class="row"><span>${k}</span><div class="tr"><i style="${v>0?"left:50%;background:#F472B6":"right:50%;background:#22D3EE"};width:${Math.abs(v)/mx*50}%"></i></div><b>${v>0?"+":""}${v.toFixed(2)}</b></div>`).join("");
 const up=arr.find(a=>a[1]>0.15);$("act").innerHTML=p<M.medium?"<b>Suggested action:</b> no action needed, keep monitoring.":`<b>Suggested action:</b> ${up?ACT[up[0]]:"review the account manually"} (main driver: ${up?up[0]:"none"}).`}
document.querySelectorAll("input,select").forEach(e=>e.oninput=draw);$("base").textContent=(M.base*100).toFixed(0)+"%";$("auc").textContent=M.auc;setPre("risk");
</script></body></html>"""
html = html.replace("__MODEL__", json.dumps(model, separators=(",", ":")))
open("dashboard/index.html", "w").write(html)
open("index.html", "w").write('<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=dashboard/"><title>Churn Intelligence Console</title></head><body><a href="dashboard/">Open the Churn Intelligence Console</a></body></html>')
print("console size KB:", round(len(html) / 1024, 1))
