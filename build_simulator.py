"""
Builds dashboard/index.html: an interactive churn-risk simulator that runs entirely in the browser.
It uses a compact Logistic Regression (9 inputs) so the exact maths can be embedded as JSON and explained per input.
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
         "high": meta["thresholds"]["high_risk"], "medium": meta["thresholds"]["medium_risk"]}

html = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Churn Risk Simulator</title>
<style>
:root{--bg:#0B1020;--panel:#111832;--line:#1F2A4D;--text:#E5E7EB;--mute:#94A3B8;--cy:#22D3EE;--mg:#F472B6;--lime:#A3E635;--am:#FBBF24}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#16204a 0,var(--bg) 45%);color:var(--text);font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif;padding:16px;max-width:1050px;margin:auto}
h1{font-size:22px;margin:4px 0}h1 span{color:var(--cy)}h2{font-size:13px;margin:0 0 10px;color:var(--cy);text-transform:uppercase;letter-spacing:.08em}.sub{color:var(--mute);margin-bottom:14px}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}.card{background:linear-gradient(160deg,var(--panel),#0e1530);border:1px solid var(--line);border-radius:14px;padding:16px}
label{display:block;font-size:12px;color:var(--mute);margin:12px 0 4px}label b{color:#fff}input[type=range]{width:100%;accent-color:#22D3EE}
select{width:100%;background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px}.chk{display:flex;gap:8px;align-items:center;margin-top:10px;color:var(--text)}
.big{font-size:52px;font-weight:800;line-height:1}.tier{display:inline-block;padding:3px 12px;border-radius:99px;font-weight:700;margin-left:8px;font-size:13px}
.meter{height:16px;border-radius:8px;background:linear-gradient(90deg,#22D3EE,#FBBF24,#F472B6);position:relative;margin:14px 0 4px}.meter i{position:absolute;top:-5px;width:4px;height:26px;background:#fff;border-radius:2px;transition:left .3s}
.row{display:grid;grid-template-columns:130px 1fr 62px;gap:8px;align-items:center;margin:6px 0;font-size:12px}.bar{height:12px;background:var(--line);border-radius:6px;position:relative}.bar i{position:absolute;top:0;height:100%;border-radius:6px}
.bar:after{content:"";position:absolute;left:50%;top:-2px;width:1px;height:16px;background:var(--mute)}small{color:var(--mute)}
</style></head><body>
<h1>Customer Churn <span>Risk Simulator</span></h1>
<div class="sub">Week 3 · ML Model Development · AI/ML Internship, Next Gen Software Hub · Nikhil Chary Sriramoju</div>
<div class="grid">
<div class="card"><h2>Customer profile</h2>
<label>Tenure: <b id="vt"></b> months</label><input id="tenure" type="range" min="0" max="72" value="12">
<label>Monthly charges: <b id="vm"></b></label><input id="MonthlyCharges" type="range" min="18" max="120" value="85">
<label>Contract</label><select id="Contract"></select><label>Internet service</label><select id="InternetService"></select>
<label>Payment method</label><select id="PaymentMethod"></select>
<div class="chk"><input type="checkbox" id="TechSupport"><span>Has tech support</span></div><div class="chk"><input type="checkbox" id="OnlineSecurity"><span>Has online security</span></div>
<div class="chk"><input type="checkbox" id="PaperlessBilling" checked><span>Paperless billing</span></div><div class="chk"><input type="checkbox" id="SeniorCitizen"><span>Senior citizen</span></div></div>
<div class="card"><h2>Predicted churn risk</h2><div><span class="big" id="p"></span><span class="tier" id="tier"></span></div>
<div class="meter"><i id="needle"></i></div><small>0% to 100% · average customer: <span id="base"></span></small>
<h2 style="margin-top:18px">What drives this prediction (vs an average customer)</h2><div id="drivers"></div>
<small>Pink pushes risk up, cyan pulls it down. Computed from the model's own coefficients, in your browser.</small></div></div>
<p><small>Compact Logistic Regression with 9 inputs, test ROC-AUC <b id="auc"></b>, trained on synthetic Telco-style data. It is an educational demo of the Week 3 model, not a production decision tool. The full calibrated pipeline is in <code>models/</code> and used by <code>predict.py</code>.</small></p>
<script>
const M=__MODEL__;const $=id=>document.getElementById(id);
for(const k in M.cats)$(k).innerHTML=M.cats[k].map(v=>`<option>${v}</option>`).join("");
$("Contract").value="Month-to-month";$("InternetService").value="Fiber optic";$("PaymentMethod").value="Electronic check";
function vec(){const x={tenure:(+$("tenure").value-M.mu.tenure)/M.sd.tenure,MonthlyCharges:(+$("MonthlyCharges").value-M.mu.MonthlyCharges)/M.sd.MonthlyCharges,SeniorCitizen:+$("SeniorCitizen").checked};
 M.bins.forEach(b=>x[b]=+$(b).checked);for(const c in M.cats)M.cats[c].slice(1).forEach(l=>x[c+"="+l]=+($(c).value==l));return x}
function groupOf(k){return k.includes("=")?k.split("=")[0]:k}
function draw(){$("vt").textContent=$("tenure").value;$("vm").textContent="$"+$("MonthlyCharges").value;
 const x=vec();let z=M.intercept;const g={};for(const k in x){z+=M.coef[k]*x[k];g[groupOf(k)]=(g[groupOf(k)]||0)+M.coef[k]*(x[k]-M.mean[k])}
 const p=1/(1+Math.exp(-z));$("p").textContent=(p*100).toFixed(0)+"%";$("needle").style.left=`calc(${p*100}% - 2px)`;
 const t=p>=M.high?["HIGH","#F472B6"]:p>=M.medium?["MEDIUM","#FBBF24"]:["LOW","#22D3EE"];const e=$("tier");e.textContent=t[0];e.style.background=t[1];e.style.color="#0B1020";
 const arr=Object.entries(g).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,6),mx=Math.max(...arr.map(a=>Math.abs(a[1])),.1);
 $("drivers").innerHTML=arr.map(([k,v])=>`<div class="row"><span>${k}</span><div class="bar"><i style="${v>0?"left:50%;background:#F472B6":"right:50%;background:#22D3EE"};width:${Math.abs(v)/mx*50}%"></i></div><b>${v>0?"+":""}${v.toFixed(2)}</b></div>`).join("")}
document.querySelectorAll("input,select").forEach(e=>e.oninput=draw);$("base").textContent=(M.base*100).toFixed(0)+"%";$("auc").textContent=M.auc;draw();
</script></body></html>"""
html = html.replace("__MODEL__", json.dumps(model, separators=(",", ":")))
open("dashboard/index.html", "w").write(html)
open("index.html", "w").write('<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=dashboard/"><title>Churn Risk Simulator</title></head><body><a href="dashboard/">Open the churn risk simulator</a></body></html>')
print("simulator size KB:", round(len(html) / 1024, 1))
