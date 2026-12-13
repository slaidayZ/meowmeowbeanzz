"""All 120,000 outlet x SKU pairs in one local HTML file: category, prediction, status, plan action.

  python team/a/visualization/build_pairs.py --data data

Reads data/, team/a/review/all_pairs_pred.csv (written by solution.py) and team/a/submission/{plan,pair_risk}.csv.
Writes team/a/review/pairs_120k.html (git-ignored: it contains outlet and SKU ids). Strings are dictionary-encoded
to keep the file small; the page filters by rep, SKU, category, status and action, and searches every column.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(__file__).resolve().parents[1]
ROOT = A.parents[1]
STR = {"outlet_id": str, "sku_id": str, "rep_id": str}
FIN = {"blend": "Смесь 1+2", "capacity_share": "Ёмкость × доля", "blend_fm_hist": "Смесь + FM по истории",
       "blend_hier": "Смесь + иерархия"}


def pairs_html(data: Path, review: Path, sub: Path) -> str:
    o = pd.read_csv(data / "outlets.csv", dtype=STR)
    s = pd.read_csv(data / "skus.csv", dtype=STR)
    reps = pd.read_csv(data / "reps.csv", dtype=STR)
    test = pd.read_csv(data / "test_pairs.csv", dtype=STR)
    val = pd.read_csv(data / "val_pairs.csv", dtype=STR)
    ship = pd.read_csv(data / "shipments.csv", dtype=STR, usecols=["outlet_id", "sku_id"]).drop_duplicates()
    base = o[["outlet_id", "type", "rep_id", "district"]].merge(s[["sku_id", "name", "group", "min_pack", "price_kzt"]], how="cross")
    base = base.sort_values(["rep_id", "outlet_id", "sku_id"]).reset_index(drop=True)
    k = lambda x: x["outlet_id"] + "|" + x["sku_id"]  # noqa: E731
    key = k(base)
    base["статус"] = np.select([key.isin(set(k(test))), key.isin(set(k(val))), key.isin(set(k(ship)))],
                               ["test (прогноз в forecast.csv)", "val (ответ известен)", "есть в истории"], "нет в истории")
    # one set of model-dependent columns per finalist (finalists.py), or just the main run
    sources = {lab: review / "finalists" / m for m, lab in FIN.items() if (review / "finalists" / m / "all_pairs_pred.csv").exists()}
    if not sources:
        sources = {"Смесь 1+2": None}
    shared = ["rep_id", "outlet_id", "type", "district", "sku_id", "name", "group", "статус"]
    mcols = ["category", "pred", "2 мес. vs min_pack", "выручка ₸/мес", "риск партии", "action", "reason"]
    num = {"pred", "2 мес. vs min_pack", "выручка ₸/мес", "риск партии"}
    dicts, enc = {}, {}
    for c in shared:
        codes, uniq = pd.factorize(base[c].astype(str))
        dicts[c], enc[c] = list(uniq), codes.tolist()
    models, summary_by = {}, {}
    for lab, d_ in sources.items():
        pp = review / "all_pairs_pred.csv" if d_ is None else d_ / "all_pairs_pred.csv"
        sp = sub if d_ is None else d_
        d = base[["outlet_id", "sku_id", "min_pack", "price_kzt", "name"]].merge(pd.read_csv(pp, dtype=STR), on=["outlet_id", "sku_id"], how="left")
        plan = pd.read_csv(sp / "plan.csv", dtype=STR)[["outlet_id", "sku_id", "action", "reason"]]
        risk = pd.read_csv(sp / "pair_risk.csv", dtype=STR)[["outlet_id", "sku_id", "risk_min_pack", "action"]].rename(columns={"action": "risk_action"})
        d = d.merge(plan, on=["outlet_id", "sku_id"], how="left").merge(risk, on=["outlet_id", "sku_id"], how="left")
        assert len(d) == len(base)
        d["action"] = d["action"].fillna(pd.Series(np.where(d["risk_action"] == "reserve", "reserve", "—"), index=d.index))
        d["reason"] = d["reason"].fillna("")
        d["pred"] = d["pred"].astype(float).round(2)
        d["2 мес. vs min_pack"] = (2 * d["pred"] / d["min_pack"].astype(float)).round(2)
        d["выручка ₸/мес"] = (d["pred"] * d["price_kzt"].astype(float)).round(0)
        d["риск партии"] = pd.to_numeric(d["risk_min_pack"]).round(3)
        m = {}
        for c in mcols:
            if c in num:
                m[c] = [None if pd.isna(x) else float(x) for x in d[c]]
            else:
                codes, uniq = pd.factorize(d[c].astype(str))
                m[c] = {"dict": list(uniq), "codes": codes.tolist()}
        models[lab] = m
        sm = d.groupby(["sku_id", "name", "category"])["pred"].agg(["size", "median", "min", "max"]).reset_index()
        summary_by[lab] = sm.round(2).astype(object).to_numpy().tolist()
    cols = shared + mcols
    rep_names = {r.rep_id: r.rep_name for r in reps.itertuples()}
    payload = {"cols": cols, "shared": shared, "num": sorted(num), "dicts": dicts, "data": enc, "n": len(base),
               "reps": rep_names, "models": models,
               "summary": {"cols": ["sku_id", "товар", "категория", "точек", "медиана прогноза", "мин", "макс"], "rows": summary_by}}
    return PAGE.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def build(data: Path, review: Path, sub: Path, out: Path) -> None:
    out.write_text(pairs_html(data, review, sub), encoding="utf-8")
    print(f"written {out} ({out.stat().st_size / 1e6:.1f} MB)")


PAGE = r"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><title>Команда А · все 120 000 пар</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2430;--muted:#66707d;--line:#e3e6ea;--acc:#2f6f8f;--good:#3a8f5c;--bad:#c0504d;--mid:#d9a33a}
body{margin:0;font:14px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}header{padding:16px 24px;background:#fff;border-bottom:1px solid var(--line)}
h1{font-size:20px;margin:0 0 4px}main{padding:16px 24px}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:14px}
.tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px}.muted{color:var(--muted)}select,input{font:inherit;padding:4px 6px}
.wrap{overflow:auto;max-height:70vh}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left;white-space:nowrap}
th{position:sticky;top:0;background:#fafbfc;cursor:pointer}td.n{text-align:right;font-variant-numeric:tabular-nums}
.pill{padding:1px 8px;border-radius:10px;color:#fff;font-size:12px}.new{background:var(--good)}.do_not_sell{background:var(--bad)}.current{background:var(--acc)}.reserve{background:#999}
.kpis{display:flex;gap:12px;flex-wrap:wrap}.kpi{background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 12px}.kpi b{display:block;font-size:18px}
</style></head><body><header><h1>Все 120 000 пар «точка × товар»</h1><div class="muted">Категория (как в categories.csv), прогноз шт./мес. после постановки, статус пары и действие в plan.csv. Локальный файл: содержит идентификаторы, в git не попадает.</div></header>
<main><div class="card"><div class="tools"><label><b>Модель</b> <select id="fModel"></select></label>
<label>ТП <select id="fRep"></select></label><label>Товар <select id="fSku"></select></label><label>Категория <select id="fCat"></select></label>
<label>Статус <select id="fSt"></select></label><label>Действие <select id="fAct"></select></label><input id="q" placeholder="Поиск по всем столбцам…" size="30"><span id="cnt" class="muted"></span></div>
<div class="kpis" id="kpis"></div></div>
<div class="card"><div class="wrap" id="tab"></div><div class="muted">Показаны первые 1 000 строк выборки; сортировка — клик по заголовку.</div></div>
<div class="card"><h2>Категории по товарам: сколько точек и какой прогноз</h2><input id="q2" placeholder="Поиск…" size="30"><div class="wrap" id="sum"></div></div></main>
<script>
const D=__DATA__;const C=D.cols,N=new Set(D.num),n=D.n,SH=new Set(D.shared);const ML=Object.keys(D.models);
let pre=null;try{pre=localStorage.getItem("teamA_model")}catch(e){}const M0=ML.includes(pre)?pre:ML[0];
let MD=D.models[M0];{const el=document.getElementById("fModel");el.innerHTML=ML.map(m=>`<option${m===M0?" selected":""}>${m}</option>`).join("");el.onchange=()=>{MD=D.models[el.value];draw();drawSum()}}
const val=(c,i)=>SH.has(c)?D.dicts[c][D.data[c][i]]:N.has(c)?MD[c][i]:MD[c].dict[MD[c].codes[i]];
const dictOf=c=>SH.has(c)?D.dicts[c]:[...new Set(ML.flatMap(m=>D.models[m][c].dict))];
const fmt=v=>v===null||v===undefined?"":typeof v==="number"?v.toLocaleString("ru-RU",{maximumFractionDigits:2}):v;
function opts(id,c,lab){const el=document.getElementById(id);let L=[...dictOf(c)];if(c==="category"){const s=new Set(L.map(x=>x.replace(/^S\d+_/,"")));L=[...s]}L.sort();
 el.innerHTML=`<option value="">${lab}</option>`+L.map(x=>`<option value="${x}">${c==="rep_id"&&D.reps[x]?x+" · "+D.reps[x]:x}</option>`).join("");el.onchange=draw}
opts("fRep","rep_id","все ТП");opts("fSku","sku_id","все товары");opts("fCat","category","все категории");opts("fSt","статус","все статусы");opts("fAct","action","все действия");
let sortC=null,asc=true;document.getElementById("q").oninput=draw;
function draw(){const g=id=>document.getElementById(id).value;const fr=g("fRep"),fs=g("fSku"),fc=g("fCat"),ft=g("fSt"),fa=g("fAct"),q=g("q").trim().toLowerCase();
 let idx=[];for(let i=0;i<n;i++){if(fr&&val("rep_id",i)!==fr)continue;if(fs&&val("sku_id",i)!==fs)continue;if(fc&&!String(val("category",i)).endsWith("_"+fc))continue;
  if(ft&&val("статус",i)!==ft)continue;if(fa&&val("action",i)!==fa)continue;if(q&&!C.some(c=>String(val(c,i)).toLowerCase().includes(q)))continue;idx.push(i)}
 if(sortC){idx.sort((a,b)=>{const x=val(sortC,a),y=val(sortC,b);if(x===y)return 0;if(x===null)return 1;if(y===null)return -1;return (x<y?-1:1)*(asc?1:-1)})}
 document.getElementById("cnt").textContent=`строк: ${idx.length.toLocaleString("ru-RU")}`;
 const cntA=a=>idx.filter(i=>val("action",i)===a).length;let rev=0;idx.forEach(i=>{if(val("action",i)==="new")rev+=val("выручка ₸/мес",i)||0});
 document.getElementById("kpis").innerHTML=[["Пар",idx.length],["current",cntA("current")],["new",cntA("new")],["do_not_sell",cntA("do_not_sell")],["Выручка new, ₸/мес",Math.round(rev)]].map(([a,b])=>`<div class="kpi"><span class="muted">${a}</span><b>${fmt(b)}</b></div>`).join("");
 const w=document.getElementById("tab");w.innerHTML="<table><thead><tr>"+C.map(c=>`<th data-c="${c}">${c}${c===sortC?(asc?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>"+
  idx.slice(0,1000).map(i=>"<tr>"+C.map(c=>{const v=val(c,i);if(c==="action"&&v!=="—")return `<td><span class="pill ${v}">${v}</span></td>`;return `<td class="${N.has(c)?"n":""}">${fmt(v)}</td>`}).join("")+"</tr>").join("")+"</tbody></table>";
 w.querySelectorAll("th").forEach(th=>th.onclick=()=>{const c=th.dataset.c;if(sortC===c)asc=!asc;else{sortC=c;asc=true}draw()})}
function drawSum(){const q=document.getElementById("q2").value.trim().toLowerCase();const S=D.summary;const rows=S.rows[document.getElementById("fModel").value];const r=rows.filter(x=>!q||x.some(v=>String(v).toLowerCase().includes(q)));
 document.getElementById("sum").innerHTML="<table><thead><tr>"+S.cols.map(c=>`<th>${c}</th>`).join("")+"</tr></thead><tbody>"+r.map(x=>"<tr>"+x.map(v=>`<td class="${typeof v==="number"?"n":""}">${fmt(v)}</td>`).join("")+"</tr>").join("")+"</tbody></table>"}
document.getElementById("q2").oninput=drawSum;draw();drawSum();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--review", type=Path, default=A / "review")
    ap.add_argument("--submission", type=Path, default=A / "submission")
    ap.add_argument("--out", type=Path, default=A / "review" / "pairs_120k.html")
    a = ap.parse_args()
    build(a.data, a.review, a.submission, a.out)


if __name__ == "__main__":
    main()
