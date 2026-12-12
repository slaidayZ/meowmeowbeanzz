"""Build the local Team A capacity and placement report.

OOF metrics are calculated by the shared evaluator functions in team/common.
The generated HTML contains outlet and SKU identifiers; keep it in review/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "team" / "common"))
from evaluate import batch_risk, load, metrics  # noqa: E402

MODEL_FILES = {
    "Стартер после очистки": "starter_clean_oof.csv",
    "Ёмкость × доля": "oof_capacity_share.csv",
    "Вероятность × объём": "oof_hurdle.csv",
    "Смесь": "oof_blend.csv",
}


def build(data: Path, review: Path, submission: Path, out: Path) -> None:
    model_rows = []
    seg_type = {}
    seg_group = {}
    for name, filename in MODEL_FILES.items():
        frame = load(data, review / filename)
        m = metrics(frame["pred"], frame["units_per_month"])
        risk = batch_risk(frame)
        model_rows.append({"name": name, **m, **risk})
        if name == "Вероятность × объём":
            for key, col, target in (("type", "type", seg_type), ("group", "group", seg_group)):
                target.update({str(label): {**metrics(g["pred"], g["units_per_month"]), "n": int(len(g))}
                               for label, g in frame.groupby(col, dropna=False)})

    cap = pd.read_csv(review / "capacity_by_outlet_group.csv", encoding="utf-8-sig")
    capacity = {}
    for label, group in cap.groupby("group"):
        capacity[str(label)] = {
            "median": float(group["capacity"].median()),
            "p90": float(group["capacity"].quantile(0.9)),
            "outlets": int(group["outlet_id"].nunique()),
        }

    economics = pd.read_csv(submission / "pair_economics.csv", encoding="utf-8-sig")
    skus = pd.read_csv(data / "skus.csv", encoding="utf-8-sig")
    economics = economics.merge(skus[["sku_id", "name"]], on="sku_id", how="left")
    cols = ["outlet_id", "sku_id", "name", "rep_id", "type", "group", "capacity", "pred_selected",
            "prob_regular", "risk_2m", "expected_2m_units", "min_pack", "min_pack_gap",
            "expected_amount_kzt_month", "expected_kg_month"]
    rows = economics[cols].replace({np.nan: None}).to_dict("records")

    misses_path = review / "top_misses.csv"
    misses = pd.read_csv(misses_path, encoding="utf-8-sig").replace({np.nan: None}).to_dict("records") if misses_path.exists() else []
    plan = pd.read_csv(submission / "plan.csv", encoding="utf-8-sig")
    payload = {
        "models": model_rows,
        "best": "Вероятность × объём",
        "type": seg_type,
        "group": seg_group,
        "capacity": capacity,
        "rows": rows,
        "misses": misses,
        "plan": {"current": int((plan.action == "current").sum()), "new": int((plan.action == "new").sum()),
                 "do_not_sell": int((plan.action == "do_not_sell").sum()),
                 "max_new_per_rep": int(plan.loc[plan.action == "new"].groupby("rep_id").size().max())},
    }
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", blob), encoding="utf-8")
    print(f"Report written: {out} ({out.stat().st_size:,} bytes)")


HTML = r'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Команда А · ёмкость и риск</title>
<style>
:root{--ink:#183027;--muted:#68776f;--line:#dce8df;--paper:#f3f7f3;--green:#176b50;--deep:#123c30;--lime:#d8edbd;--orange:#cc7632;--red:#a8443d}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.5 "Segoe UI",Arial,sans-serif}main{max-width:1400px;margin:auto;padding:22px}.hero{background:var(--deep);color:white;border-radius:18px;padding:24px 28px}.hero h1{margin:4px 0;font-size:32px}.hero p{margin:8px 0 0;color:#d9e8df}.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}.tabs button{padding:9px 13px;border:1px solid var(--line);border-radius:9px;background:white;color:var(--ink);font:inherit;font-weight:650;cursor:pointer}.tabs button.active{background:var(--green);color:white}.pane{display:none}.pane.active{display:block}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:12px 0}.card,.kpi{background:white;border:1px solid var(--line);border-radius:13px;padding:15px}.kpi strong{display:block;color:var(--green);font-size:22px}.kpi span,.sub{font-size:11px;color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.wide{grid-column:1/-1}h2{font-size:17px;margin:0 0 5px}.sub{margin:0 0 12px}.bars{display:grid;gap:9px}.barrow{display:grid;grid-template-columns:minmax(120px,1fr) minmax(100px,3fr) 80px;gap:8px;align-items:center;font-size:12px}.track{height:12px;background:#edf2ee;border-radius:9px;overflow:hidden}.bar{height:100%;background:var(--green);border-radius:9px}.bad{background:var(--orange)}.controls{display:flex;gap:9px;flex-wrap:wrap;margin:10px 0}.controls input,.controls select{padding:9px 11px;border:1px solid #ccd9d0;border-radius:8px;background:white;font:inherit}.controls input{flex:1;min-width:220px}.wrap{overflow:auto;max-height:64vh;border-top:1px solid var(--line)}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:12px}th,td{padding:8px;border-bottom:1px solid #edf1ed;text-align:right}th{position:sticky;top:0;background:#edf4ee;z-index:1}th:first-child,td:first-child{text-align:left}.note{background:#fff4e8;border-left:4px solid var(--orange);padding:12px 15px;border-radius:8px;margin:12px 0}.tag{background:var(--lime);padding:2px 7px;border-radius:20px}@media(max-width:750px){main{padding:12px}.grid{grid-template-columns:1fr}.wide{grid-column:auto}.hero h1{font-size:25px}}
</style><main><header class="hero"><div class="tag">Команда А · metrix</div><h1>Ёмкость точки и экономика постановки</h1><p>OOF-сравнение моделей, ёмкость по группам, риск партии и поиск новых пар.</p></header><nav class="tabs"><button class="active" data-pane="comparison">Модели и сегменты</button><button data-pane="capacityPane">Ёмкость</button><button data-pane="pairsPane">Новые пары и риск</button><button data-pane="missPane">Промахи и план</button></nav>
<section class="pane active" id="comparison"><div class="note">Ошибка×, WAPE и риск рассчитаны общими функциями <code>team/common/evaluate.py</code>. OOF-проверка исключает целые точки из обучения их фолда. Отгрузки — не продажи с полки.</div><div class="grid"><article class="card"><h2>Ошибка× по моделям</h2><p class="sub">Меньше — лучше</p><div id="modelBars" class="bars"></div></article><article class="card"><h2>Провал минимальной партии</h2><p class="sub">Среди OOF-пар, где прогноз допускает постановку</p><div id="riskBars" class="bars"></div></article><article class="card"><h2>По типу точки · hurdle</h2><div class="wrap"><table><thead><tr><th>Тип</th><th>Пары</th><th>Ошибка×</th><th>WAPE</th></tr></thead><tbody id="typeRows"></tbody></table></div></article><article class="card"><h2>По товарной группе · hurdle</h2><div class="wrap"><table><thead><tr><th>Группа</th><th>Пары</th><th>Ошибка×</th><th>WAPE</th></tr></thead><tbody id="groupRows"></tbody></table></div></article></div></section>
<section class="pane" id="capacityPane"><article class="card"><h2>Ёмкость точки по группе</h2><p class="sub">Месячные штуки с поправкой на формат, площадь, кассы и историю других товаров. Каждая строка резюмирует 3 000 точек.</p><div id="capacityBars" class="bars"></div><div class="wrap"><table><thead><tr><th>Группа</th><th>Медиана, шт./мес.</th><th>90-й перцентиль</th><th>Точек</th></tr></thead><tbody id="capacityRows"></tbody></table></div></article></section>
<section class="pane" id="pairsPane"><article class="card"><h2>Прогноз и риск каждой тестовой пары</h2><p class="sub">Поиск работает сразу по точке, SKU/названию товара, ТП, типу и группе. Риск — оценка вероятности не набрать min_pack за два месяца.</p><div class="controls"><input id="q" placeholder="Поиск: O0001, S12, корм, кафе, R03..."><select id="risk"><option value="all">Любой риск</option><option value="low">До 25%</option><option value="mid">25–54%</option><option value="high">От 54%</option></select></div><div class="wrap"><table><thead><tr><th>Точка</th><th>SKU / товар</th><th>ТП</th><th>Тип</th><th>Группа</th><th>Ёмкость</th><th>Прогноз/мес.</th><th>P спроса</th><th>Риск партии</th><th>2 мес.</th><th>min_pack</th><th>Не хватает</th></tr></thead><tbody id="pairRows"></tbody></table></div><p class="sub" id="pairCount"></p></article></section>
<section class="pane" id="missPane"><div class="grid"><article class="card"><h2>Три крупнейших OOF-промаха</h2><p class="sub">Ошибки по абсолютному отклонению log1p; ID отображаются только в локальном HTML.</p><div class="wrap"><table><thead><tr><th>Точка</th><th>Тип</th><th>SKU</th><th>Товар</th><th>Факт</th><th>Прогноз</th><th>log error</th></tr></thead><tbody id="missRows"></tbody></table></div></article><article class="card"><h2>Состав плана</h2><div id="planBars" class="bars"></div><p class="sub">Новые позиции отобраны по риску и ожидаемой ценности; не больше 15 на ТП.</p></article></div></section></main>
<script>const D=__DATA__,E=id=>document.getElementById(id),F=(x,n=2)=>Number(x||0).toLocaleString('ru-RU',{maximumFractionDigits:n}),X=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),models=D.models;function bars(id,items,key,value,max,unit){E(id).innerHTML=items.map(x=>`<div class="barrow"><span>${X(x[key])}</span><div class="track"><div class="bar ${x.bad?'bad':''}" style="width:${Math.max(1,100*x[value]/max)}%"></div></div><b>${F(x[value],3)}${unit}</b></div>`).join('')}
bars('modelBars',models.map((x,i)=>({name:x.name,bad:i===0})).map(x=>({...x,...models.find(m=>m.name===x.name)})),'name','ошибка×',Math.max(...models.map(m=>m['ошибка×'])),'×');bars('riskBars',models.map(x=>({name:x.name,value:x['доля провалов,%']})),'name','value',100,'%');
E('typeRows').innerHTML=Object.entries(D.type).sort((a,b)=>b[1].n-a[1].n).map(([k,v])=>`<tr><td>${X(k)}</td><td>${F(v.n,0)}</td><td>${F(v['ошибка×'],3)}×</td><td>${F(v['WAPE,%'],1)}%</td></tr>`).join('');E('groupRows').innerHTML=Object.entries(D.group).map(([k,v])=>`<tr><td>${X(k)}</td><td>${F(v.n,0)}</td><td>${F(v['ошибка×'],3)}×</td><td>${F(v['WAPE,%'],1)}%</td></tr>`).join('');const cap=Object.entries(D.capacity).map(([group,v])=>({group,...v})),capmax=Math.max(...cap.map(x=>x.p90));bars('capacityBars',cap,'group','p90',capmax,' шт.');E('capacityRows').innerHTML=cap.map(x=>`<tr><td>${X(x.group)}</td><td>${F(x.median,1)}</td><td>${F(x.p90,1)}</td><td>${F(x.outlets,0)}</td></tr>`).join('');
function renderPairs(){const q=E('q').value.trim().toLocaleLowerCase('ru'),risk=E('risk').value;const rows=D.rows.filter(x=>{const hay=[x.outlet_id,x.sku_id,x.name,x.rep_id,x.type,x.group].join(' ').toLocaleLowerCase('ru');if(q&&!q.split(/\s+/).every(t=>hay.includes(t)))return false;if(risk==='low'&&x.risk_2m>=.25)return false;if(risk==='mid'&&(x.risk_2m<.25||x.risk_2m>=.54))return false;if(risk==='high'&&x.risk_2m<.54)return false;return true}).slice(0,500);E('pairRows').innerHTML=rows.map(x=>`<tr><td>${X(x.outlet_id)}</td><td>${X(x.sku_id)} · ${X(x.name)}</td><td>${X(x.rep_id)}</td><td>${X(x.type)}</td><td>${X(x.group)}</td><td>${F(x.capacity,1)}</td><td>${F(x.pred_selected,1)}</td><td>${F(x.prob_regular*100,0)}%</td><td>${F(x.risk_2m*100,1)}%</td><td>${F(x.expected_2m_units,1)}</td><td>${F(x.min_pack,0)}</td><td>${F(x.min_pack_gap,1)}</td></tr>`).join('')||'<tr><td colspan="12">Нет совпадений</td></tr>';E('pairCount').textContent=`Показано ${rows.length} строк из ${D.rows.length}; ограничение таблицы — 500 строк.`}E('q').addEventListener('input',renderPairs);E('risk').addEventListener('change',renderPairs);renderPairs();E('missRows').innerHTML=D.misses.map(x=>`<tr><td>${X(x.outlet_id)}</td><td>${X(x.type)}</td><td>${X(x.sku_id)}</td><td>${X(x.name)}</td><td>${F(x.units_per_month,1)}</td><td>${F(x.pred,1)}</td><td>${F(x.abs_log1p_error,3)}</td></tr>`).join('');bars('planBars',Object.entries(D.plan).filter(([k])=>k!=='max_new_per_rep').map(([name,value])=>({name,value})),'name','value',Math.max(...Object.values(D.plan)),'');document.querySelectorAll('[data-pane]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-pane],.pane').forEach(x=>x.classList.remove('active'));b.classList.add('active');E(b.dataset.pane).classList.add('active')});</script></html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.review, args.submission, args.out)


if __name__ == "__main__":
    main()
