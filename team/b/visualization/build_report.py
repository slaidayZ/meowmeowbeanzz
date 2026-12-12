"""Build the local Team B model-comparison dashboard from OOF artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_NAMES = {
    "boost": "Бустинг",
    "prior": "Медианный prior",
    "blend": "Бустинг + prior",
    "arima_prior": "ARIMA prior",
    "arima_blend": "Бустинг + ARIMA prior",
    "arima_light_mix": "Лёгкая ARIMA смесь",
    "neighbors": "Похожие точки",
    "neighbor_blend": "Бустинг + prior + похожие точки",
}


def metric_rows(frame: pd.DataFrame, dimension: str) -> list[dict]:
    rows = []
    for label, group in frame.groupby(dimension, dropna=False, sort=True):
        y = group["units_per_month"].to_numpy(float)
        row = {"dimension": str(label), "n": int(len(group))}
        for model in MODEL_NAMES:
            p = np.maximum(0.0, group[f"pred_{model}"].to_numpy(float))
            row[model + "_error"] = float(np.exp(np.mean(np.abs(np.log1p(p) - np.log1p(y)))))
            row[model + "_mae"] = float(np.abs(p - y).mean())
            row[model + "_wape"] = float(np.abs(p - y).sum() / max(y.sum(), 1e-12))
        rows.append(row)
    return rows


def feature_label(name: str, product_groups: list[str]) -> tuple[str, str]:
    if name.startswith("profile_group_"):
        suffix = name.removeprefix("profile_group_")
        if suffix.isdigit() and int(suffix) < len(product_groups):
            return "История категории точки", f"Профиль: {product_groups[int(suffix)]}"
        return "История товарной группы", name
    if name == "target_group_history":
        return "История товарной группы", "Профиль группы целевого SKU"
    if name.startswith("profile_") or name == "target_sku_history":
        return "Профиль других SKU точки", name
    for prefix, label in (("sku_type_", "SKU × тип точки"), ("sku_district_", "SKU × район"), ("type_group_", "Тип × группа товара"), ("account_type_", "Тип / ключевой аккаунт"), ("type_", "Тип точки"), ("district_", "Район"), ("locality_", "Местность"), ("rep_id_", "Торговый представитель"), ("sku_id_", "SKU"), ("group_", "Товарная группа")):
        if name.startswith(prefix):
            return label, name[len(prefix):]
    if name in {"area_m2_imp", "checkouts_imp", "is_new_outlet", "is_key_account", "price_kzt", "weight_kg", "min_pack", "log_price", "log_pack", "profile_total_rate", "profile_sku_count"}:
        group = {"area_m2_imp": "Площадь точки", "checkouts_imp": "Кассы", "is_new_outlet": "Возраст точки", "is_key_account": "Ключевой аккаунт", "price_kzt": "Цена SKU", "log_price": "Цена SKU", "weight_kg": "Вес SKU", "min_pack": "Минимальная партия", "log_pack": "Минимальная партия", "profile_total_rate": "Масштаб ассортимента", "profile_sku_count": "Ширина ассортимента"}[name]
        return group, name
    return "Прочее", name


def build(oof_path: Path, feature_path: Path, test_path: Path | None, out_path: Path) -> None:
    oof = pd.read_csv(oof_path, encoding="utf-8-sig")
    features = pd.read_csv(feature_path, encoding="utf-8-sig")
    required = {"outlet_id", "sku_id", "fold", "type", "group", "rep_id", "units_per_month", *["pred_" + m for m in MODEL_NAMES]}
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"OOF file lacks columns: {sorted(missing)}")

    overall = {}
    for model in MODEL_NAMES:
        p = np.maximum(0.0, oof["pred_" + model].to_numpy(float))
        y = oof["units_per_month"].to_numpy(float)
        overall[model] = {
            "error": float(np.exp(np.mean(np.abs(np.log1p(p) - np.log1p(y))))),
            "mae": float(np.abs(p - y).mean()),
            "wape": float(np.abs(p - y).sum() / max(y.sum(), 1e-12)),
            "within30": float((np.abs(p[y > 0] - y[y > 0]) <= 0.3 * y[y > 0]).mean()),
            "ratio": float(p.sum() / max(y.sum(), 1e-12)),
            "forecast_sum": float(p.sum()),
        }
    best = min(overall, key=lambda m: overall[m]["error"])

    product_groups = sorted(oof["group"].dropna().astype(str).unique())
    features["factor"] = features["feature"].map(lambda x: feature_label(str(x), product_groups)[0])
    top_features = features.head(24).assign(label=features["feature"].map(lambda x: feature_label(str(x), product_groups)[1]))[["feature", "label", "factor", "gain"]].to_dict("records")
    factor_gain = features.groupby("factor", as_index=False).gain.sum().sort_values("gain", ascending=False).to_dict("records")

    data = {
        "models": MODEL_NAMES,
        "overall": overall,
        "best": best,
        "n": int(len(oof)),
        "rows": oof[["outlet_id", "sku_id", "fold", "type", "group", "rep_id", "units_per_month", "arima_factor", *["pred_" + m for m in MODEL_NAMES]]].to_dict("records"),
        "segments": {dim: metric_rows(oof, dim) for dim in ("type", "group", "fold", "rep_id")},
        "features": top_features,
        "factor_gain": factor_gain,
    }
    if test_path and test_path.is_file():
        test = pd.read_csv(test_path, encoding="utf-8-sig")
        data["test"] = {m: float(test["pred_" + m].sum()) for m in MODEL_NAMES if "pred_" + m in test}
        data["test_n"] = int(len(test))
    else:
        data["test"] = {}
        data["test_n"] = 0

    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print(f"Report written: {out_path} ({out_path.stat().st_size:,} bytes); OOF rows: {len(oof):,}; best on OOF: {MODEL_NAMES[best]} ({overall[best]['error']:.3f}×)")


HTML = r'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Team B · сравнение моделей</title>
<style>
:root{--ink:#17251f;--muted:#68756f;--line:#dfe8e1;--paper:#f3f7f3;--green:#176b50;--deep:#123c30;--lime:#d8edbd;--orange:#d78138;--red:#a8443d;--blue:#537dae}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.45 "Segoe UI",Arial,sans-serif}main{max-width:1460px;margin:auto;padding:22px}.hero{background:var(--deep);color:white;border-radius:20px;padding:24px 28px}.hero h1{margin:5px 0;font-size:clamp(25px,3vw,38px)}.hero p{margin:8px 0 0;color:#dae8df}.eyebrow{color:var(--lime);font-weight:700;letter-spacing:.1em;font-size:11px;text-transform:uppercase}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:14px 0}.kpi,.card,.note{background:white;border:1px solid var(--line);border-radius:14px}.kpi{padding:13px}.kpi strong{display:block;color:var(--green);font-size:22px}.kpi span,.sub{font-size:11px;color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.card{padding:16px;min-width:0}.wide{grid-column:1/-1}h2{font-size:17px;margin:0 0 4px}.sub{margin:2px 0 12px}.note{padding:14px 16px;margin:12px 0;border-left:4px solid var(--orange);color:#48584f}.controls{display:flex;gap:9px;flex-wrap:wrap;margin:10px 0}.controls input,.controls select{padding:9px 11px;border:1px solid #ccd9d0;border-radius:9px;background:#fff;font:inherit}.controls input{flex:1;min-width:200px}.table-wrap{overflow:auto;max-height:62vh;border-top:1px solid var(--line)}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:12px}th,td{padding:8px 9px;border-bottom:1px solid #edf1ed;text-align:right}th{position:sticky;top:0;background:#edf4ee;z-index:1;color:#48584f}th:first-child,td:first-child{text-align:left}.barrow{display:grid;grid-template-columns:minmax(120px,1.2fr) 3fr 62px;gap:8px;align-items:center;margin:8px 0;font-size:12px}.track{height:12px;background:#edf2ee;border-radius:9px;overflow:hidden}.bar{height:100%;background:var(--green);border-radius:9px}.bar.bad{background:var(--orange)}.paging{display:flex;justify-content:flex-end;align-items:center;gap:8px;margin-top:10px;color:var(--muted);font-size:12px}.paging button{background:#fff;border:1px solid var(--line);border-radius:7px;padding:6px 10px}.tag{padding:3px 7px;border-radius:99px;background:var(--lime);font-size:11px}.muted{color:var(--muted)}@media(max-width:760px){main{padding:12px}.grid{grid-template-columns:1fr}.wide{grid-column:auto}.hero{padding:20px}}
</style><style>.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}.tabs button{padding:10px 14px;border:1px solid var(--line);border-radius:10px;background:white;color:var(--ink);font:inherit;font-weight:650;cursor:pointer}.tabs button.active{background:var(--green);border-color:var(--green);color:white}.tabpane{display:none}.tabpane.active{display:block}</style><main><header class="hero"><div class="eyebrow">Команда B · OOF-проверка по точкам</div><h1>Сравнение прогнозных моделей</h1><p>Переключай модель, смотри как меняется прогноз, сравнивай с фактом на отложенных парах и находи сегменты, где модель ошибается чаще.</p></header>
<div class="note"><b>Важно про сравнение</b>Все прогнозы получены по общим пяти фолдам: точка целиком исключалась из обучения своего фолда. Метрика «ошибка ×» ниже лучше; 1× не означает 100% точность. Вариант с самой низкой ошибкой выбран среди исследованных вариантов на этой OOF-выборке, поэтому результат требует подтверждения на новых размеченных данных. ARIMA здесь проверялась только как поправка к prior по агрегированным месячным рядам SKU×тип: у новой пары нет своей истории для отдельной ARIMA-модели.</div>
<nav class="tabs"><button class="active" data-tab="compare">Сравнение моделей</button><button data-tab="selected">Результаты выбранной модели</button><button data-tab="factorsPane">Факторы</button></nav>
<section class="tabpane active" id="compare"><div class="controls"><label>Срез <select id="segment"><option value="type">Тип точки</option><option value="group">Группа товаров</option><option value="fold">OOF-фолд</option><option value="rep_id">ТП</option></select></label></div><div class="grid"><article class="card"><h2>Ошибка по моделям</h2><p class="sub">Общая OOF ошибка × · меньше — лучше</p><div id="modelBars"></div></article><article class="card"><h2>Прогноз на 4 000 test-пар</h2><p class="sub">Суммарные модельные оценки; факта test здесь нет</p><div id="testTotals"></div></article><article class="card wide"><h2>Сегментная ошибка выбранной модели</h2><p class="sub">В таблице сравниваются все модели; малые выборки отмечены отдельно.</p><div class="table-wrap"><table><thead id="segHead"></thead><tbody id="segBody"></tbody></table></div></article></div></section>
<section class="tabpane" id="selected"><div class="controls"><label>Выбери модель <select id="model"></select></label><label>Сводка <select id="mode"><option value="outlet_id">По точкам</option><option value="sku_id">По товарам</option><option value="rep_id">По ТП</option><option value="pair">Пары точка × товар</option></select></label><input id="search" placeholder="Поиск по точке, SKU, товару, ТП..."></div><div class="cards" id="kpis"></div><article class="card wide"><h2>Прогноз выбранной модели</h2><p class="sub">Факт OOF, прежняя смесь, выбранная модель и их разница. В сводках значения суммируются по отложенным парам.</p><div class="table-wrap"><table><thead id="rowsHead"></thead><tbody id="rowsBody"></tbody></table></div><div class="paging" id="paging"></div></article></section>
<section class="tabpane" id="factorsPane"><div class="grid"><article class="card"><h2>Самые влиятельные факторы бустинга</h2><p class="sub">Gain по OOF-моделям. Это вклад в разбиения деревьев, не причинный эффект и не рейтинг всех моделей.</p><div id="factorBars"></div></article><article class="card"><h2>Топ отдельных признаков</h2><p class="sub">Важность по сумме gain в пяти обучениях</p><div class="table-wrap"><table><thead><tr><th>Признак</th><th>Группа</th><th>Gain</th></tr></thead><tbody id="features"></tbody></table></div></article></div></section></main>
<script>const D=__DATA__,N=D.models,keys=Object.keys(N);const $=id=>document.getElementById(id),fmt=(x,n=2)=>Number(x||0).toLocaleString('ru-RU',{maximumFractionDigits:n}),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const model=$('model'),mode=$('mode'),segment=$('segment'),search=$('search');keys.forEach(k=>model.add(new Option(N[k],k)));model.value=D.best;let page=0;const PAGE=50;
function render(){const m=model.value,base='blend',metric=D.overall[m],baseline=D.overall[base],delta=100*(metric.error/baseline.error-1);$('kpis').innerHTML=`<div class="kpi"><strong>${esc(N[m])}</strong><span>выбранная модель</span></div><div class="kpi"><strong>${fmt(metric.error,3)}×</strong><span>общая ошибка · стартёр 2,609×</span></div><div class="kpi"><strong>${delta>0?'+':''}${fmt(delta,1)}%</strong><span>ошибка к «Бустинг + prior»</span></div><div class="kpi"><strong>${fmt(metric.wape*100,1)}%</strong><span>WAPE</span></div><div class="kpi"><strong>${fmt(metric.within30*100,1)}%</strong><span>пары в пределах ±30%</span></div><div class="kpi"><strong>${fmt(metric.ratio,3)}</strong><span>прогноз / факт</span></div>`;
const maxErr=Math.max(...keys.map(k=>D.overall[k].error));$('modelBars').innerHTML=keys.map(k=>`<div class="barrow"><span>${esc(N[k])}${k===D.best?' ★':''}</span><div class="track"><div class="bar ${k===D.best?'':'bad'}" style="width:${100*D.overall[k].error/maxErr}%"></div></div><b>${fmt(D.overall[k].error,3)}×</b></div>`).join('');$('testTotals').innerHTML=keys.map(k=>`<div class="barrow"><span>${esc(N[k])}</span><div class="track"><div class="bar" style="width:${100*(D.test[k]||0)/Math.max(...Object.values(D.test),1)}%"></div></div><b>${fmt(D.test[k],0)} шт.</b></div>`).join('')||'<p>Нет test-прогнозов. Пересобери модель с --test-out.</p>';
const segs=D.segments[segment.value]||[],sorted=[...segs].sort((a,b)=>a[m+'_error']-b[m+'_error']);$('segHead').innerHTML='<tr><th>Сегмент</th><th>Пар</th><th>Ошибка выбранной модели ×</th><th>Ошибка старой смеси ×</th><th>Разница</th><th>WAPE новой</th></tr>';$('segBody').innerHTML=sorted.map(r=>`<tr><td>${esc(r.dimension)}</td><td>${fmt(r.n,0)}${r.n<30?' · мало':''}</td><td>${fmt(r[m+'_error'],3)}×</td><td>${fmt(r.blend_error,3)}×</td><td>${fmt(100*(r[m+'_error']/r.blend_error-1),1)}%</td><td>${fmt(r[m+'_wape']*100,1)}%</td></tr>`).join('');
const fg=D.factor_gain,fgmax=Math.max(...fg.map(x=>x.gain),1);$('factorBars').innerHTML=fg.slice(0,10).map(x=>`<div class="barrow"><span>${esc(x.factor)}</span><div class="track"><div class="bar" style="width:${100*x.gain/fgmax}%"></div></div><b>${fmt(x.gain,1)}</b></div>`).join('');$('features').innerHTML=D.features.map(x=>`<tr><td>${esc(x.label)}</td><td>${esc(x.factor)}</td><td>${fmt(x.gain,2)}</td></tr>`).join('');
const terms=search.value.trim().toLocaleLowerCase('ru').split(/\s+/).filter(Boolean),filtered=D.rows.filter(r=>!terms.length||terms.every(t=>[r.outlet_id,r.sku_id,r.type,r.group,r.rep_id].join(' ').toLocaleLowerCase('ru').includes(t)));let rows;if(mode.value==='pair'){rows=filtered.map(r=>({key:r.outlet_id+' / '+r.sku_id,label:r.outlet_id+' · '+r.sku_id,detail:r.type+' · '+r.group+' · ТП '+r.rep_id,n:1,actual:+r.units_per_month,base:+r.pred_blend,pred:+r['pred_'+m]}))}else{const g=new Map();for(const r of filtered){const k=r[mode.value];if(!g.has(k))g.set(k,[]);g.get(k).push(r)}rows=[...g.entries()].map(([k,a])=>({key:k,label:k,detail:mode.value==='outlet_id'?a[0].type+' · '+a[0].group+' · ТП '+a[0].rep_id:mode.value==='sku_id'?a[0].group+' · '+new Set(a.map(x=>x.outlet_id)).size+' точек':new Set(a.map(x=>x.outlet_id)).size+' точек',n:a.length,actual:a.reduce((s,x)=>s+(+x.units_per_month||0),0),base:a.reduce((s,x)=>s+(+x.pred_blend||0),0),pred:a.reduce((s,x)=>s+(+x['pred_'+m]||0),0)}))}rows.sort((a,b)=>Math.abs(b.actual-b.pred)-Math.abs(a.actual-a.pred));const max=Math.max(0,Math.ceil(rows.length/PAGE)-1);page=Math.min(page,max);const start=page*PAGE;$('rowsHead').innerHTML='<tr><th>Точка / товар / ТП</th><th>Разрез</th><th>OOF-пар</th><th>Факт, шт./мес.</th><th>Старая смесь</th><th>Выбранная модель</th><th>Изменение</th><th>Абс. ошибка</th></tr>';$('rowsBody').innerHTML=rows.slice(start,start+PAGE).map(r=>`<tr><td>${esc(r.label)}</td><td>${esc(r.detail)}</td><td>${fmt(r.n,0)}</td><td>${fmt(r.actual,1)}</td><td>${fmt(r.base,1)}</td><td>${fmt(r.pred,1)}</td><td>${fmt(r.pred-r.base,1)} (${fmt(100*(r.pred-r.base)/Math.max(r.base,0.1),1)}%)</td><td>${fmt(Math.abs(r.actual-r.pred),1)}</td></tr>`).join('')||'<tr><td colspan="8">Совпадений нет</td></tr>';$('paging').innerHTML=`${fmt(rows.length,0)} строк · ${rows.length?start+1:0}–${Math.min(start+PAGE,rows.length)} <button id="prev">Назад</button><button id="next">Дальше</button>`;$('prev').onclick=()=>{page=Math.max(0,page-1);render()};$('next').onclick=()=>{page=Math.min(max,page+1);render()}}
for(const el of [model,mode,segment])el.addEventListener('change',()=>{page=0;render()});search.addEventListener('input',()=>{page=0;render()});document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-tab],.tabpane').forEach(x=>x.classList.remove('active'));b.classList.add('active');$(b.dataset.tab).classList.add('active')});render();</script></html>'''

HTML = HTML.replace('.barrow{display:grid;grid-template-columns:minmax(120px,1.2fr) 3fr 62px;', '.barrow{display:grid;grid-template-columns:minmax(120px,1.2fr) 3fr 150px;')
HTML = HTML.replace(
    '<div class="kpi"><strong>${fmt(metric.wape*100,1)}%</strong><span>WAPE</span></div>',
    '<div class="kpi"><strong>${fmt(metric.wape*100,1)}%</strong><span>WAPE</span></div><div class="kpi"><strong>${fmt(metric.mae,2)} шт.</strong><span>MAE · средняя абсолютная ошибка</span></div>',
)
HTML = HTML.replace('<b>${fmt(D.overall[k].error,3)}×</b>', '<b>${fmt(D.overall[k].error,3)}× · MAE ${fmt(D.overall[k].mae,2)}</b>')
HTML = HTML.replace('<th>Ошибка выбранной модели ×</th><th>Ошибка старой смеси ×</th>', '<th>Ошибка выбранной модели ×</th><th>MAE, шт.</th><th>Ошибка старой смеси ×</th>')
HTML = HTML.replace("${fmt(r[m+'_error'],3)}×</td><td>${fmt(r.blend_error,3)}×", "${fmt(r[m+'_error'],3)}×</td><td>${fmt(r[m+'_mae'],2)}</td><td>${fmt(r.blend_error,3)}×")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True, help="локальный HTML, не коммитить: он содержит идентификаторы OOF-точек")
    args = parser.parse_args()
    build(args.oof, args.features, args.test, args.out)


if __name__ == "__main__":
    main()
