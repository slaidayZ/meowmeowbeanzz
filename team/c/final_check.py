import pandas as pd, numpy as np, glob, re, itertools
D="team/c/review/codex_team/"; OUT="team/c/review/final_check/"
K=pd.concat([pd.read_csv(f).assign(seed=int(re.search(r"fold_(\d+)_(\d)\.csv",f).group(1)),fold=int(re.search(r"fold_(\d+)_(\d)\.csv",f).group(2))) for f in glob.glob(D+"cache_b_full/fold_*.csv") if re.search(r"fold_\d+_\d\.csv$",f)])
v=pd.read_csv(D+"v_full.csv"); v=v[v.part=="test"]; a=pd.read_csv(D+"a_full.csv"); a=a[a.part=="test"]
m=K[["seed","fold","row","b","legacy"]].merge(v[["seed","fold","row","v4","starter"]],on=["seed","fold","row"]).merge(a[["seed","fold","row","a","cap"]],on=["seed","fold","row"])
val=pd.read_csv("data/val_pairs.csv",encoding="utf-8-sig"); o=pd.read_csv("data/outlets.csv",encoding="utf-8-sig"); sk=pd.read_csv("data/skus.csv",encoding="utf-8-sig")
info=val.merge(o[["outlet_id","type","is_key_account","opened_at"]],how="left").merge(sk[["sku_id","group","min_pack"]],how="left")
for c in ["outlet_id","sku_id","type","is_key_account","opened_at","group","min_pack","units_per_month"]: m[c]=info[c].values[m.row]
m["new_outlet"]=m.opened_at.notna(); m["y"]=m.units_per_month
ly=np.log1p(m.y.values); L={c:np.log1p(m[c].values) for c in ["b","v4","a","cap","legacy","starter"]}
# cross-fitted weights: for each (seed,fold) choose weights on other folds of same seed (their OOF), apply to this fold
def crossfit(cols,step=0.05):
    grid=[w for w in itertools.product(np.arange(0,1+1e-9,step),repeat=len(cols)-1) if sum(w)<=1+1e-9]
    pred=np.zeros(len(m)); W=[]
    for (s,f),ix in m.groupby(["seed","fold"]).groups.items():
        tr=(m.seed.values==s)&(m.fold.values!=f); te=np.asarray(ix)
        best=None
        for w in grid:
            ww=list(w)+[1-sum(w)]; p=sum(wi*L[c] for wi,c in zip(ww,cols))
            e=np.abs(p[tr]-ly[tr]).mean()
            if best is None or e<best[0]: best=(e,ww)
        pred[te]=sum(wi*L[c][te] for wi,c in zip(best[1],cols)); W.append(best[1])
    return pred,np.array(W)
V={}
V["Ками"]=L["b"]; V["В v4"]=L["v4"]; V["А финал"]=L["a"]; V["А ёмкость×доля"]=L["cap"]; V["Ками старый ансамбль"]=L["legacy"]; V["Стартер"]=L["starter"]
V["Ками+В 50/50"]=.5*L["b"]+.5*L["v4"]; V["Ками+А 50/50"]=.5*L["b"]+.5*L["a"]; V["А+В 45/55"]=.45*L["a"]+.55*L["v4"]
V["Ками+А+В поровну"]=(L["b"]+L["a"]+L["v4"])/3; V["Ками+В+А ёмк. поровну"]=(L["b"]+L["v4"]+L["cap"])/3
cw={}
for name,cols in {"Ками+В (вес подобран честно)":["b","v4"],"Ками+А+В (веса подобраны честно)":["b","a","v4"],"Ками+В+А ёмк. (веса честно)":["b","cap","v4"]}.items():
    p,W=crossfit(cols); V[name]=p; cw[name]=(cols,W.mean(0).round(2),W.min(0).round(2),W.max(0).round(2))
seed=m.seed.values; out=m.outlet_id.values
def s1(p,mask=None):
    e=np.abs(p-ly); 
    if mask is not None: e=np.where(mask,e,np.nan)
    return np.exp(pd.Series(e).groupby(seed).mean())
og=pd.Series(out); uo=og.unique(); rng=np.random.default_rng(42); B=[rng.choice(len(uo),len(uo)) for _ in range(1000)]
oi=pd.factorize(og)[0]
def boot(p,base):
    e1=np.abs(p-ly); e0=np.abs(base-ly)
    s1_=np.bincount(oi,e1); s0_=np.bincount(oi,e0); n=np.bincount(oi)
    d=[np.exp(s0_[b].sum()/n[b].sum())-np.exp(s1_[b].sum()/n[b].sum()) for b in B]
    return np.percentile(d,[2.5,97.5])
rows=[]
for k,p in V.items():
    s=s1(p); y_=m.y.values; q=np.expm1(p)
    top=q>=np.quantile(q,0.95)
    ci_b=boot(p,L["b"]); ci_v=boot(p,L["v4"])
    rows.append(dict(модель=k,S1=s.mean(),std=s.std(),побед_над_Ками=int((s.values<s1(L["b"]).values-1e-9).sum()),
      ДИ_выигрыша_над_Ками=f"{ci_b[0]:+.4f}…{ci_b[1]:+.4f}",ДИ_над_v4=f"{ci_v[0]:+.4f}…{ci_v[1]:+.4f}",
      WAPE=np.abs(q-y_).sum()/y_.sum()*100,прогноз_факт=q.sum()/y_.sum(),топ5_прогноз_факт=q[top].sum()/y_[top].sum(),
      провал_партии=((2*y_<m.min_pack.values)&(2*q>=m.min_pack.values)).sum()/max(1,(2*q>=m.min_pack.values).sum())*100))
T=pd.DataFrame(rows).sort_values("S1"); T.round(4).to_csv(OUT+"models.csv",index=False,encoding="utf-8-sig")
pd.set_option("display.width",250); print(T.round(4).to_string(index=False))
for k,(c,mw,mn,mx) in cw.items(): print(k,c,"средн",mw,"мин",mn,"макс",mx)
# segments
segs={"группа":m.group.values,"тип":np.where(m.is_key_account.values==1,"сеть",m.type.values),"новая точка":np.where(m.new_outlet.values,"новая","старая"),
"объём":pd.cut(m.y,[-1,3,10,30,1e9],labels=["≤3","3–10","10–30",">30"]).astype(str).values}
SR=[]
for sn,sv in segs.items():
    for val_ in pd.unique(sv):
        mask=sv==val_; n=mask.sum()//5
        r={"срез":sn,"значение":val_,"n":n}
        for k in ["Ками","В v4","А финал","Ками+В 50/50","А+В 45/55","Ками+А+В поровну"]: r[k]=np.exp(np.abs(V[k]-ly)[mask].mean())
        SR.append(r)
S=pd.DataFrame(SR); S.round(3).to_csv(OUT+"segments.csv",index=False,encoding="utf-8-sig"); print(S.round(3).to_string(index=False))
# concentration of gain: by outlet
g=pd.DataFrame({"o":out,"d":np.abs(L["b"]-ly)-np.abs(V["Ками+В 50/50"]-ly)}).groupby("o").d.sum().sort_values(ascending=False)
tot=g.sum(); print("выигрыш смеси над Ками: магазинов с плюсом",(g>0).sum(),"с минусом",(g<0).sum(),"из",len(g),"; доля выигрыша от топ-10 магазинов",round(g.head(10).sum()/tot,2),"; без топ-10:",round((tot-g.head(10).sum())/tot,2))
# without KA
nk=m.is_key_account.values!=1
print("без сетей: Ками",np.exp(np.abs(L['b']-ly)[nk].mean()).round(4),"Ками+В",np.exp(np.abs(V['Ками+В 50/50']-ly)[nk].mean()).round(4))
print("corr log: Ками~В",np.corrcoef(L['b'],L['v4'])[0,1].round(3),"Ками~А",np.corrcoef(L['b'],L['a'])[0,1].round(3),"А~В",np.corrcoef(L['a'],L['v4'])[0,1].round(3))
r=pd.DataFrame({k:np.abs(V[k]-ly) for k in ["Ками","В v4","А финал"]}); print("corr ошибок:",r.corr().round(3).values.tolist())
