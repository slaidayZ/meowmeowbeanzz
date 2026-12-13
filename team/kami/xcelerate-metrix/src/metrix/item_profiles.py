"""История каждого другого SKU: размер, недавний темп, давность и качество."""
import numpy as np
import pandas as pd


def build_item_profiles(outlets, skus, shipments, pairs, history_end, kinds=("money_log", "affinity")):
    end = pd.Timestamp(history_end)
    ship = shipments.copy()
    ship['date'] = pd.to_datetime(ship.date)
    if ship.date.gt(end).any():
        raise ValueError('Будущие документы недопустимы в профилях товаров.')
    positive = ship.doc_type.eq('отгрузка') & ship.units.gt(0)
    ship['trusted_units'] = np.where(positive & ~ship.quantity_price_flag, ship.units, np.where(ship.units.lt(0),ship.units,0))
    ship['flagged_units'] = np.where(positive & ship.quantity_price_flag,ship.units,0)
    ship['positive_units'] = ship.units.clip(lower=0)
    ship['recent_money'] = ship.amount_kzt.where(ship.date.gt(end-pd.Timedelta(days=90)),0)
    first = ship.loc[positive].groupby(['outlet_id','sku_id'],as_index=False).agg(first=('date','min'), last=('date','max'), n=('date','size'))
    history = ship.groupby(['outlet_id','sku_id'],as_index=False).agg(money=('amount_kzt','sum'),quantity=('trusted_units','sum'),recent_money=('recent_money','sum'),flagged=('flagged_units','sum'),gross=('positive_units','sum')).merge(first,on=['outlet_id','sku_id'],validate='one_to_one')
    history = history.merge(skus[['sku_id','price_kzt']],on='sku_id',validate='many_to_one').merge(outlets[['outlet_id','type']],on='outlet_id',validate='many_to_one')
    days=(end-history['first']).dt.days+1
    history['money_log']=np.log1p(history.money.clip(lower=0)/history.price_kzt*30/days)
    history['quantity_log']=np.log1p(history.quantity.clip(lower=0)*30/days)
    history['recent_log']=np.log1p(history.recent_money.clip(lower=0)/history.price_kzt*30/np.minimum(90,days))
    history['affinity']=history.money_log-history.groupby(['sku_id','type']).money_log.transform('median')
    history['recency']=(end-history['last']).dt.days
    history['flagged_share']=history.flagged/history.gross.where(history.gross.gt(0))
    result=pairs[['outlet_id','sku_id']].copy()
    columns={}
    for value in kinds:
        matrix=history.pivot(index='outlet_id',columns='sku_id',values=value).reindex(index=outlets.outlet_id,columns=skus.sku_id)
        array=matrix.reindex(index=pairs.outlet_id).to_numpy()
        # Only the focal item's column is removed; missing other-item history stays unknown.
        target_positions=pd.Index(skus.sku_id).get_indexer(pairs.sku_id)
        if (target_positions<0).any() or not pairs.outlet_id.isin(outlets.outlet_id).all():
            raise ValueError('Неизвестный ключ профиля товаров.')
        array[np.arange(len(array)),target_positions]=np.nan
        for j,sku in enumerate(skus.sku_id):
            columns[f'item_{value}_{sku}']=array[:,j]
    return pd.concat([result,pd.DataFrame(columns,index=result.index)],axis=1)
