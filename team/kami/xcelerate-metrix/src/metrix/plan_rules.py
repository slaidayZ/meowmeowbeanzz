"""Наблюдаемый ритм отгрузок и экономическая граница партии, без будущих ответов."""
import numpy as np
import pandas as pd


def existing_item_status(shipments, history_end):
    end = pd.Timestamp(history_end)
    ship = shipments.copy()
    ship['date'] = pd.to_datetime(ship.date)
    ship = ship[ship.date.le(end)]
    sales = ship[ship.doc_type.eq('отгрузка') & ship.units.gt(0)]
    stats = sales.groupby(['outlet_id', 'sku_id']).agg(
        first=('date', 'min'), last=('date', 'max'), gross_units=('units', 'sum'))
    stats['net_units'] = ship.groupby(['outlet_id', 'sku_id']).units.sum().reindex(stats.index).clip(lower=0)
    dates = sales[['outlet_id', 'sku_id', 'date']].drop_duplicates().sort_values(['outlet_id', 'sku_id', 'date'])
    dates['gap'] = dates.groupby(['outlet_id', 'sku_id']).date.diff().dt.days
    stats['usual_gap'] = dates.groupby(['outlet_id', 'sku_id']).gap.median().reindex(stats.index).fillna(21)
    stats['days_without_order'] = (end-stats['last']).dt.days
    stats['pause_limit_days'] = np.maximum(70, 3*stats.usual_gap)
    stats['units'] = stats.net_units*30/((end-stats['first']).dt.days+1)
    stats['action'] = np.where(stats.days_without_order > stats.pause_limit_days, 'do_not_sell', 'current')
    stats['reason'] = np.where(stats.action.eq('do_not_sell'),
        'Пауза дольше обычного ритма: проверить остатки до следующей поставки',
        'Оценка по истории отгрузок с учётом возвратов')
    stats.loc[stats.action.eq('do_not_sell'), 'units'] = 0.
    return stats


def weak_pack(units_per_month, min_pack):
    return 2*np.asarray(units_per_month) < np.asarray(min_pack)


def empirical_pack_risk(predicted, min_pack, log_residuals):
    quantities = np.maximum(0, np.expm1(np.log1p(np.asarray(predicted))[:,None] + np.asarray(log_residuals)[None,:]))
    return weak_pack(quantities, np.asarray(min_pack)[:,None]).mean(axis=1)
