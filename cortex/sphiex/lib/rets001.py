"""共享指数行情查询和前瞻对数收益计算，供特征与预测结算使用。"""
import numpy as np


def fetch_spot_daily(begin_date, end_date, code):
    from dotenv import load_dotenv
    from alphacopilot.api.data import DDBAPI, ddb_tools

    load_dotenv()
    cusomize_api = DDBAPI.cusomize_api()
    clause_list1 = ddb_tools.to_format('Code', 'in', [code])
    clause_list2 = ddb_tools.to_format(
        'date', '<=', ddb_tools.convert_date(end_date.replace('-', '.')))

    clause_list3 = ddb_tools.to_format(
        'date', '>=', ddb_tools.convert_date(begin_date.replace('-', '.')))
    results = cusomize_api.custom(
        table='index_market',
        columns=[
            'date', 'Code', 'openIndex', 'highestIndex', 'lowestIndex',
            'closeIndex', 'turnoverVol', 'turnoverValue'
        ],
        clause_list=[clause_list1, clause_list2, clause_list3],
        format_data=1,
        db_path='tl_daily')
    results.rename(columns={
        'date': 'trade_date',
        'Code': 'code',
        'openIndex': 'open',
        'highestIndex': 'high',
        'lowestIndex': 'low',
        'closeIndex': 'close',
        'turnoverVol': 'volume',
        'turnoverValue': 'value'
    },
                   inplace=True)
    return results


def log_return(entry_price, exit_price):
    """简单价格比的对数收益；同时支持标量和 pandas 价格矩阵。"""
    return np.log(exit_price / entry_price)


def create_chg(market_data, name='vwap'):
    pricep = market_data.set_index(['trade_date', 'code'])[name].unstack()
    pre_pricep = pricep.shift(1)
    ret_v2v = log_return(pre_pricep, pricep)
    yields_data = ret_v2v.shift(-2)
    yields_data = yields_data.stack()
    yields_data.name = 'chg_pct'
    return yields_data.reset_index()


def create_yields(data, horizon, offset=0):
    df = data.copy()
    df.set_index("trade_date", inplace=True)
    ## chg为log收益
    df['nxt1_ret'] = df['chg_pct']
    df = df.groupby("code").rolling(
        window=horizon, min_periods=1)['nxt1_ret'].sum().groupby(level=0)
    df = df.shift(0).unstack().T.shift(-(horizon + offset - 1)).stack(
        dropna=False)
    df.name = 'nxt1_ret'
    return df

