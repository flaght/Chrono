import pdb, os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from kdutils.macro import base_path
from kdutils.ttimes import get_dates
from kdutils.returns import fetch_spot_daily, create_chg, create_yields
from alphacopilot.calendars.api import advanceDateByCalendar


def load_data(begin_date, end_date, code, max_window):
    start_date = advanceDateByCalendar('china.sse', begin_date, '-4b')
    end_date1 = advanceDateByCalendar('china.sse', end_date,
                                      '{0}b'.format(max_window))
    pdb.set_trace()
    market_data = fetch_spot_daily(begin_date=start_date.strftime('%Y-%m-%d'),
                                   end_date=end_date1.strftime('%Y-%m-%d'),
                                   code=code)
    return market_data.sort_values(by=['trade_date'])


def create_returns(method):
    code = '000852'
    horizon_sets = [1, 2, 3, 5, 10, 15]
    begin_date, end_date = get_dates(method=method)
    market_data = load_data(begin_date=begin_date,
                            end_date=end_date,
                            code=code,
                            max_window=horizon_sets[-1]+10)

    chg_data = create_chg(market_data=market_data, name='close')
    res = []
    for horizon in horizon_sets:
        df = create_yields(data=chg_data.copy(), horizon=horizon)
        df.name = "nxt1_ret_{0}h".format(horizon)
        res.append(df)

    return_data = pd.concat(res, axis=1).reset_index()
    return_data = return_data[(return_data['trade_date'] >= begin_date)
                              & (return_data['trade_date'] <= end_date)]
    base_dir = os.path.join("records", "basic", method)
    os.makedirs(base_dir, exist_ok=True)
    output_file = os.path.join(base_dir, "return_data.feather")
    print(output_file)
    pdb.set_trace()
    return_data.reset_index(drop=True).to_feather(output_file)


if __name__ == '__main__':
    method = 'supple1'
    create_returns(method=method)
