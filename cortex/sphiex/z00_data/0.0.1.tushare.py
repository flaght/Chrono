import pandas as pd
import pdb, os
from kdutils.dolphindb1 import DolphinDBAdapter

from dotenv import load_dotenv

load_dotenv()

data_client = DolphinDBAdapter(uri=os.environ['DDB_URL'])


def news():
    dt = pd.read_csv(
        "/workspace/worker/pj/Chrono/cortex/sphiex/records/data/ori/v2_2/news_7f5f48256ecc4737bdafae958646877de42e3cd660f06743.csv"
    )
    pdb.set_trace()
    dt['date'] = pd.to_datetime(dt['datetime']).dt.strftime('%Y-%m-%d')
    #dt[dt['date'] >= '2026-08-14'].sort_values(by=['datetime'])
    data_client.refresh_data(method='full',
                             table_name='news',
                             db_name='feed_daily',
                             total_data=dt)
    return dt


def cctv_news():
    dt = pd.read_csv(
        "/workspace/worker/pj/Chrono/cortex/sphiex/records/data/ori/v2_2/cctv_news_7f5f48256ecc4737bdafae958646877de42e3cd660f06743.csv"
    )
    dt['date'] = pd.to_datetime(dt['date'].astype(str), format='%Y%m%d')
    dt = dt[dt['date'] >= '2026-08-14'].sort_values(by=['date'])
    data_client.refresh_data(method='full',
                             table_name='cctv_news',
                             db_name='feed_daily',
                             total_data=dt)
    return dt

if __name__ == '__main__':
    #cctv_dt1 = cctv_news()
    news()
