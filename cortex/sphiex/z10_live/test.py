from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()


from kdutils.macro import base_path
from features.predict.sentiment_shock import SentimentShock
from features.regime.price_feature import PriceFeature
from jdw import DBAPI


DAY = "2026-10-26"
SPOT_CODE = "000852"
FUT_OBJECT = "IM"


def show_df(title, df, columns=None):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    if df is None or df.empty:
        print("EMPTY")
        return

    if columns:
        columns = [c for c in columns if c in df.columns]
        df = df[columns]

    print(df.to_string(index=False))


# ------------------------------------------------------------------
# 1. 检查保存到 basic/normal 的实际字段
# ------------------------------------------------------------------

day_root = Path(base_path) / "live" / "temp" / DAY
basic_root = day_root / "basic"
normal_root = day_root / "normal"

predict_basic_path = basic_root / "predict_data.feather"
regime_basic_path = basic_root / "regime_data.feather"
predict_normal_path = normal_root / "predict_data.feather"
regime_normal_path = normal_root / "regime_data.feather"

print("base_path:", base_path)
print("day_root:", day_root)

for path in [
    predict_basic_path,
    regime_basic_path,
    predict_normal_path,
    regime_normal_path,
]:
    print(path, "exists =", path.exists())


predict_basic = pd.read_feather(predict_basic_path)
regime_basic = pd.read_feather(regime_basic_path)
predict_normal = pd.read_feather(predict_normal_path)
regime_normal = pd.read_feather(regime_normal_path)

for df in [
    predict_basic,
    regime_basic,
    predict_normal,
    regime_normal,
]:
    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"])


show_df(
    "A. Predict basic 原始基差字段",
    predict_basic.tail(10),
    [
        "trade_date",
        "basis_pct",
        "basis_diff_3d",
        "basis_div_strength",
    ],
)

show_df(
    "B. Predict normal：实际送给 LLM 的标准化字段",
    predict_normal.tail(10),
    [
        "trade_date",
        "basis_diff_3d",
        "basis_div_strength",
    ],
)

show_df(
    "C. Regime basic 原始基差和历史分位",
    regime_basic.tail(10),
    [
        "trade_date",
        "basis_pct",
        "basis_percentile_252",
    ],
)

show_df(
    "D. Regime normal：实际送给 LLM 的字段",
    regime_normal.tail(10),
    [
        "trade_date",
        "basis_percentile_252",
    ],
)


# ------------------------------------------------------------------
# 2. 对2026-10-26的特征作明确解释
# ------------------------------------------------------------------

p_raw_day = predict_basic[
    predict_basic["trade_date"].dt.strftime("%Y-%m-%d") == DAY
]

p_norm_day = predict_normal[
    predict_normal["trade_date"].dt.strftime("%Y-%m-%d") == DAY
]

r_raw_day = regime_basic[
    regime_basic["trade_date"].dt.strftime("%Y-%m-%d") == DAY
]

print("\n" + "=" * 100)
print("E. 2026-10-26 特征语义判断")
print("=" * 100)

if not p_raw_day.empty and "basis_pct" in p_raw_day.columns:
    raw_basis = float(p_raw_day.iloc[-1]["basis_pct"])

    print(f"Predict 原始 basis_pct = {raw_basis:.8f}")
    print(f"Predict 原始 basis_pct = {raw_basis:.4%}")

    if raw_basis > 0:
        print("结论：Predict 使用的期货价格高于现货，属于升水。")
    elif raw_basis < 0:
        print("结论：Predict 使用的期货价格低于现货，属于贴水。")
    else:
        print("结论：期现平水。")
else:
    print("Predict basic 中没有找到当天原始 basis_pct。")


if not p_norm_day.empty:
    diff_scaled = float(p_norm_day.iloc[-1]["basis_diff_3d"])
    div_scaled = float(p_norm_day.iloc[-1]["basis_div_strength"])

    print()
    print(f"标准化 basis_diff_3d = {diff_scaled:.6f}")
    print(
        "近似对应标准差位置 = "
        f"{diff_scaled * 3:.6f} sigma（未触发clip时）"
    )

    print(f"标准化 basis_div_strength = {div_scaled:.6f}")
    print(
        "近似对应标准差位置 = "
        f"{div_scaled * 3:.6f} sigma（未触发clip时）"
    )

    print(
        "注意：以上两个数是标准化相对位置，"
        "不是基差百分比，也不能单独判断升水或贴水。"
    )


if not r_raw_day.empty:
    regime_basis = r_raw_day.iloc[-1].get("basis_pct")
    regime_pct = r_raw_day.iloc[-1].get("basis_percentile_252")

    print()
    print(f"Regime 原始 basis_pct = {regime_basis}")
    print(f"Regime basis_percentile_252 = {regime_pct}")

    if pd.notna(regime_basis):
        print(
            "Regime升贴水判断：",
            "升水" if regime_basis > 0 else "贴水" if regime_basis < 0 else "平水",
        )

    print(
        "basis_percentile_252 只表示历史排名，"
        "必须结合原始 basis_pct 正负判断升贴水。"
    )


# ------------------------------------------------------------------
# 3. 查询行情源：当天所有IM合约
# ------------------------------------------------------------------

engine = DBAPI.FetchEngine.create_engine("kd")
factory = DBAPI.CustomizeFactory(engine)
names = factory.name(name="market_fut")

clauses = [
    names.trade_date >= DAY,
    names.trade_date <= DAY,
    names.contractObject == FUT_OBJECT,
]

all_futures = factory.custom(
    name="market_fut",
    clause_list=clauses,
    columns=[
        "trade_date",
        "code",
        "contractObject",
        "closePrice",
        "turnoverVol",
        "openInt",
    ],
)

shock = SentimentShock(code=SPOT_CODE)

spot = shock.fetch_spot_daily(
    begin_date=DAY,
    end_date=DAY,
    code=SPOT_CODE,
)

selected_by_current_code = shock.fetch_fut_daily(
    begin_date=DAY,
    end_date=DAY,
    fut_code=FUT_OBJECT,
)

show_df(
    "F. 现货指数行情",
    spot,
    [
        "trade_date",
        "code",
        "close",
    ],
)

if not spot.empty and not all_futures.empty:
    spot_close = float(spot.iloc[-1]["close"])

    all_futures = all_futures.copy()
    all_futures["basis_points"] = (
        all_futures["closePrice"] - spot_close
    )
    all_futures["basis_pct"] = (
        all_futures["closePrice"] - spot_close
    ) / spot_close
    all_futures["basis_state"] = all_futures["basis_pct"].apply(
        lambda x: "升水" if x > 0 else "贴水" if x < 0 else "平水"
    )

    all_futures = all_futures.sort_values(
        ["turnoverVol", "openInt"],
        ascending=False,
    )

show_df(
    "G. 当天所有IM合约及其真实期现基差",
    all_futures,
    [
        "trade_date",
        "code",
        "contractObject",
        "closePrice",
        "turnoverVol",
        "openInt",
        "basis_points",
        "basis_pct",
        "basis_state",
    ],
)

show_df(
    "H. 当前 SentimentShock.fetch_fut_daily() 实际选中的合约",
    selected_by_current_code,
    [
        "trade_date",
        "code",
        "fut_close",
    ],
)


# ------------------------------------------------------------------
# 4. 按成交量和持仓量识别真正主力合约
# ------------------------------------------------------------------

if not all_futures.empty:
    volume_main = all_futures.sort_values(
        "turnoverVol",
        ascending=False,
    ).iloc[0]

    oi_main = all_futures.sort_values(
        "openInt",
        ascending=False,
    ).iloc[0]

    print("\n" + "=" * 100)
    print("I. 主力合约比较")
    print("=" * 100)

    print(
        "按成交量主力：",
        volume_main["code"],
        "close =",
        volume_main["closePrice"],
        "basis_pct =",
        f"{volume_main['basis_pct']:.4%}",
        volume_main["basis_state"],
    )

    print(
        "按持仓量主力：",
        oi_main["code"],
        "close =",
        oi_main["closePrice"],
        "basis_pct =",
        f"{oi_main['basis_pct']:.4%}",
        oi_main["basis_state"],
    )

    if not selected_by_current_code.empty:
        selected_code = selected_by_current_code.iloc[-1]["code"]

        print("当前代码选中合约：", selected_code)

        if selected_code != volume_main["code"]:
            print("警告：当前代码选择的不是成交量最大的主力合约。")

        if selected_code != oi_main["code"]:
            print("警告：当前代码选择的不是持仓量最大的主力合约。")


# ------------------------------------------------------------------
# 5. 检查 Regime 使用的复权连续合约
# ------------------------------------------------------------------

price_feature = PriceFeature(code=SPOT_CODE)

adjusted_future = price_feature.fetch_feature_daily(
    begin_date=DAY,
    end_date=DAY,
    code=FUT_OBJECT,
)

show_df(
    "J. Regime PriceFeature 使用的复权连续合约",
    adjusted_future,
    [
        "trade_date",
        "code",
        "symbol",
        "close",
        "factor",
    ],
)

if not adjusted_future.empty and not spot.empty:
    adjusted_close = float(adjusted_future.iloc[-1]["close"])
    spot_close = float(spot.iloc[-1]["close"])
    adjusted_basis = (adjusted_close - spot_close) / spot_close

    print()
    print(f"复权连续合约 close = {adjusted_close:.6f}")
    print(f"现货指数 close = {spot_close:.6f}")
    print(f"复权连续价格计算的 basis_pct = {adjusted_basis:.4%}")
    print(
        "注意：如果 factor != 1，"
        "该复权价格不能直接用于判断真实升贴水。"
    )