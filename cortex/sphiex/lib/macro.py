from typing import Literal, get_args


REGIME_FEATURES = [
    # 宏观周期
    "m1m2_diff_mom_3m",
    "pmi_prev",
    "credit_prev",
    "ppi_prev",

    # 全球流动性、汇率、利率和估值
    "spread_percentile_252d",
    "usd_cny_mom_20d",
    "cn_10y_percentile_5y",
    "pe_500_percentile",

    # 市场流动性和情绪环境
    "turnover_percentile_252",
    "up_down_ratio_pct_252",
    "breadth_percentile_252",

    # 波动率期限结构
    "rv_5",
    "rv_25",
    "rv_75",

    # 价格位置
    "position_box_60",

    # 期现、风格和基本面
    "basis_percentile_252",
    "size_style_spread",
    "yoy_momentum_60",
]

PREDICT_FEATURES = [
    # Smart Money
    "main_flow_ratio",
    "main_flow_acceleration_5d",
    
    "oi_change_3d",
    # Sentiment Shock
    "price_ret_5d",
    "price_acc_5d",
    "basis_diff_3d",
    "basis_div_strength_3d",

    # Mean Reversion
    "breadth_div_intensity_pos",
    "exhaustion_intensity",
    "panic_reversal_score",

    # Trend Momentum
    "momentum_vol_adj_20",
    "gap_continuation",
    "style_momentum_slope_5",
]

# 交易与评分的稳定类别唯一来源；顺序沿用现有输入过滤列表。
TextualCategory = Literal[
    "domestic_macro", "external_shock", "systemic_risk",
    "domestic_policy", "global_liquidity",
]
TEXT_FEATURES = list(get_args(TextualCategory))
TEXTUAL_FEATURE_TYPES = frozenset(TEXT_FEATURES)
TEXTUAL_FEATURE_LABELS = {
    "domestic_macro": "国内宏观",
    "external_shock": "外部冲击",
    "systemic_risk": "系统性风险",
    "domestic_policy": "国内政策",
    "global_liquidity": "全球流动性",
}

# other 只供上游提取未归类事件；沿用现有五类过滤，不进入交易/评分类别。
TextualExtractionCategory = Literal[TextualCategory, "other"]


class TextualCategoryError(ValueError):
    """新的类别契约不接受该 TEXTUAL 引用；不自动重写历史类别。"""


def require_textual_category(value, *, field_name="feature"):
    if not isinstance(value, str) or value not in TEXTUAL_FEATURE_TYPES:
        allowed = ", ".join(TEXT_FEATURES)
        raise TextualCategoryError(
            f"{field_name} 必须填写稳定文本类别之一：{allowed}；收到 {value!r}。"
            "TF-ID只用于事件定位，可保留在observation/interpretation或used_features中，"
            "不能作为TEXTUAL的feature或feature_refs；旧类别不自动映射。")
    return value
