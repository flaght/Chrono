"""Versioned input semantics. No raw data, signal scores or acceptance gates."""
from copy import deepcopy

FEATURE_DEFINITIONS_VERSION = 'sphiex-feature-definitions-v2'

# Shared with the existing normalization implementation and its callers.
PREDICT_TRANSFORM = {
    'method': 'roll_zscore', 'window_rows': 5, 'include_current_row': True,
    'std_ddof': 1, 'std_floor': 1e-8, 'clip_z_min': -3,
    'clip_z_max': 3, 'scale_divisor': 3,
}

# Full metadata stays in code/snapshots; only meaning + boundary is rendered.
FEATURE_SPECS = {
    'position_box_60': {
        'layer': 'REGIME', 'raw_unit': 'dimensionless_range_position',
        'meaning': '60期价格箱体相对位置，通常为0–1',
        'boundary': '非资金仓位或历史排名，低值不证明见底',
        'formula': '(close - low_60) / (high_60 - low_60 + 1e-9)',
        'source': 'features/regime/price_feature.py:_create_price_position',
    },
    'basis_percentile_252': {
        'layer': 'REGIME', 'raw_unit': 'percentile_0_1',
        'meaning': '基差比值的252期滚动历史排名，0–1',
        'boundary': '非升水幅度、看多概率或多头预期证明',
        'formula': 'rank_pct((futures - spot) / spot, window=252, min_periods=60)',
        'source': 'features/regime/price_feature.py:_create_basis',
    },
    'yoy_momentum_60': {
        'layer': 'REGIME', 'raw_unit': 'UNKNOWN: inherits niAttrPYoy scale',
        'meaning': '成分股加权净利润同比增速的60期差值，单位未确认',
        'boundary': '非当前同比增速本身或价格动量',
        'formula': 'weighted_yoy.diff(60)',
        'source': 'features/regime/fundamental_feature.py:_create_fundamental_growth',
    },
    'rv_5': {
        'layer': 'REGIME', 'raw_unit': 'annualized_volatility_decimal',
        'meaning': '五期日简单收益率的年化实现波动率，小数口径',
        'boundary': '不识别方向或冲击来源；超阈值仅可表示已声明的风险约束触发',
        'formula': 'close.pct_change().rolling(5).std(ddof=1) * sqrt(252)',
        'source': 'features/regime/volatility_feature.py:_create_realized_volatility',
    },
    'main_flow_ratio': {
        'layer': 'PREDICT', 'raw_unit': 'ratio; source currency scales unconfirmed',
        'meaning': '成分股主力净流入额合计除以成交额合计',
        'boundary': '是比值而非资金金额',
        'formula': 'sum(mainFlow) / (sum(turnoverValue) + 1e-9)',
        'source': 'features/predict/smart_money.py:_create_smart_money_flow',
    },
    'main_flow_acceleration_5d': {
        'layer': 'PREDICT', 'raw_unit': 'difference_of_summed_flow_ratios',
        'meaning': '资金比值五期滚动和的三期差值',
        'boundary': '非资金金额的严格二阶导',
        'formula': 'main_flow_ratio.rolling(5, min_periods=2).sum().diff(3)',
        'source': 'features/predict/smart_money.py:_create_smart_money_flow',
    },
    'oi_change_3d': {
        'layer': 'PREDICT', 'raw_unit': 'relative_change_decimal',
        'meaning': '选定期货合约集聚合持仓量的三期变化率',
        'boundary': '非持仓水平或投资者净多空',
        'formula': 'selected_contracts_aggregated_openint.pct_change(3)',
        'source': 'features/predict/smart_money.py:_create_smart_position_change',
        'aggregation': 'contracts appearing in main_data.symbol over the query interval',
    },
    'price_ret_5d': {
        'layer': 'PREDICT', 'raw_unit': 'simple_return_decimal',
        'meaning': '收盘价五期简单收益率',
        'boundary': '非对数收益，也不证明窗口内每天上涨',
        'formula': 'close.pct_change(5)',
        'source': 'features/predict/sentiment_shock.py:_create_valuation_shock',
    },
    'price_acc_5d': {
        'layer': 'PREDICT', 'raw_unit': 'difference_of_decimal_returns',
        'meaning': '原始五期收益率的两期差值',
        'boundary': '非价格的严格二阶导；正值也可能对应负收益收窄',
        'formula': 'close.pct_change(5).diff(2)',
        'source': 'features/predict/sentiment_shock.py:_create_valuation_shock',
    },
    'basis_diff_3d': {
        'layer': 'PREDICT', 'raw_unit': 'difference_of_basis_ratios',
        'meaning': '原始基差比值的三期差值',
        'boundary': '非当前绝对升贴水',
        'formula': '((futures - spot) / spot).diff(3)',
        'source': 'features/predict/sentiment_shock.py:_create_hf_basis_sentiment',
    },
    'basis_div_strength_3d': {
        'layer': 'PREDICT', 'raw_unit': 'product_of_ratios',
        'meaning': '负的现货三期收益率乘以基差比值三期差值',
        'boundary': '乘积符号不能唯一确定两个分量的符号',
        'formula': '-spot.pct_change(3) * basis_pct.diff(3)',
        'source': 'features/predict/sentiment_shock.py:_create_hf_basis_sentiment',
    },
    'style_momentum_slope_5': {
        'layer': 'PREDICT', 'raw_unit': 'difference_of_decimal_returns',
        'meaning': '目标指数与沪深300的五期收益率差，再减该差值的五期均值',
        'boundary': '非已跑赢或价格上涨的证明',
        'formula': 'spread = target.pct_change(5) - hs300.pct_change(5); spread - spread.rolling(5).mean()',
        'source': 'features/predict/trend_momentum.py:_create_style_rotation_momentum',
    },
}


# Only definition lookup aliases: never rename data columns, values or records.
FEATURE_NAME_ALIASES = {
    'position_box': 'position_box_60',
    'main_flow_acceleration': 'main_flow_acceleration_5d',
    'basis_div_strength': 'basis_div_strength_3d',
    'style_momentum_slope': 'style_momentum_slope_5',
}


def _feature_columns(columns):
    return list(dict.fromkeys(str(c) for c in columns
                              if str(c) not in {'trade_date', 'code'}))


def columns_from_markdown(table):
    """Read only column names, never calculate or validate numeric sequences."""
    for line in (table or '').splitlines():
        if line.strip().startswith('|'):
            return _feature_columns(c.strip() for c in line.strip().strip('|').split('|'))
    return []


def ensure_feature_definitions(template, *, include_provenance=False):
    """Attach the same input block for legacy templates; v6 templates already contain it."""
    prefix = ''
    if '{feature_definitions}' not in template:
        prefix += '<feature_definitions>\n{feature_definitions}\n</feature_definitions>\n'
    if include_provenance and '{feature_definitions_provenance}' not in template:
        prefix += '特征说明来源：{feature_definitions_provenance}\n'
    return prefix + template


def build_feature_context(regime_columns=(), predict_columns=(), *,
                          origin='current_prediction'):
    regime_columns = _feature_columns(regime_columns)
    predict_columns = _feature_columns(predict_columns)
    selected = {}
    for canonical_name, spec in FEATURE_SPECS.items():
        columns = regime_columns if spec['layer'] == 'REGIME' else predict_columns
        for input_name in columns:
            if FEATURE_NAME_ALIASES.get(input_name, input_name) == canonical_name:
                entry = deepcopy(spec)
                if input_name != canonical_name:
                    entry['canonical_name'] = canonical_name
                selected[input_name] = entry
    lines = ['【数据口径】', '“期”按计算输入行计。']
    if predict_columns:
        t = PREDICT_TRANSFORM
        lines += [
            f'本次PREDICT表为{t["window_rows"]}期滚动Z-score截断至[{t["clip_z_min"]},{t["clip_z_max"]}]后除以{t["scale_divisor"]}的值。',
            '正负仅表示原始因子相对自身滚动均值的位置，不代表原始因子正负；跨日基准不同，标准化值上升不能直接证明原始量持续增长。',
            '以下PREDICT定义描述标准化前的计算对象，不表示已提供raw值。',
        ]
    if regime_columns:
        lines.append('REGIME未做PREDICT这层额外标准化，但字段本身可能是位置比例、排名或差值。')
    if any(name in FEATURE_NAME_ALIASES for name in selected):
        lines.append('别名只用于查找说明；引用数值时保留输入表字段名，不改写、合并或比较新旧列的数值。')
    for layer in ('REGIME', 'PREDICT'):
        entries = [(name, spec) for name, spec in selected.items() if spec['layer'] == layer]
        if entries:
            lines.append('【' + layer + ('：定义均指标准化前' if layer == 'PREDICT' else '') + '】')
            grouped = {}
            for input_name, spec in entries:
                canonical_name = spec.get('canonical_name', input_name)
                group = grouped.setdefault(canonical_name, {'names': [], 'spec': spec})
                group['names'].append(input_name)
            for canonical_name, group in grouped.items():
                label = ' / '.join(group['names'])
                if len(group['names']) == 1 and group['names'][0] != canonical_name:
                    label += f'（现名：{canonical_name}）'
                spec = group['spec']
                lines.append(f'- {label}：{spec["meaning"]}；{spec["boundary"]}。')
    if any(spec.get('canonical_name', name) in ('basis_percentile_252', 'basis_diff_3d', 'basis_div_strength_3d')
           for name, spec in selected.items()):
        lines.append('基差比值指：(期货价格−现货价格)/现货价格。')
    return {
        'version': FEATURE_DEFINITIONS_VERSION,
        'origin': origin,
        'text': '\n'.join(lines),
        'regime_columns': regime_columns,
        'predict_columns': predict_columns,
        'predict_transform': deepcopy(PREDICT_TRANSFORM) if predict_columns else None,
        'raw_values_provided': False,
        'selected_definitions': selected,
    }


def resolve_reviewer_feature_context(regime_table, predict_table, frozen=None):
    if frozen is not None:
        if not isinstance(frozen, dict) or not isinstance(frozen.get('text'), str) or not frozen['text'].strip():
            raise ValueError('feature_context 必须包含非空的冻结 text')
        return deepcopy(frozen), '使用预测快照中冻结的特征说明，不按当前字典重新生成。'
    context = build_feature_context(columns_from_markdown(regime_table),
                                    columns_from_markdown(predict_table),
                                    origin='reconstructed_current')
    return context, '原快照未记录特征说明；以下按当前定义及当前提供表头重建，不代表Trader当时已收到这些说明。'
