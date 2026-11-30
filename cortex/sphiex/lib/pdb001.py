import pandas as pd
from lib.fes002 import build_feature_context as _build_feature_context
from lib.text001 import resolve_text_status, text_instruction


# 仅精确匹配已约定的绝对金额字段；沿用其现有的“亿”显示规则。
# 分位数、比值、变化率、成交数量及未知字段均不在此处推断单位。
_DISPLAY_SCALES = {
    'total_market_turnover': (1e8, '亿'),
}


class PromptDataBuilder:
    """
    负责将时序 DataFrame (pdata, rdata, tdata, memories)
    转化为结构化 Prompt 所需的标准 Markdown/Text 格式
    """

    @staticmethod
    def build_feature_context(pdata, rdata):
        """Build compact definitions from the columns actually supplied."""
        return _build_feature_context(rdata.columns, pdata.columns)

    @staticmethod
    def _format_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """规范日期；浮点数默认保留原尺度，仅明确映射的字段换算单位。"""
        res = df.copy()
        
        # 1. 规范 trade_date：去掉 00:00:00，仅保留 YYYY-MM-DD
        if 'trade_date' in res.columns:
            res['trade_date'] = pd.to_datetime(res['trade_date']).dt.strftime('%Y-%m-%d')
            # 确保 trade_date 排在第一列
            cols = ['trade_date'] + [c for c in res.columns if c != 'trade_date']
            res = res[cols]
            
        # 2. 格式化浮点数列
        for col in res.select_dtypes(include=['float', 'float64']).columns:
            # 不根据字段名子串或数值大小猜测金额，避免损坏分位数等因子。
            if col in _DISPLAY_SCALES:
                divisor, suffix = _DISPLAY_SCALES[col]
                res[col] = res[col].apply(
                    lambda x: f"{x/divisor:.2f}{suffix}" if pd.notnull(x) else "NaN")
            else:
                res[col] = res[col].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "NaN")
                
        return res

    @staticmethod
    def build_predictive_signals(pdata: pd.DataFrame) -> str:
        """1. 格式化候选预测特征时序 (pdata)"""
        if pdata.empty:
            return "【无预测特征数据】"
        df = PromptDataBuilder._format_dataframe(pdata)
        return df.to_markdown(index=False)

    @staticmethod
    def build_regime_features(rdata: pd.DataFrame) -> str:
        """2. 格式化环境状态特征时序 (rdata)"""
        if rdata.empty:
            return "【无环境状态数据】"
        df = PromptDataBuilder._format_dataframe(rdata)
        return df.to_markdown(index=False)

    @staticmethod
    def build_textual_events(tdata: pd.DataFrame, text_status=None) -> str:
        """3. 格式化文本事件脉络 (tdata)"""
        # 修改：文本状态，空数据默认缺失；确认无事件需显式 text_status。
        text_status = resolve_text_status([] if tdata is None or tdata.empty else [True], text_status)
        if tdata is None or tdata.empty:
            return text_instruction(text_status)
            
        df = tdata.copy()
        if 'trade_date' in df.columns:
            df['trade_date'] = pd.to_datetime(df['trade_date']).dt.strftime('%Y-%m-%d')
            
        lines = [text_instruction(text_status)]
        for trade_date, group in df.groupby('trade_date', sort=True):
            lines.append(f"### 📅 交易日: {trade_date}")
            for _, row in group.iterrows():
                fid = row.get('feature_id', 'TF-UNKNOWN')
                ftype = row.get('feature_type', 'macro')
                scope = row.get('affected_scope', 'market')
                imp = row.get('importance', 3)
                status = row.get('status', 'confirmed')
                digest = row.get('digest', '')
                
                lines.append(
                    f"- **[{fid}]** `[{ftype} | {scope}]` ★重要度:{imp} 状态:{status}\n"
                    f"  > **事件简要**: {digest}"
                )
            lines.append("")
            
        return "\n".join(lines)
    
    @staticmethod
    def build_retrieved_memories(memories: list) -> str:
        """
        4. 格式化召回的历史案例记忆 (memories -> 历史先验列表)
        """
        if not memories or len(memories) == 0:
            return "【无历史案例记忆 (处于 Zero-Shot 盲测模式)】"
            
        lines = []
        for i, mem in enumerate(memories):
            mem_id = mem.get("memory_id", f"MEM-{i+1:03d}")
            sim = mem.get("similarity", 0.0)
            features = ", ".join(mem.get("key_features", []))
            exp = mem.get("revised_experience", "")
            adj = mem.get("recommended_adjustment", "")
            direction = mem.get("implied_direction", "FLAT")
            status = mem.get("validation_status", "UNVALIDATED")
            
            lines.append(
                f"#### 🔹 [记忆ID: {mem_id}] (相似度: {sim:.2f} | 状态: {status})\n"
                f"- **核心特征标签**: `{features}`\n"
                f"- **历史经验指向**: `{direction}`\n"
                f"- **复盘经验总结**: {exp}\n"
                f"- **策略应对建议**: {adj}\n"
            )
        return "\n".join(lines)
