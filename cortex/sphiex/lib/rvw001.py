"""训练归因与导出预测复盘共用的 Reviewer 流程。"""
import json,pdb
from lib.fes002 import (resolve_reviewer_feature_context,
                               ensure_feature_definitions)

from lib.text001 import validate_text_reflection, UNAVAILABLE


def build_reviewer_params(
        trade_date: str,
        ticker: str,
        name: str,
        holding_period: str,
        regime_str: str,
        predictive_str: str,
        textual_str: str,
        trader_output_dict: dict,
        fwd_ret: float,
        post_t_summary: str = "T+1至T+2持有期内按既定行情结算完成，无额外重大数据修正。",
        feature_context=None) -> dict:
    """
    根据 Trader 预测和真实结算收益，自动计算冻结标签并生成 Reviewer params
    """
    # 确定性计算结算标签 (阈值设定为 ±0.5%)
    theta = 0.005
    if fwd_ret >= theta:
        actual_direction = "UP"
    elif fwd_ret <= -theta:
        actual_direction = "DOWN"
    else:
        actual_direction = "FLAT"

    pred_dir = trader_output_dict.get("predict_direction", "FLAT")
    pred_conf = trader_output_dict.get("confidence", 0.5)

    if pred_dir == "FLAT":
        prediction_outcome = "FLAT_CORRECT" if actual_direction == "FLAT" else "FLAT_MISSED"
    elif actual_direction == "FLAT":
        prediction_outcome = "NEUTRAL"
    else:
        prediction_outcome = "WIN" if pred_dir == actual_direction else "LOSS"

    # 评估置信度是否过度自信
    if prediction_outcome == "LOSS" and pred_conf >= 0.7:
        confidence_assessment = "OVERCONFIDENT"
    elif prediction_outcome == "WIN" and pred_conf <= 0.4:
        confidence_assessment = "UNDERCONFIDENT"
    else:
        confidence_assessment = "JUSTIFIED"

    context, provenance = resolve_reviewer_feature_context(
        regime_str, predictive_str, feature_context)
    return {
        "feature_definitions": context["text"],
        "feature_definitions_provenance": provenance,
        "feature_context": context,
        "case_id":
        f"CASE-{ticker.split()[0]}-{trade_date}",
        "ticker":
        ticker,
        "name":
        name,
        "prediction_time":
        f"{trade_date} 15:00:00",
        "holding_period":
        holding_period,
        "snapshot_version":
        "v1.0.0",
        "label_thresholds_and_version":
        "Policy: v1.0, Threshold: ±0.5%",
        "regime_features_time_series":
        regime_str,
        "predictive_signals_time_series":
        predictive_str,
        "pre_t_textual_events_data":
        textual_str,
        "pre_prediction_json":
        json.dumps(trader_output_dict, ensure_ascii=False, indent=2),
        "fwd_ret":
        f"{fwd_ret:+.2%}",
        "actual_direction":
        actual_direction,
        "prediction_outcome":
        prediction_outcome,
        "confidence_assessment":
        confidence_assessment,
        "post_t_market_and_event_data":
        post_t_summary
    }


async def generate_with_semaphore(agent_instance,
                                  trade_time,
                                  semaphore,
                                  human_message,
                                  params_dict,
                                  schema_cls,
                                  key_name='events'):
    async with semaphore:
        print(f"[{agent_instance.name}] 获取到并发许可，开始极速发散推演...")
        try:
            result = await agent_instance.agenerate_message(
                human_message=(ensure_feature_definitions(
                    human_message, include_provenance=True)
                    if "feature_definitions" in params_dict else human_message),
                params=params_dict,
                response_schema=schema_cls)
            output = result.model_dump()
            # 修改：文本状态，反思输出在保存前校验。
            if "文本通道状态：UNAVAILABLE" in params_dict.get("pre_t_textual_events_data", ""):
                validate_text_reflection(output, UNAVAILABLE)
            output['name'] = agent_instance.name
            output['trade_time'] = trade_time
            return {"output": output, "status": 0, "input": params_dict}
        except Exception as e:
            print(f"❌ [{agent_instance.name}] 生成期间发生错误: {e}")
            return {"output": "", "status": -1}


async def create_train_agent():
    from dotenv import load_dotenv

    load_dotenv()
    from lib.agt001 import create_agent

    llm_name = 'glm_4001'#'deepseek_4001'  ## 指定大模型 包括地址 参数 都存储在对应字典
    #llm_name = 'ollama_1001'
    vector_name = 'embedding_10002'  ##  指定嵌入模型  包括地址 参数 都存储在对应字典
    persona_name = 'quant_fusion_reviewer_10002'
    thoughts_name = 'fusion_reviewer_user_100002'
    agent_name = "reflection1"
    agent_title = "交易反思者"
    vector_provider = 'fassis'
    agent, thoughts1 = await create_agent(llm_name=llm_name,
                                          vector_name=vector_name,
                                          persona_name=persona_name,
                                          thoughts_name=thoughts_name,
                                          agent_name=agent_name,
                                          agent_title=agent_title,
                                          category="diver")
    return agent, thoughts1, thoughts_name


