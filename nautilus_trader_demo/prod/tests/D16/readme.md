# D16 标准数据目录与回放：Live 历史输入与回测复用

整理日期：2026-12-07；补充确认：2026-12-08。状态：存储、加载及组件分工已确认，尚未实施；部署 SDK 的完整接线仍需运行核验。

流程定位：主流程节点 **F02、F03、F10**；关联 **F01、F04、F06**，预热接续衔接 **D15**。[查看总流程图](00_TRADING_BACKTEST_OVERVIEW_2026-12-06.md#总流程图)／[查看节点对照](00_TRADING_BACKTEST_OVERVIEW_2026-12-06.md#流程节点对照)。本项属于通用行情输入及回放能力，不新增数据平台或服务。

## 目的与当前问题

Live 与回测共用标准数据类型、文件资料语义和策略计算规则：一分钟 Bar 做策略计算，真实合约 Tick 做执行报价及回测盘口／撮合。参考资料采用文件输入，实时行情及明确推送的流式特征使用流接口；订单、成交和连接回报仍使用 NT 事件机制。

确认主路径为：原始行情按需转换成 NT 标准数据并存入 ParquetDataCatalog，正式回测通过 BacktestNode 分批加载；合约定义也使用原生 Catalog，业务参考资料使用普通文件。不要求先完成全部历史数据迁移，不新增数据平台或服务。

## 三类数据的存储与加载

| 数据 | 存储方式 | 加载及使用 |
| --- | --- | --- |
| 真实合约原始分钟 Bar、报价 Tick、真实逐笔成交 | NT Bar／QuoteTick／TradeTick，通过 ParquetDataCatalog 保存 | Live 用作历史预热来源；回测由 BacktestNode 按类型、合约和时间分批读取。实时行情直接经 DataClient 接入，不先落盘再处理 |
| NT 已表达的合约属性 | FuturesContract／OptionContract 等 Instrument，通过同一类 Catalog 保存 | 包括合约 ID、交易所、乘数、价格及数量精度、最小变动价位、到期日等；经原生合约加载路径进入 Cache，供策略、风控和执行查询 |
| 业务参考资料 | 普通 Parquet 表；既有适用 Feather 文件可在来源适配阶段继续读取 | 包括复权因子、昨日成交量／持仓量统计、交易日历，以及需要保存的角色／换月结果等；框架加载后按当前时钟查询可用且生效的记录 |
| 策略参数、文件路径及运行配置 | JSON／YAML | 启动装配时加载，不包装成行情事件 |

普通 Parquet 文件与 ParquetDataCatalog 不是同一个接口：底层文件格式可以相同，只有符合 NT 类型、Schema 和目录布局的数据才通过原生 Catalog 读写。因子文件不会因为扩展名是 Parquet 就自动变成 NT 标准数据。

合约属性以原生模型为主；模型未覆盖的业务字段及按时点变化的资料保留在配套参考文件，不能有损丢弃。Cache 保存运行时所需对象，不充当因子文件仓库或全部历史版本数据库。

D13 已确认的四角色仍由 Actor 根据当时可见的合约、昨日统计和日历等文件计算；保存角色输出不意味着改用事后最终主力表替代该规则。外部累计因子与原生换月参考价的含义继续按 D13 核对，本项不新增复权方式。

## 原生组件职责

| 组件 | 本项职责 | 边界 |
| --- | --- | --- |
| ParquetDataCatalog | 标准行情和合约定义的持久化、按类型／标识／时间查询 | 不是运行时订阅分发器；不自动管理任意因子表，也不替代来源、覆盖及版本校验 |
| BacktestNode | 装配回测；加载所需合约；按 BacktestDataConfig 查询标准行情，通过 chunk_size 分批推进回测 | 分批调度入口，不用于 Live 实时接收；未设置 chunk_size 时为一次性加载 |
| DataEngine | 处理运行时行情及合约数据、管理订阅／聚合／历史请求，并经消息总线分发；配置 Catalog 后可将其作为历史来源 | 不负责扫描任意业务文件，也不承担 BacktestNode 的分批调度；原生连续期货组件接收适配后的换月资料，不自动解析因子文件 |
| Cache | 保存当前运行所需合约及已配置保留的行情等对象，提供统一查询入口 | 不是磁盘 Catalog，也不承诺保存全量历史；本项不将业务参考表强制塞入 Cache |
| BacktestEngine | 推进历史时间，驱动 DataEngine、策略及模拟执行／撮合 | 与 DataEngine 分工；行情目录不替代订单、持仓、资金及必要业务状态恢复 |

BacktestNode 原生路径使用 DataBackendSession 查询并按 ts_init 归并多路数据，随后分批 add_data → run(streaming=True) → clear_data，最后 end。清理的是批次输入，不是每批重新初始化策略、EMA、订单或持仓；但策略缓存和交易状态仍会增长，chunk_size 不等于整个进程的固定内存上限。

## 已确认的整体流程与数据使用边界

```text
原始 CSV／Feather／Parquet／已有 prepared
（DDB 等已有来源如仍使用，在上游离线导出，不作为本项新增运行依赖）
                 ↓ 转换、校验及来源关联
       NT 标准行情＋原生合约定义 → ParquetDataCatalog
                                      ├─ Live 历史请求 → DataEngine
                                      └─ BacktestNode 分批 → BacktestEngine
                                                                  ├─ DataEngine → 策略／算法
                                                                  └─ 真实 Tick → 模拟撮合

Live 实时 DataClient ─────────────────────→ DataEngine → 策略／算法

业务参考 Parquet 文件 → 框架按当前时钟查询 → D13 Actor／复权输入／执行映射
原生合约加载路径 → Cache → 策略／风控／执行查询

分钟 Bar → 策略计算；真实合约 Tick → 执行报价及回测盘口／撮合
```

| 场景 | 数据使用方式 | 边界 |
| --- | --- | --- |
| Live 启动及历史预热 | 加载所需合约和参考文件；Catalog 注册为历史来源，历史请求经 DataEngine，按 D15 衔接实时输入 | 注册目录不等于已把合约加载进 Cache，不等于覆盖完整或允许交易；Live 合约文件加载需接入原生 Provider／DataClient 等装配入口 |
| Live 实时行情 | 实时 DataClient → DataEngine → 订阅者，按需要另行记录行情 | 不要求实时行情先经过 Catalog；BacktestNode 不参与该路径 |
| 回测 | 使用相同格式的合约、原始行情和参考文件，BacktestNode 按历史时间分批归并回放 | 创建独立实例／状态；正式交易前只预热。Bar 撮合关闭，Tick 驱动真实合约盘口／撮合，不从分钟 Bar 补造 Tick |
| 参考资料共用 | 文件可一次加载并建立查询视图；Live 用运行时钟，回测用历史时钟 | 只允许使用 available_ns <= 当前时刻且 effective_ns <= 当前时刻的记录；读入内存不代表未来记录已可使用。日历等资料的具体有效区间按各自契约处理 |

Live 与回测统一的是数据含义、读取及查询规则，不要求二者使用同一数据接收入口。复权、结算及预热分别衔接 D13—D15。

## 存储组织与高效加载

1. Catalog 采用 NT 原生“类型／合约或 BarType／时间范围文件”布局，由原生接口生成目录和文件名；不在其内部自行增加一套年月日分区规则。
2. 原始数据转换与反复回测分开：初期可按真实合约、交易日批次导入，单日过大再拆分；避免多年全市场单文件，也避免逐 Tick／逐分钟小文件。回测按实际合约集合及区间查询，不默认读全市场。
3. 标准 Bar、Tick 优先使用 BacktestNode＋非空 chunk_size 的原生分批路径，不先用 catalog.quote_ticks()／bars() 取出整个长区间列表再宣称流式加载。不另写通用时间归并器或回放循环。
4. 默认先采用原生行组和存储配置；批次大小、压缩及文件合并以实际数据验证后调整。本项不声称 Parquet 在所有场景都比 Feather 读取更快，也不预设性能指标。
5. 保留真实合约原始行情，复权在计算路径只做一次；不因更新因子重写真实 Tick。原始文件及标准类型之外的必要字段继续可追溯。

## 标准目录与现有 prepared 的关系

1. 已有 prepared 可作为经校验的转换来源；只抽取适用的规范化、完整字段保留及来源／覆盖检查，不要求保留旧格式、认证包或旧运行主干。NT 目录承担标准数据保存、查询及引擎加载。
2. 对需要反复查询或回测的数据，可从已有来源／prepared 按需生成标准输入并存入目录；单次或已有适用输入也可直接交给 BacktestEngine，不以完成全量迁移为前置条件。
3. 转换结果继续关联现有来源、版本及校验记录，优先复用已有审计，不形成两份各自修改的权威数据。原生目录写入不自动提供项目的只读版本发布、来源审计或覆盖证明。
4. 原始真实合约行情、连续复权研究行情和业务特征保持清晰身份，不能把复权价格作为真实委托撮合价格，也不能重复应用相同调整。

## 完整字段与资料可见性

1. 原生 Bar 主要表达 OHLCV，成交额、持仓量、复权及其他策略必要信息需要适用扩展保留。现有 CustomBar 不能仅因继承 Data 就认定可直接进入原生目录，须核验序列化、查询及回放接线，不能转换后悄悄丢字段。
2. 原生合约、价格／数量精度、分钟时间标签与单位需对齐现有输入含义；缺失或无效盘口边不能通过填造有效报价掩盖，CTP 深度快照不能直接冒充真实逐笔成交。可重用的自定义数据及序列化机制优先使用，具体字段／Schema 不在本项定型。
3. 统一事件发生时间与可见时间的含义，不能把文件导入时刻当作历史可见时间，也不能提前回放后来才发布的角色、因子或最终结算资料。原生时间排序是基础，不自动完成项目资料可见性治理。
4. 同一数据不重复加载，重叠或内容冲突继续由已有检查核验；同刻多流的排序和必要多腿完整性仍遵守业务输入规则。稳定排序不表示同刻所有输入在策略回调前都已到齐。
5. 分钟 Bar 转成 Parquet 不会补出真实 Tick。缺少 Tick 的区间，不能据此认定满足已确认的 Bar＋Tick 正式回测路径；覆盖和缺失处理仍按 D15 及相应数据契约执行，不自动降级或补造行情。

## NT 原生复用与必要补充

| 分类 | 组件／规则 | 本次采用及必要补充 |
| --- | --- | --- |
| 官方示例优先，直接复用 | DataWrangler、Instrument、Bar、QuoteTick、TradeTick、ParquetDataCatalog | 复用已实现的标准对象转换和目录读写；项目补源字段、CTP 夜盘／接收时间、缺边盘口及精度等映射，不重写标准存储 |
| 原生组件组合 | BacktestDataConfig、BacktestRunConfig.chunk_size、BacktestNode、DataBackendSession | 原生筛选、时间归并及分批回测；项目给出合约集合、区间及阶段条件，自定义数据不能未经核验就宣称同样支持 |
| 原生组件组合 | DataCatalogConfig、DataEngine、DataClient／InstrumentProvider、Cache | 装配 Live 历史及合约入口、实时订阅和运行时查询；文件到 Live 合约入口的适配、覆盖与接续仍需核验 |
| 必要业务补充 | 普通参考 Parquet 读取、按时点查询及 D13 角色规则 | 暂无对应完整官方业务实现；仅补文件解析、校验和可用／生效判断。不为因子及日历强制新增 CustomData 事件或服务 |
| 原生扩展基础＋按需适配 | 自定义数据、序列化接口或配套参考文件 | 保留标准类型无法表达的信息；已有 CustomBar 需核验序列化、查询及分批支持，未确认前不整体搬入 |

旧 pro 的 prepared／Arrow 切片可作为抽取参考；普通 FeatherReader 的整表 to_pylist()、FileReplayFeed 的全量收集排序，不作为新框架大 Tick 回测主路径。来源校验能力与旧 Runner／Runtime 分开，不新增完整数据治理平台。

## NT 原生组件调用示例

### 示例入口与实际实现

**本节首选路径：** 先采用官方高层回测教程中的“转换 → Catalog → BacktestNode”及已有 Catalog 示例；分批使用原生配置和实际实现。官方示例中的演示性全量查询不作为大 Tick 回测的必经步骤。只有原始业务字段、参考资料和时点规则未覆盖部分才补适配。

| 模块 | 官方示例／参考 | 实际实现与边界 |
| --- | --- | --- |
| 原始行情转换 | [官方高层回测教程](/Users/kerry/work/code1/nautilus_trader/docs/getting_started/backtest_high_level.py:67)、[CSV 转 Bar](/Users/kerry/work/code1/nautilus_trader/examples/backtest/example_01_load_bars_from_custom_csv/run_example.py:94) | [QuoteTickDataWrangler](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/persistence/wranglers.pyx:287)、[TradeTickDataWrangler](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/persistence/wranglers.pyx:510)、[BarDataWrangler](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/persistence/wranglers.pyx:704)。示例不提供完整 CTP 文件语义；不同接收时间等不能被固定延迟参数错误覆盖 |
| Catalog 行情及合约存取 | [Catalog 官方示例](/Users/kerry/work/code1/nautilus_trader/examples/backtest/example_04_using_data_catalog/run_example.py:87) | [write_data](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/persistence/catalog/parquet.py:253)、[instruments](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/persistence/catalog/base.py:94)、[query](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/persistence/catalog/parquet.py:1578)。不自动读取任意因子表 |
| 回测配置及分批 | [官方高层回测配置入口](/Users/kerry/work/code1/nautilus_trader/docs/getting_started/backtest_high_level.py:186)、[官方分批说明](/Users/kerry/work/code1/nautilus_trader/docs/concepts/backtesting/apis-and-runs.md:95) | [chunk_size 配置](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/backtest/config.py:399)、[BacktestNode._run_streaming](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/backtest/node.py:531)、[Rust 时间归并](/Users/kerry/work/code1/nautilus_trader/crates/persistence/src/backend/session.rs:280)。分批由原生负责，不由 DataEngine 扫描文件 |
| 合约装配与 Cache | [官方 Catalog 示例的合约写入／查询](/Users/kerry/work/code1/nautilus_trader/examples/backtest/example_04_using_data_catalog/run_example.py:91) | [BacktestNode 合约装配](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/backtest/node.py:423)、[BacktestEngine.add_instrument](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/backtest/engine.pyx:737)、[DataEngine._handle_instrument](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/data/engine.pyx:2575)、[Cache.instrument](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/cache/cache.pyx:3931)。Live 文件来源仍需接线，不因目录注册就自动完成 |
| 参考资料（必要补充） | 未发现完整对应官方文件／时点业务示例；下方明确为项目片段 | [旧因子读取校验参考](/Users/kerry/work/bomber1/pro/bomber/framework/dataprep/factors.py:21)、[旧 prepared 分区读取参考](/Users/kerry/work/bomber1/pro/bomber/framework/dataprep/prepared.py:342)。只抽取规则，不沿用旧运行主干 |

示例约定见[目录](README.md#示例约定)。以下是已装配环境中的方法片段，使用本地核对的原生接口，不是完整导入器、生产运行器或已验证部署。运行前仍需满足 D10／D15 的输入及执行就绪条件。

### 写入已转换的标准行情及合约

```python
# 原生实现定位：nautilus_trader/persistence/catalog/parquet.py::ParquetDataCatalog.write_data（L253）。
# 先采用上表匹配的官方已实现示例；原生源码用于核对行为及补齐缺口。
from nautilus_trader.persistence.catalog.parquet import ParquetDataCatalog


def write_standard_inputs(catalog_path, instruments, native_bars, native_quotes):
    catalog = ParquetDataCatalog(catalog_path)
    for batch in (instruments, native_bars, native_quotes):
        if batch:
            catalog.write_data(batch)
    return catalog
```

目录类和 `write_data()` 均为 NT 原生接口。`catalog_path` 是已准备的绝对输出路径；输入为已校验的原生 Instrument、Bar、QuoteTick 列表，时间含义已确定，并符合原生写入顺序要求。此处不从 CSV 列名猜测字段，也不将辅助字段有损丢弃后才转成 Bar。

示例用于选定的独立输出，不能直接写进现有只读 prepared 版本；实际发布复用现有版本／校验规则。原生同名文件／重叠区间处理不替代业务内容冲突检查，不能据此认定已完成版本化发布或审计。

### 合约定义进入原生运行时

```python
# 原生接口组合；回测引擎已经装配对应模拟交易所。
def load_backtest_instruments(engine, catalog, instrument_ids):
    for instrument in catalog.instruments(instrument_ids=instrument_ids):
        engine.add_instrument(instrument)


# 已注册 NT Strategy／Actor 中的运行时查询。
def require_instrument(self, instrument_id):
    instrument = self.cache.instrument(instrument_id)
    if instrument is None:
        raise ValueError("合约资料尚未就绪")
    return instrument
```

标准 BacktestNode 已有上述合约读取和注册过程，不在其外再重复实现；片段用于说明低层职责。add_instrument() 同时接入原生 DataEngine／Cache 和模拟交易所，不能只往 Cache 塞对象就认定模拟交易所已装配。Live 由文件适配后的原生 Provider／DataClient 等合约加载入口接入 DataEngine，待 Cache 中所需对象可查且属性通过核验后再放行；注册历史 Catalog 本身不完成这一过程。

### 业务参考 Parquet：加载与按时点查询

```python
# 项目必要补充示意：普通文件读取和资料查询，不是 NT 自带因子模块。
import pandas as pd


def load_reference_file(path):
    frame = pd.read_parquet(path)
    # 导入校验负责类型、单位、冲突记录及必需字段；这里仅演示时间字段。
    required = {"product", "role", "effective_ns", "available_ns"}
    if not required.issubset(frame.columns):
        raise ValueError("参考文件缺少必要字段")
    return frame


def reference_at(frame, product, role, now_ns):
    rows = frame.loc[
        (frame["product"] == product)
        & (frame["role"] == role)
        & (frame["available_ns"] <= now_ns)
        & (frame["effective_ns"] <= now_ns)
    ]
    if rows.empty:
        raise ValueError("参考资料尚不可用")
    return rows.sort_values(["effective_ns", "available_ns"]).iloc[-1]
```

这是适用于角色／因子记录的最小示意字段，不统一规定全部业务 Schema；值列可以包含 instrument_id、cumulative_factor 等，数值精度、适用交易日及有效期继续校验，不能用缺失因子 1 兜底。文件可加载后持有视图并重复查询，不需每根 Bar 重读；资料刷新时点留待实施时确定。查询使用 self.clock.timestamp_ns()：Live 和回测各用本实例原生 Clock，不在回测改用系统当前时间。日历、昨日统计等按自己的键和 D13 规则查询，不强行套用 product＋role。

文件中已存在累计因子时，沿 D13 形成信号价并只更新一次原生指标；有真实换月时间及参考价时，可适配成 DataEngine 的 continuous_future_transitions 参数。两者不默认等价，不强制改造成 CustomData 流，也不由 DataEngine 自动读取。

### Live：在已有节点装配中注册历史目录

```python
# 项目组合／业务补充示意；不是 NT 已提供的完整业务实现。
# 先核对上表官方示例；只有未覆盖的业务规则采用本补充。
from nautilus_trader.live.config import TradingNodeConfig
from nautilus_trader.persistence.config import DataCatalogConfig


def live_config_with_catalog(node_params, catalog_path):
    return TradingNodeConfig(
        **node_params,
        catalogs=[DataCatalogConfig(path=str(catalog_path))],
    )
```

`TradingNodeConfig.catalogs` 及 `DataCatalogConfig` 为原生配置；`node_params` 来自已有节点装配，不重复包含 catalogs，继续保留原数据／执行客户端、风控、恢复等配置。已注册策略再使用 D15 的 `request_bars()` 等原生历史入口，实时行情仍通过相应客户端接入。

注册目录不表示数据已预加载、缺口已补齐或允许交易。目录和 DataClient 的请求接线、所需历史覆盖、自定义字段及实时接续仍按 D15 检查，本例不规定新的来源优先级。

### 回测：原生配置驱动 Bar＋Tick 分批加载

```python
# 官方高层回测用法＋原生 chunk_size 配置；不自写读取／归并循环。
from nautilus_trader.backtest.config import BacktestDataConfig, BacktestRunConfig
from nautilus_trader.backtest.node import BacktestNode
from nautilus_trader.model.data import Bar, QuoteTick


def catalog_backtest_node(catalog_path, bar_types, tick_instrument_ids,
                          start, end, venue_configs, engine_config, chunk_size):
    return BacktestNode(configs=[BacktestRunConfig(
        venues=venue_configs,
        engine=engine_config,
        data=[
            BacktestDataConfig(
                catalog_path=str(catalog_path), data_cls=Bar,
                bar_types=bar_types, start_time=start, end_time=end,
            ),
            BacktestDataConfig(
                catalog_path=str(catalog_path), data_cls=QuoteTick,
                instrument_ids=tick_instrument_ids,
                start_time=start, end_time=end,
            ),
        ],
        chunk_size=chunk_size,
    )])
```

调用方传入绝对目录、非空的标准 BarType／真实合约 ID 字符串列表、时间范围及正整数 chunk_size，再调用返回节点的 run()。engine_config 包含同一份策略／算法的本次实例配置；venue_configs 已满足本户执行方式并关闭 Bar 撮合（bar_execution=False），保留真实 QuoteTick 撮合。若另有真实逐笔成交，可增加 TradeTick 配置并核验执行模式；不从 CTP 快照累计量虚构逐笔成交。

BacktestNode 自行加载所需合约、归并 Bar／Tick 并分批运行；不需先手工调用 engine.add_data()。小范围检查可使用 catalog.bars()／quote_ticks() 返回列表，但这不是大数据量分批方案。正式交易起点、预热、同刻输入顺序和必要覆盖核验继续遵守 D15，不因分批而重置指标或交易状态。

## 初步可行性与后续范围

本地官方教程与源码已有标准行情／合约 Catalog 读写、Live 历史目录接入、DataEngine 运行时处理、Cache 查询及 BacktestNode 多路分批回放；核心存储和加载无需重写。项目补充原始字段与 CTP 时间映射、业务文件读取及可见性校验即可衔接已确认主流程。

本次核对源码及示例语法／接口，未执行完整 Live／回测或性能基准。实际 SDK 版本、合约装配、数据覆盖、完整字段等价性、自定义类型、同刻顺序和实时接续仍需运行核验；初步可行不表示功能已经完成。

具体文件 Schema、发布细节、分批大小及性能参数留待实施时按实际场景确定；不新增数据平台、全量迁移、资金管理或交易状态恢复方案。本次仅修改 D16 文档，不修改功能代码。

### NT 与当前框架参照

- [ParquetDataCatalog](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/persistence/catalog/parquet.py#L103)、[write_data](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/persistence/catalog/parquet.py#L253)、[query](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/persistence/catalog/parquet.py#L1578)
- [基础目录的 QuoteTick 查询](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/persistence/catalog/base.py#L169)、[Bar 查询](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/persistence/catalog/base.py#L190)
- [DataCatalogConfig](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/persistence/config.py#L90)
- [BacktestDataConfig](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/backtest/config.py#L195)、[分批配置](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/backtest/config.py#L399)、[BacktestNode 分批路径](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/backtest/node.py#L531)
- [BacktestEngine.add_data](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/backtest/engine.pyx#L783)
- [现有数据准备及 prepared 契约](../../../bomber/framework/dataprep/README.md)、[PreparedDataset](../../../bomber/framework/dataprep/prepared.py)、[现有行情读取校验](../../../bomber/framework/dataprep/bars.py)、[CustomBar](../../../bomber/framework/market/basic/custom_bar.pyx)

相关入口：[确认内容目录](README.md)、[Bar／Tick 与算法 D05](05_EXECUTION_ALGORITHM_TEMPLATE_2026-12-05.md)、[交易状态恢复 D12](12_LIVE_RECOVERY_STATE_BOUNDARY_2026-12-07.md)、[连续行情 D13](13_CONTINUOUS_FUTURES_ADJUSTMENT_2026-12-07.md)、[到期结算 D14](14_CONTRACT_EXPIRY_SETTLEMENT_2026-12-07.md)、[预热与接续 D15](15_HISTORY_WARMUP_LIVE_HANDOVER_2026-12-07.md)。
