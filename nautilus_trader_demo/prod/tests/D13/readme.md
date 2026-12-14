# D13 连续期货与复权：策略行情与真实合约交易分工

整理日期：2026-12-07；补充确认：2026-12-08。状态：整体方案及文件输入、Actor 角色选择规则已确认，原生接线可行性仍需运行核验，尚未实施。

流程定位：主流程节点 **F03、F04、F05**；关联 **F01、F02、F06、F09—F12**。[查看总流程图](00_TRADING_BACKTEST_OVERVIEW_2026-12-06.md#总流程图)／[查看节点对照](00_TRADING_BACKTEST_OVERVIEW_2026-12-06.md#流程节点对照)。本项在现有数据、策略及执行职责内组合 NT，不新增服务。

## 目的与当前问题

连续期货与复权为策略提供连续的计算行情；订单、撮合及虚拟户持仓始终对应真实合约。Live 与回测采用相同分工，继续遵守一分钟 Bar 做策略计算、Tick 做执行报价的已确认主路径。

当前需要解决三个问题：

1. 换合约直接拼接可能产生非行情变化导致的价格跳变，影响指标和策略信号，需要选用一致的复权口径。
2. 近月、主力、次主力、远月是计算／业务角色，需要按当时可用资料及合约有效期选择真实合约，不能把角色名当作可交易合约。
3. 连续行情切到新合约后，虚拟户仍可能持有旧合约；行情切换与真实持仓迁移是不同职责。

新框架以文件加载合约、昨日统计、交易日历及复权参考资料，使用 NT Actor 生成角色映射，NT 原生组件承担连续拼接和通用复权。旧版 SectorRoleStore、RolePriceStore 及因子模块仅作为字段、可见性和校验规则的抽取参考，不沿用旧运行主干，也不要求在策略运行时连接旧数据库或直接采用旧主次力标记。

## 已确认的整体流程

```text
F02 合约／昨日统计／交易日历文件
    → F03 NT Actor：recent／main／second／far
                          ↓（角色变化＋文件参考价）
                     换月记录／复权参数
                          ↓
F01／F02 原始分钟 Bar → F03 NT 连续拼接／复权
                          ↓
                     F04 策略计算
                                      ↓
                              目标仓位／交易意图
                                      ↓
                     F05 解析真实合约及调整需求
                                      ↓
                  F06—F08 执行方式、风控及标准执行
                                      ↓
                       F09 Live／F10 回测执行
                                      ↓
                   F11—F12 更新本户真实交易事实

真实合约 Tick → 执行报价；回测中同时用于盘口及模拟撮合
```

角色及换月资料同时为 F03 的连续行情处理、F05 的真实合约映射提供依据。上图为现有职责的逻辑关系，不要求增加进程或传输环节，也不改变 D03 的部署约束。

| 环节 | Live | 回测 | 共用边界 |
| --- | --- | --- | --- |
| 策略输入 | 历史预热与实时数据按已选口径形成连续复权分钟 Bar | 历史真实合约数据按同一口径形成策略分钟 Bar | 连续复权价格用于策略计算；不假定全部现有因子与 NT 拼接口径等价 |
| 执行及撮合 | 真实合约 Tick 提供报价，实际通道接收真实合约订单 | 真实合约历史 Tick 驱动报价、盘口及 NT 模拟撮合 | 沿用 D05 的 Bar＋Tick 分工，复权 Bar 不用于模拟真实委托成交 |
| 持仓及资金 | 标准真实成交更新本户 Order／Position 及适用账户计算 | 模拟成交按对应真实合约更新原生交易事实 | 连续行情标识不作为本项的报单或持仓标识；复权不改写真实成交价、持仓成本或资金入账 |

## 已确认的角色选择与文件输入

### 商品与股指共用 Actor，按品种配置排名依据

| 输出角色 | 商品期货 | 股指期货 |
| --- | --- | --- |
| `main` 主力 | 配置选择昨日持仓量或昨日成交量；首次初始化取最活跃者，此后只在当前主力及比其更晚到期的合约中选择，不回退 | 同一前移规则，排名依据固定为昨日成交量 |
| `second` 次主力 | 本日主力确定后，只在比主力更晚到期的有效合约中，按同一配置指标取最活跃者；没有候选则为空 | 同一期限约束，按昨日成交量取最活跃者；没有候选则为空 |
| `recent` 近月 | 当前有效挂牌合约中到期最早的合约 | 同左 |
| `far` 远月 | 当前有效挂牌合约中到期最晚的合约 | 同左 |

主力是不回退的连续身份，不再等同于全品种当天排名第一；次主力是主力之后最活跃的候选，不再等同于全品种当天排名第二。先确定本日主力，再按它的到期时间筛选次主力，严格要求 `second.expiration_ns > main.expiration_ns`。次主力允许每日重新选择，只要仍晚于本日主力，不要求它相对昨日次主力也不回退；它不保证一定成为下一任主力。

主次力与近远月独立计算：近月／远月可以与主力或次主力重叠，主力和次主力不能相同。股指不额外限制主力候选为最近两个月份，不固定“当月＝主力、下月＝次主力”；当前只输出四角色，不新增独立季月字段。商品排名指标在同一连续序列中保持一致，不把成交量与持仓量相加；股指固定昨日成交量。

本次规则取代外部 `mainCon/smainCon` 标记、无状态每日取前两名，以及旧的“主力之后到期最远才为 far”口径。现在 `far` 仍与主力身份无关；主力是最远月时，`far` 可以与 `main` 相同，而 `second` 为空。

### 主力前移与后续次主力的共同计算顺序

设 D 为当前交易日，P 为交易日历给出的上一交易日，t 为本次计算时点。

1. 从文件与原生合约资料构造当前有效集合 `C(t)`：满足 `activation_ns <= t < expiration_ns` 的同交易所、同品种真实合约。近远月按该集合的到期时间首尾选择。
2. 活跃度计算使用 P 日已经可用的完整统计。今日新上市、P 日收盘时尚未上市的合约不参加本次活跃度计算；其余应覆盖统计缺失时，输入未就绪，不进行错误的局部排名。
3. **首次初始化。** 没有历史主力锚点的新连续序列，按配置指标从有效候选中选择最活跃者，记录其 ID 和到期时间。
4. **已有主力。** 主力候选只包含仍有效的原主力，以及到期时间严格晚于上一生效主力的有效合约；较早月份即使重新最活跃，也不参与主力竞争。按昨日指标选择最活跃者；同值时优先保持当前主力，其余按到期时间、合约 ID 稳定排序。不加连续天数确认，不设额外领先比例。
5. **原主力到期或暂无结果。** 到期主力不再作为当前输出，但仍保留它的 ID／到期时间作为前移锚点；只向更晚到期合约选择。没有有效候选时输出空主力，不清掉锚点后向旧月重新初始化。资料错误也不重置锚点。
6. **次主力。** 先确定新一日本次输出的主力，再在 `C(t)` 中筛选到期严格晚于它、具有有效昨日统计的合约，按相同指标取第 1 名。没有候选或本次主力为空，则次主力为空；不能退回去使用旧主力或更早月份补齐。
7. 新主力可以前移，次主力可以每日变化；本次没有为次主力增加独立的不回退、确认天数或历史身份排除规则。非正数统计不产生新的活跃度候选；没有有效结果时保留主力锚点，依赖缺失角色的策略保持输入未就绪。

```text
近远月：当前有效集合 C(t) 按到期时间升序 → 首个 recent、末个 far

主力：
  无历史锚点 → 当前有效活跃度候选中的最活跃者
  有历史锚点 → 仍有效的原主力＋比上一生效主力更晚到期的候选
             → 按昨日指标选最活跃者 → 更新锚点；不允许向旧月回退

次主力：本次主力之后到期的有效活跃度候选 → 最活跃者；无候选为空
```

**来回排名例子。** A、B 是示意合约，B 到期晚于 A，均有正数统计；初始主力为 A，暂不考虑其他合约。下表 D1—D5 是统计日，结果在其下一交易日生效。

| 统计日 | 当日指标最大者 | 下一交易日生效主力 | 下一交易日生效次主力 |
| --- | --- | --- | --- |
| D1 | A | A | B |
| D2 | B | B：直接前移，无需连续确认 | 空：不存在比 B 更晚的候选 |
| D3 | A | B：不因 A 重新领先而回退 | 空 |
| D4 | B | B | 空 |
| D5 | B | B | 空 |

若固定主力后有两个更晚合约 C、D，昨日指标交替领先，次主力可以 C→D→C，前提始终晚于该主力。这个变化不影响主力的不回退约束。

### 商品期货期限结构的具体计算

以下针对“交易所＋商品品种”，例如 SHFE＋RB；不跨品种比较统计。

1. **输入。** 文件提供完整合约定义、上市／最后交易时刻、P 日成交量及收盘持仓量、资料可用时间、交易日安排；配置 `commodity_metric="open_interest"` 或 `"volume"`，并恢复上一生效主力锚点。
2. **近远月。** 筛选 `C(t)`，按到期时间取最早的 `recent` 和最晚的 `far`；不按活跃度删减期限集合，不取固定的 1／5／9 等月份组合。
3. **主力。** 首次按所选指标取最活跃者；后续按共同计算顺序，只在仍有效的当前主力及更晚到期合约中比较昨日指标，不回退、不等待连续 N 天。
4. **次主力。** 以本次确定的主力为基准，筛选到期更晚的合约，按同一个昨日指标取最活跃者；取筛选后第 1 名，不是再取第 2 名。允许每日变化，无候选为空。
5. **生效。** D 交易前按 P 日统计计算，盘中不按当日累计量改选；上市／到期边界刷新仍使用 D 的同一份昨日统计。不固定提前换月，实际持仓变化继续经过执行链路。

**数字例子。** 假设文件在 t 的完整有效集合如下，均在 P 日收盘前已上市；各配置的例子视为独立新序列初始化，数据不代表真实当日挂牌或行情。

| 真实合约 | 到期顺序 | 昨日持仓量（手） | 昨日成交量（手） |
| --- | --- | ---: | ---: |
| rb2701.SHFE | 第 1 个 | 120000 | 50000 |
| rb2705.SHFE | 第 2 个 | 200000 | 40000 |
| rb2710.SHFE | 第 3 个 | 60000 | 100000 |

| 独立初始化配置 | recent | main | second | far |
| --- | --- | --- | --- | --- |
| 昨日持仓量 `open_interest` | rb2701 | rb2705 | rb2710 | rb2710 |
| 昨日成交量 `volume` | rb2701 | rb2710 | 空 | rb2710 |

如果持仓量模式已经选定 rb2705，次日即使 rb2701 持仓量重新最大，主力也不退回 rb2701；只比较 rb2705 及之后合约。rb2705→rb2710 一旦生效，不能退回 rb2705。配置指标变更不能静默重置同一序列的历史锚点；需使用匹配的恢复状态或重新建立研究序列。

### 股指期货期限结构的具体计算

以下针对“交易所＋股指品种”，例如 CFFEX＋IF；IH、IC、IM 使用各自合约、昨日成交量及历史锚点。

1. **输入。** 文件提供真实挂牌合约、准确上市／最后交易时刻、P 日全天成交量、资料可用时间和交易日历；恢复上一生效主力锚点。股指排名固定使用昨日成交量，不使用持仓量，也不读取外部主次力标记。
2. **先按时间筛选。** 用 `activation_ns <= t < expiration_ns` 得到 `C(t)`。实际挂牌的“当月、下月及随后两个季月”不是“当月必为主力”；不能按自然月份提前生成未上市合约。
3. **独立计算近远月。** `C(t)` 按到期时间排序，首个为 `recent`、末个为 `far`。到期后按新的有效集合更新，不等到自然月末，也不在每月 1 日强制滚动。
4. **先定主力。** 新序列按昨日成交量取最活跃者；已有主力时，只比较仍有效的当前主力与更晚到期候选。较早合约成交量重新最大也不回退。不额外限制为最近两个期限，不等待连续天数确认。
5. **再定次主力。** 只在比本次主力到期更晚的有效合约中，按昨日成交量选最活跃者。它可能是季月，不保证是全品种第二活跃或主力后的相邻月份；没有候选则为空，不能用尚未到期的旧月份补齐。允许其在更晚候选之间每日变化。
6. **生效与到期。** P 日统计在可用后供 D 交易前使用；盘中成交量变化不重新排名。最后交易时刻之前仍有效的合约可以参与选择，不额外固定提前换月；到达最后交易时刻则剔除到期合约，主力锚点保留，只向更晚合约选择，次主力再按新主力计算。

```text
股指月份／期限：当前挂牌事实＋上市／最后交易时刻 → C(t) → recent、far
股指主力：    C(t)＋昨日成交量＋上一主力锚点     → 只前移的 main
股指次主力：  C(t) 中到期晚于本次 main 的候选     → 昨日成交量最大者 second
```

**数字例子。** 假设 D 为某次 9 月合约最后交易日，计算时尚未到最后交易时刻；此前主力为 IF2609，本次昨日成交量如下。所有数值均为假设。

| 真实合约 | 到期顺序 | 昨日成交量（手） |
| --- | --- | ---: |
| IF2609.CFFEX | 第 1 个 | 160000 |
| IF2610.CFFEX | 第 2 个 | 240000 |
| IF2612.CFFEX | 第 3 个 | 60000 |
| IF2703.CFFEX | 第 4 个 | 20000 |

IF2610 比原主力更晚到期且昨日成交量更大，因此本次主力直接前移到 IF2610；次主力在 IF2612 与 IF2703 中取成交量更大的 IF2612，而不是全品种第二活跃的 IF2609：

```text
recent = IF2609    main = IF2610
second = IF2612    far  = IF2703
```

**到期边界例子。** IF2609 到达最后交易时刻后，假设新合约尚未上市，有效集合只剩 IF2610、IF2612、IF2703。若使用同一份 P 日统计刷新：

```text
recent = IF2610    main = IF2610
second = IF2612    far  = IF2703
```

本例只改变近月；主力已前移，不因原月份到期再改一次。后续即使 IF2609 在尚未到期时成交量短暂重新领先，也不能把主力退回去。新合约只有实际上市后才能进入期限集合；下一交易日按新一份昨日成交量、并保留历史主力锚点计算，不机械沿用上表排名。

**与下方 NT 代码对应。** `listed` 形成期限集合，`pool` 排除昨日尚未上市的合约，`main_pool` 根据历史锚点限制主力只能前移；确定 `main` 后，`later` 才筛选后续次主力。Actor 的 `last_main_id/last_main_expiration_ns` 独立于当前快照保存，空结果或输入错误不清除它们；原生 `on_save/on_load` 用于接入已确认的 D12 保存／恢复链路。商品传配置指标，股指固定 `volume`，两端共用同一函数。

### 交易日生效与到期剔除

1. D 的主次力使用上一交易日 P 已完成且在生效时点可用的统计；P 由交易日历给出，不按自然日期减一天，商品夜盘按所属交易日处理。
2. D 交易前生效，盘中不因当日累计量变化排名；新交易日更换昨日统计，但不能重置历史主力锚点。
3. 到达最后交易时刻剔除到期合约；上市／到期边界刷新继续使用 D 的同一份昨日统计，并遵守主力不回退和次主力后续筛选规则。边界回调及最后一根 Bar 的顺序仍须实施核验。
4. 不加连续天数确认、不设额外领先比例、不设置固定提前 N 天换月；不默认最后交易日开盘前剔除仍有效合约，不在自然月初强制切换。
5. 无有效主力候选时可输出空主力，但保留最后一次生效主力锚点；无更晚次主力候选时输出空次主力，不回退、不用其他角色补齐。输入资料缺失时保持未就绪，不以 0 代替缺值。
6. 近远月仅表示期限位置，不保证流动性。角色切换不自动平仓、换仓或结算；真实交易沿 F05—F12，结算沿 D14。次主力候选不保证会成为下一任主力。

新连续序列的首次初始化、从已有锚点恢复、按相同起点历史重放必须区分。Live 重启不能在状态缺失时直接以当日第一名重新初始化，否则可能违反不回退。Live／回测比较需使用一致的初始锚点或一致的历史重放起点；实现是有状态选择，不是仅凭某日统计就能唯一重建过去的连续主力身份。精确保存时点和确认机制沿 D12，不在此增加持久化系统。

### 基础资料走文件

| 文件资料 | 本项需要的信息 | 处理方式 |
| --- | --- | --- |
| 合约定义 | 原生真实合约 ID、交易所、品种、精度、乘数、币种、上市与最后交易时间等完整定义 | 转为 `FuturesContract`，由框架注册到原生数据／Cache 链路；品种字段与 `Cache.instruments(underlying=...)` 查询保持一致 |
| 日统计 | 统计交易日、真实合约 ID、成交量、持仓量、资料可用时间 | 项目文件适配；只读取已确认的上一交易日及当前可用版本；持仓量不能从标准 Bar 的成交量推算 |
| 交易日安排 | 交易日、上一交易日、上一交易日收盘时刻、本日角色生效时刻 | 从同一份交易日历文件形成，Live／回测共用；原生 Clock 触发 |
| 复权参考资料 | 换月新旧合约、切换时点、同口径参考价格／已有外部因子及资料可用时间 | 文件加载并按时点过滤；外部累计因子与原生换月参考价格式分别适配，不假定数学口径相同 |

文件格式可沿既有数据准备方式选择；下文 JSON 只是接线示例，不强制引入新的数据平台。文件加载到内存不表示全部未来记录立即可用；历史资料须保留当时可用版本，不能用后来修订的最新文件覆盖过去的输入。合约的日期字段须转换为正确时区下的真实时间戳，不能把“最后交易日”直接写成当天零点。行情及明确推送的流式特征继续使用相应流入口，订单／成交回报仍使用 NT 事件。

### Live 与回测共用流程

```text
文件合约定义 → NT FuturesContract／Cache
交易日历＋每日统计文件
          ↓
F03 同一个 Actor 类；按当前 NT Clock 确定交易日及资料可见性
          ↓
当前有效合约＋昨日统计＋历史主力锚点
            → 先定只前移的 main，再从更晚候选选择 second
            → 到期排序独立得到 recent／far
          ↓
发布当前映射及有效期 → F04 策略查询、F05 真实合约解析
          ↓
角色变化＋可见参考价 → 换月记录 → NT 连续分钟 Bar／复权
```

Live 使用实时时钟，回测使用历史时钟；各自创建 Actor 实例和状态。回测即使提前加载整段资料，也只在对应时点使用；不能把未来统计、主力身份或换月参考价提前交给策略。Live 文件应在规定生效时点前准备好；迟到／缺失时使相关输入未就绪，资料补齐后重新计算，不沿用过期映射冒充本日结果。启动时先恢复历史主力锚点或按同一起点重放历史，再重建当前快照；首次新建序列才可无锚点初始化。向后启动的消费者提供快照查询，不能只依靠一次通知。

股指若需要期限价差，使用同一时点各真实合约的原始价格；不能用分别复权后的两条连续价格直接计算真实跨月价差。只为策略实际需要的角色生成连续行情，不强制同时建立四条序列。

## 资料可见性与真实持仓换月边界

1. Live 与回测仅使用决策时刻已经可见的角色、换月价格和因子。NT 接受换月资料，不会替项目判断资料当时是否可见；现有可见时间管理继续保留。
2. 不能将后来才确定的主力或复权因子提前用于回测。完整历史生成的最终复权曲线，不能直接认定等同于当时 Live 可取得的策略输入。换月后的历史窗口及指标如何接续需保持口径一致，具体接线后续核验。
3. 连续行情切换不会自动改变本户旧合约持仓。若业务决定迁移，F05 将其转为旧合约退出、新合约建立的实际调整需求，沿既有执行、风控及回报链路完成；顺序、拆单和失败处理不在本项定型。
4. 新旧合约及其在途、资金占用保持真实身份，继续使用同一虚拟户的共享资金及预留规则；行情切换不能释放旧仓占用或制造新仓成交。旧仓管理所需的原始行情继续保留。

例如旧合约价格为 3500，新合约为 3550，直接拼接会产生 50 点切换价差；所选复权方式用于处理这种计算口径跳变。若本户仍持有旧合约多 3 手，连续行情改用新合约后，这 3 手仍属于旧合约。只有决定迁移并通过旧合约平仓、新合约开仓的实际成交，才完成持仓变化；本例不确定具体换月执行政策。

## NT 原生复用与必要补充

| 分类 | NT 组件／现有基础 | 用途及必要补充 |
| --- | --- | --- |
| 直接复用 | DataEngine、RequestBars／SubscribeBars、BarType | 按调用方提供的换月资料分段读取或订阅真实合约，生成连续 Bar；真实合约原始分钟 Bar 可作为来源，连续目标使用原生内部聚合路径 |
| 直接复用 | ContinuousFutureAdjustmentType、BarBuilder | 提供差值／比例调整及以早期／近期合约为基准的复权方式；项目需选定并核对与现有口径的一致性，本项不指定默认方式 |
| 原生组件组合 | 历史请求、实时订阅、Cache、MessageBus、Clock | 组合历史预热、数据切换和策略输入；Live 新换月资料到达后的链更新、历史窗口及实时接续仍需接线核验 |
| 直接复用 | FuturesContract、Cache.instruments、Actor／ActorConfig、Clock、MessageBus | 原生合约及有效期、按交易所／品种查询、生命周期、交易日与到期边界触发、结果通知；不另建通用缓存或调度器 |
| 必要业务扩展 | 文件适配、有状态四角色选择、主力锚点及结果快照／输入就绪检查 | 商品按可选昨日持仓量／成交量、股指按昨日成交量；主力只前移不回退，次主力从本次主力之后候选取最活跃者，近远月取到期首尾；NT 没有这套完整业务算法 |
| 原生保存／加载入口＋业务补充 | Actor.on_save/on_load、D12 原生状态保存链路 | 复用状态回调，补充主力 ID／到期时间及配置身份的编码校验；空结果不丢锚点，钩子本身不代表状态已持久化或崩溃恢复已完成 |
| 原生组合＋必要适配 | 原生连续行情入口、角色差异比较和文件参考价格／因子 | 角色变化转原生换月记录，交由 DataEngine／BarBuilder；旧版仅抽取适用的字段、可见性及校验，不保留外部主次力标记为本次选约依据 |
| 原生执行组件组合＋必要业务规划 | OrderFactory、RiskEngine、ExecutionEngine、Position、ExecAlgorithm、BacktestEngine | 实际订单、成交持仓、算法及模拟撮合继续复用 NT；真实合约映射、旧仓退出与新仓建立的业务需求由现有执行规划衔接 |

复用边界是“原生承担连续拼接和通用调整，项目提供业务资料、可见性及真实交易规划”。不能以原生具备复权计算为由删除现有角色和因子治理，也不为换月另建通用持仓或撮合系统。

## NT 原生组件调用示例

### 示例入口与实际实现

**本节首选路径：** 生命周期与通信先参考官方 Actor 说明和自定义数据／信号示例，聚合请求和订阅先采用官方 Bar 聚合／历史请求示例。未发现实现本次四角色选择规则的完整官方示例，因此仅补文件适配和选约函数；连续行情使用 DataEngine／BarBuilder 的现有实现。IB 期货链示例是合约发现入口，Databento 连续符号的角色选择由供应商完成，均不等于 NT 已有本次选约算法。

按“入口脚本 → 导入的策略／算法 → NT 内核”阅读。下方源码链接定位本次核对的本地定义；原有固定版本源码链接继续保留。示例仅证明对应组件用法，业务补充和部署验证范围以本文为准。

| 本节模块 | 首选官方示例／适用调用方 | 实际实现位置 | 复用边界 |
| --- | --- | --- | --- |
| Actor 生命周期／角色结果通信 | [官方 Actor 示例说明](/Users/kerry/work/code1/nautilus_trader/docs/concepts/actors.md)、[官方自定义数据示例](/Users/kerry/work/code1/nautilus_trader/examples/backtest/example_10_messaging_with_actor_data/strategy.py)、[官方信号示例](/Users/kerry/work/code1/nautilus_trader/examples/backtest/example_11_messaging_with_actor_signals/strategy.py) | [Actor](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/common/actor.pyx:128)、[Clock.set_time_alert_ns](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/common/component.pyx:373)、[MessageBus.publish](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/common/component.pyx:2795) | 复用生命周期、时钟和通信；示例没有本次角色排序，下面的选约函数明确为项目补充。 |
| 原生合约与查询 | [官方 IB 期货链加载示例](/Users/kerry/work/code1/nautilus_trader/examples/live/interactive_brokers/connect_with_dockerized_gateway.py:71) | [FuturesContract.from_dict](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/model/instruments/futures_contract.pyx:296)、[Cache.instruments](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/cache/cache.pyx:3966) | 参考合约标准化／加载方式，资料来源改为文件；不把合约发现当作角色计算。 |
| 连续行情请求／订阅 | [DemoStrategy.on_start（L58）](/Users/kerry/work/code1/nautilus_trader/examples/backtest/example_03_bar_aggregation/strategy.py:58)、[TestHistoricalAggStrategy.on_start（L119）](/Users/kerry/work/code1/nautilus_trader/examples/backtest/notebooks/databento_test_request_bars.py:119) | [Actor.request_aggregated_bars（L3931）](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/common/actor.pyx:3931)、[DataEngine._handle_continuous_future_request（L4647）](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/data/engine.pyx:4647)、[DataEngine._handle_subscribe_continuous_future_bars（L4363）](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/data/engine.pyx:4363)、[BarBuilder.set_adjustment（L201）](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/data/aggregation.pyx:201) | 示例只覆盖聚合／请求接口；连续拼接及复权实际逻辑在 DataEngine／BarBuilder。 |
| 真实合约交易基础 | [CacheDemoStrategy.demonstrate_cache_methods（L200）](/Users/kerry/work/code1/nautilus_trader/examples/backtest/example_06_using_cache/strategy.py:200) | [Cache.positions_open（L5585）](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/cache/cache.pyx:5585)、[OrderFactory.limit（L312）](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/common/factories.pyx:312)、[Strategy.submit_order（L805）](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/trading/strategy.pyx:805) | 现有示例不等于完整主力发现、真实持仓换月及可见性方案。 |
| 文件／角色资料（旧版抽取参考） | 未发现完整对应 examples；下方为组合／必要扩展示意 | [旧版因子文件读取](/Users/kerry/work/bomber1/pro/bomber/framework/dataprep/factors.py:21)、[SectorRoleStore.snapshot（L77）](/Users/kerry/work/bomber1/pro/bomber/framework/datahub/sector_roles.py:77) | 只抽取适用字段、按时点查询和校验；不沿用旧数据库入口、外部主次力标记或旧 far 定义。 |

引用聊天提到的本地未提交 `examples/backtest/main_contract_rollover` 当前工作区未找到，未列为可用实现或生成失效链接；目标跟踪／真实换月不据此认定为 NT 已有完整业务功能。

示例约定见[目录](README.md#示例约定)。以下片段说明已确认的四角色计算及 NT 接线，区分原生接口与必要业务补充，不构成完整运行器。不新增默认复权方式、提前换月天数或真实持仓换月政策；文件字段格式、通道及异常恢复继续由实际装配核验。

### 文件资料与角色计算函数

合约文件保存完整 NT 合约定义，可复用 `FuturesContract.from_dict()`；回测用 `engine.add_instrument()` 注册，Live 的文件适配入口需将同类对象送入节点的数据／Cache 链路。仅放入 `InstrumentProvider` 的私有集合不等于已进入 Cache。数据准备应完成合约身份、时区、统计单位、重复与冲突校验。

示例交易日文件为记录列表，每条含 `trade_date`、`previous_trade_date`、`previous_close_ns`、`effective_ns`。每日统计文件 `<previous_trade_date>.json` 含 `source_trade_date`、`available_ns`、`rows`；每行含 `instrument_id`、`volume`、`open_interest`。示例把同批资料的可用时间放在文件级；若真实来源分行发布，适配层须保留并过滤各行可用时间，不能合并成过早可用的快照。

```python
# 项目必要补充：有状态主力前移、后续次主力与文件校验；不是 NT 自带算法。
from nautilus_trader.model.identifiers import InstrumentId


def calculate_roles(contracts, day, reference, now_ns, metric,
                    last_main_id=None, last_main_expiration_ns=0):
    if reference["source_trade_date"] != day["previous_trade_date"]:
        raise ValueError("统计资料不是上一交易日")
    if int(reference["available_ns"]) > now_ns:
        raise ValueError("上一交易日统计尚未可用")

    listed = sorted(
        (c for c in contracts if c.expiration_ns > 0
         and c.activation_ns <= now_ns < c.expiration_ns),
        key=lambda c: (c.expiration_ns, c.id.value),
    )
    pool = [c for c in listed if c.activation_ns <= day["previous_close_ns"]]
    wanted = {c.id for c in pool}
    values = {}
    for row in reference["rows"]:
        instrument_id = InstrumentId.from_str(row["instrument_id"])
        if instrument_id not in wanted:
            continue
        if instrument_id in values:
            raise ValueError("同日同合约统计重复")
        value = int(row[metric])  # 示例约定已校验的归一化整数手数。
        if value < 0:
            raise ValueError("成交量或持仓量不能为负数")
        values[instrument_id] = value
    if wanted - values.keys():
        raise ValueError("上一交易日统计覆盖不完整")

    main_pool = pool
    if last_main_id is not None:
        if last_main_expiration_ns <= 0:
            raise ValueError("历史主力锚点缺少有效到期时间")
        previous = next((c for c in listed if c.id == last_main_id), None)
        if previous is not None and previous.expiration_ns != last_main_expiration_ns:
            raise ValueError("历史主力到期信息冲突")
        if now_ns < last_main_expiration_ns and previous is None:
            raise ValueError("仍有效的历史主力资料缺失")
        main_pool = [c for c in pool
                     if c.id == last_main_id
                     or c.expiration_ns > last_main_expiration_ns]

    def rank(c):
        return (-values[c.id], c.expiration_ns, c.id.value)

    main = min((c for c in main_pool if values[c.id] > 0),
               key=rank, default=None)
    # 先定本次主力，再选它之后的最活跃者；不是全品种第二名。
    later = [c for c in pool
             if main is not None and c.expiration_ns > main.expiration_ns
             and values[c.id] > 0]
    second = min(later, key=rank, default=None)
    return {
        "recent": listed[0].id if listed else None,
        "main": main.id if main else None,
        "second": second.id if second else None,
        "far": listed[-1].id if listed else None,
    }
```

本函数接收当前时点、昨日统计和最后一次生效主力锚点，不读系统时间、不使用当日盘中量、不做连续天数确认或固定提前换月。同指标值时，当前主力到期早于允许前移候选，因此排序会保持当前主力。函数不修改锚点；由 Actor 在成功产生新主力时更新，空结果和输入异常不重置。日期、合约定义及统计单位校验仍属于文件适配。

### 原生 Actor、Clock、Cache 与消息发布

下面使用原生 `ActorConfig` 指定每品种唯一组件 ID；直接构造的两个环境实例共用同一 Actor 类。结果字典通过原生进程内 `MessageBus` 传递，不在本项增加外部服务或跨进程对象共享。

```python
# 组合 NT 原生 Actor／Clock／Cache／MessageBus，文件读取和选约为项目补充。
import json
from pathlib import Path

from nautilus_trader.common.actor import Actor
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.identifiers import ComponentId, InstrumentId, Venue
from nautilus_trader.model.instruments import FuturesContract


class FuturesTermActor(Actor):
    def __init__(self, venue, product, kind, schedule_file, reference_dir,
                 commodity_metric="open_interest"):
        super().__init__(ActorConfig(
            component_id=ComponentId(f"TERM-{venue}-{product}"),
        ))
        if kind not in {"commodity", "stock_index"}:
            raise ValueError("不支持的品种类型")
        if commodity_metric not in {"open_interest", "volume"}:
            raise ValueError("商品排名依据只能为昨日持仓量或成交量")
        self.metric = "volume" if kind == "stock_index" else commodity_metric
        self.venue, self.product = Venue(venue), product
        self.schedule_file = Path(schedule_file)
        self.reference_dir = Path(reference_dir)
        self.topic = f"futures.term.{venue}.{product}"
        self.current = None
        self.last_main_id = None
        self.last_main_expiration_ns = 0

    def on_start(self):
        self.days = sorted(
            json.loads(self.schedule_file.read_text(encoding="utf-8")),
            key=lambda d: d["effective_ns"],
        )
        # 合约与日历在启动前准备；新合约资料进入 Cache 后需补注册其边界。
        contracts = self.contracts()
        self.boundaries = sorted(
            {d["effective_ns"] for d in self.days}
            | {c.activation_ns for c in contracts}
            | {c.expiration_ns for c in contracts if c.expiration_ns > 0}
        )
        now_ns = self.clock.timestamp_ns()
        self.refresh()
        for index, boundary_ns in enumerate(self.boundaries):
            if boundary_ns > now_ns:
                self.clock.set_time_alert_ns(
                    name=f"term:{self.product}:{index}",
                    alert_time_ns=boundary_ns,
                    callback=self.refresh,
                )

    def contracts(self):
        return [c for c in self.cache.instruments(
            venue=self.venue, underlying=self.product,
        ) if isinstance(c, FuturesContract)]

    def refresh(self, event=None):
        now_ns = self.clock.timestamp_ns()
        self.current = {"ready": False, "ts_init": now_ns}
        try:
            day = next(d for d in reversed(self.days)
                       if d["effective_ns"] <= now_ns)
            path = self.reference_dir / f"{day['previous_trade_date']}.json"
            reference = json.loads(path.read_text(encoding="utf-8"))
            roles = calculate_roles(
                self.contracts(), day, reference, now_ns, self.metric,
                self.last_main_id, self.last_main_expiration_ns,
            )
            if roles["main"] is not None:
                main = self.cache.instrument(roles["main"])
                self.last_main_id = main.id
                self.last_main_expiration_ns = main.expiration_ns
            self.current = {
                "ready": True, "trade_date": day["trade_date"],
                "effective_ns": now_ns,
                "valid_until_ns": next(
                    (t for t in self.boundaries if t > now_ns), None,
                ),
                **roles,
            }
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            self.log.warning(f"角色输入未就绪：{exc}")
        self.msgbus.publish(
            topic=self.topic, msg=self.current.copy(), external_pub=False,
        )

    def on_save(self):
        # 原生钩子：只导出必要业务锚点，实际保存流程沿 D12。
        anchor = {
            "venue": self.venue.value, "product": self.product,
            "metric": self.metric,
            "main_id": self.last_main_id.value if self.last_main_id else None,
            "expiration_ns": self.last_main_expiration_ns,
        }
        return {"term_anchor": json.dumps(anchor).encode("utf-8")}

    def on_load(self, state):
        anchor = json.loads(state["term_anchor"].decode("utf-8"))
        if (anchor["venue"], anchor["product"], anchor["metric"]) != (
            self.venue.value, self.product, self.metric,
        ):
            raise ValueError("主力锚点与当前品种或排名配置不匹配")
        main_id = (InstrumentId.from_str(anchor["main_id"])
                   if anchor["main_id"] else None)
        expiry_ns = int(anchor["expiration_ns"])
        if (main_id is None and expiry_ns != 0) or (
            main_id is not None and expiry_ns <= 0
        ):
            raise ValueError("主力锚点不完整")
        self.last_main_id, self.last_main_expiration_ns = main_id, expiry_ns

    def on_stop(self):
        self.clock.cancel_timers()
```

示例使用启动、交易日生效、上市及到期事件刷新；边界刷新继续使用当前交易日同一份昨日统计和历史主力锚点，不读取当日累计量。主力空结果或异常只影响当前输出，不清除 `last_main_id/last_main_expiration_ns`。`ready=True` 表示本次资料计算完成，不保证所有角色非空；策略还须检查其需要的角色和快照有效期。资料迟到或错误时发布未就绪结果，不静默沿用旧映射；资料补齐后的重试／文件更新触发属于必要接线，示例不实现文件监控器。日历应覆盖运行区间；Live 新合约或新增交易日资料进入后需更新相应定时事件。

原生 [Actor.on_save/on_load](/Users/kerry/work/code1/nautilus_trader/nautilus_trader/common/actor.pyx:208) 只提供保存／加载入口；上面的状态编码是必要业务扩展，不是完整持久化方案。实际保存、成功确认及启动加载沿 [D12](12_LIVE_RECOVERY_STATE_BOUNDARY_2026-12-07.md)。正常停机保存不能自动覆盖崩溃；重启必须恢复有效锚点或按一致起点重放，恢复不完整时保持输入未就绪，不能把它当作首次新建序列。不要手工调用钩子就认定状态已经落盘。

策略先用原生 `self.msgbus.subscribe(topic=..., handler=...)` 接收结果，停止时对应退订，并由框架提供 `actor.current` 的当前快照以处理启动顺序。消费者在首根决策 Bar 前检查本交易日、所需角色和 `valid_until_ns`，不能把收到通知等同于已允许发单。同刻的边界回调、Bar 和策略决策顺序沿 D15 装配核验。示例是同进程通信；D03 的独立进程部署各自创建本地 Actor，跨进程只传资料／结果，不共享 Cache 实例。

### Live 与回测装配同一 Actor

```python
# 原生调用：FuturesContract.from_dict、BacktestEngine.add_instrument／add_actor、
# Trader.add_actor；合约文件解析及 FuturesTermActor 为上面的项目组合。
from nautilus_trader.model.instruments import FuturesContract

contracts = [FuturesContract.from_dict(row) for row in contract_definitions]


def make_term_actor():
    return FuturesTermActor(
        venue="CFFEX", product="IF", kind="stock_index",
        schedule_file="sessions.json", reference_dir="daily_stats",
    )


# 在回测装配中：先注册合约，再注册 Actor；引擎输入推进历史时钟。
for contract in contracts:
    engine.add_instrument(contract)
engine.add_actor(make_term_actor())

# 在独立的 Live 装配中：文件合约已进入节点数据／Cache，再注册另一实例。
node.trader.add_actor(make_term_actor())

# 商品使用同一类；commodity_metric 可二选一，默认 open_interest。
commodity_actor = FuturesTermActor(
    venue="SHFE", product="RB", kind="commodity",
    schedule_file="commodity_sessions.json", reference_dir="daily_stats",
    commodity_metric="volume",
)
```

上述 Live／回测片段分别位于各自已经创建的节点／引擎中，不是同时驱动同一个 Actor 或共用时钟。文件格式和排序函数相同，运行状态隔离；原生时钟由注册过程提供，不在 Actor 内创建第二套系统时钟。

### 角色变化转为原生换月记录

```python
# 必要适配：只在角色的真实合约变化时构造记录。
# reference_prices 来自切换时已经可用、口径一致的文件参考价。
def make_transition(old_id, new_id, effective_ns, reference_prices):
    if old_id is None or new_id is None or old_id == new_id:
        return None
    return {
        "transition_time_ns": effective_ns,
        "pre_instrument_id": old_id.value,
        "post_instrument_id": new_id.value,
        "pre_price": str(reference_prices[old_id]),
        "post_price": str(reference_prices[new_id]),
    }
```

每个需要连续行情的角色独立维护换月链，参考价格来源、可见性及正数等条件先校验，再使用下方原生历史／订阅入口。角色暂缺时保持对应输入未就绪，不伪造合约或参考价。第一段尚无换月记录时使用普通单合约行情入口；原生连续订阅要求非空记录，不生成虚假换月来满足接口。

当前本地原生实现对相同连续目标的重复订阅直接返回，不能用重复 `subscribe_bars()` 更新活动换月表。新资料引起的订阅更新、边界缓冲与指标接续需单独接线验证；不调用内核私有方法冒充公开能力，不因行情切换重置指标或修改真实成交成本。日常角色更新已经确认，不代表动态连续订阅更新接口已经实现。

### 连续复权分钟 Bar：历史请求与订阅

```python
# 原生实现定位：nautilus_trader/common/actor.pyx::Actor.request_aggregated_bars（L3931）。
# 先采用上表匹配的官方已实现示例；原生源码用于核对行为及补齐缺口。
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import ContinuousFutureAdjustmentType


def prepare_continuous_input(self, visible_transitions, history_start, history_end):
    # 位于已注册 NT Strategy／Actor 中；RB.SHFE 是计算用连续标识。
    target = BarType.from_str(
        "RB.SHFE-1-MINUTE-LAST-INTERNAL@1-MINUTE-EXTERNAL",
    )
    params = {
        "continuous_future_transitions": visible_transitions,
        "continuous_future_adjustment_mode": (
            ContinuousFutureAdjustmentType.BACKWARD_SPREAD
        ),
    }

    def after_history(_request_id):
        self.subscribe_bars(target, params=params)

    self.request_aggregated_bars(
        [target],
        start=history_start,
        end=history_end,
        callback=after_history,
        params=params,
    )
```

`BarType`、调整枚举、`request_aggregated_bars()` 和 `subscribe_bars()` 均为 NT 原生入口。本例从真实合约外部一分钟 Bar 生成内部连续目标；历史结果进入 `on_historical_data()`，订阅结果进入 `on_bar()`。`BACKWARD_SPREAD` 仅用于演示，不作为已确认的默认复权方式。

`visible_transitions` 是 Actor 角色变化与文件参考价格经适配得到的、当前准备时刻已可见且符合原生格式的非空换月资料，包含切换时间、前后真实合约及参考价格；NT 不负责其业务来源和可见性。回测不能把全区间未来才确定的换月价格提前放入该参数。历史覆盖、请求异常及实时接续仍由现有生命周期核验，完成回调本身不表示已经允许交易。

### 真实合约 Tick：订阅、报价与订单准备

```python
# 原生实现定位：nautilus_trader/common/factories.pyx::OrderFactory.limit（L312）。
# 先采用上表匹配的官方已实现示例；原生源码用于核对行为及补齐缺口。
from nautilus_trader.model.enums import OrderSide


def subscribe_execution_quotes(self, real_instrument_id):
    self.subscribe_quote_ticks(real_instrument_id)


def build_real_buy_limit(self, real_instrument_id, quantity):
    quote = self.cache.quote_tick(real_instrument_id)
    if quote is None:
        raise ValueError("真实合约报价尚未就绪")
    return self.order_factory.limit(
        instrument_id=real_instrument_id,
        order_side=OrderSide.BUY,
        quantity=quantity,
        price=quote.ask_price,
    )
```

这里以原生 QuoteTick 和买入限价单举例；`real_instrument_id` 已由执行规划解析，`quantity` 为 NT Quantity，买单取卖一价仅演示价格来自真实合约 Tick，不确定具体定价算法。行情时效和通道检查沿用已有执行要求，不从连续复权 Bar 取实际报单价格。

返回的实际订单仍须进入已确认的统一执行入口，完成本户预留、风控和会话检查；执行代理最终复用原生提交调用：

```python
# 原生实现定位：nautilus_trader/trading/strategy.pyx::Strategy.submit_order（L805）。
# 先采用上表匹配的官方已实现示例；原生源码用于核对行为及补齐缺口。
# 位于已经装配统一执行检查的路径中，不是绕过检查的独立入口。
executor.submit_order(order, position_id=position_id)
```

`order_factory.limit()`、Cache 报价查询及 `Strategy.submit_order()` 为原生能力。真实合约选择、今昨平仓及是否迁移旧仓仍由现有执行规划负责，示例不在行情切换时自动下换月单，也不直接修改 Position。

### 回测：分钟 Bar 作输入，真实合约 QuoteTick 作撮合输入

```python
# 项目组合／业务补充示意；不是 NT 已提供的完整业务实现。
# 先核对上表官方示例；只有未覆盖的业务规则采用本补充。
def wire_quote_tick_backtest(engine, venue_settings,
                            raw_contract_minute_bars, real_contract_quote_ticks):
    engine.add_venue(
        **venue_settings,
        bar_execution=False,
        trade_execution=False,
    )
    engine.add_data(raw_contract_minute_bars)
    engine.add_data(real_contract_quote_ticks)
```

`add_venue()`、`add_data()` 为 NT BacktestEngine 原生接口。`venue_settings` 来自已有装配，提供 venue、oms_type、account_type、starting_balances 等必要参数，不含本例已显式给出的两个执行开关；账户、资金及费用模型继续遵守 D08／D11。本例仅展示一处 Venue 装配，不向多个 Venue 重复发放本户本金。

本例选用真实合约 QuoteTick，因此关闭 TradeTick 和 Bar 执行，QuoteTick 驱动盘口与模拟撮合；真实合约原始分钟 Bar 供前述连续行情处理和策略计算。合约注册、数据源／目录、策略及数据时间范围需由现有回测装配提供；历史请求的数据服务不能仅凭两次 `add_data()` 就认定已经完成。使用其他 Tick 类型时按 D05 核对相应配置，不在此扩展新的撮合方案。

## 初步可行性与后续范围

本地 NT 源码已有连续行情的历史请求、实时订阅、分段处理及复权计算；既有测试用例也覆盖连续行情的历史请求与订阅接续。因此，原生能够承担连续拼接和通用复权计算，整体方案具备可行基础。

该判断来自源码、说明及既有测试用例的核对；补充的简短调用片段已核验语法及对应源码接口，本次未执行部署 SDK 的运行验证，也未验证 Bomber 完整接入。后续围绕现有数据样本核对价格口径、资料可见性及新旧真实合约交易链路，不据此宣布 Live／回测接线已经完成。

本项已确认文件参考资料、商品可选昨日持仓量／成交量与股指昨日成交量、主力只向更晚到期合约前移不回退、次主力从本次主力之后的有效候选取最活跃者且允许每日变化／无候选为空、独立近远月及交易日／到期边界；Live／回测共用有状态 NT Actor，不加连续天数确认或固定提前换月。具体复权方式与现有复权因子的等价性已在下节核验（乘性 `BACKWARD_RATIO` 与 `pcr_factor` 比值一致）；活动连续订阅更新、指标接续、真实持仓换月政策和部署 SDK 能力仍待后续核验。示例展示必要接线，不新增服务、规则语言或完整文件监控／恢复系统。上述口径的实现与本地运行核验见下节。

### 实现与运行核验（2026-12-08）

项目代码直接依赖 ``nautilus_trader``，不使用替身模块；运行环境 ``/workspace/worker/env/nautilus-uv/bin/python``（nautilus_trader 1.231.0，Python 3.12）。

| 位置 | 内容 |
| --- | --- |
| `futures_term/files.py` | 合约／交易日历／昨日统计／复权参考价文件适配；合约直接转 `FuturesContract` |
| `futures_term/roles.py` | 有状态四角色选择；主力只前移、次主力从本次主力之后候选取最活跃者 |
| `futures_term/actor.py` | `FuturesTermActor`：NT `Actor`／`Clock`／`Cache`／`MessageBus`，含 `on_save`／`on_load` 锚点编码 |
| `futures_term/transitions.py` | 角色变化转原生换月记录；参考价按切换时点取当时可见版本 |
| `futures_term/continuous.py` | `request_aggregated_bars`／`subscribe_bars` 接线；`BarType` 与调整枚举均为 NT 原生 |
| `futures_term/execution.py` | 真实合约 `subscribe_quote_ticks` 与 `OrderFactory.limit` |
| `futures_term/wiring.py` | 回测／Live 装配入口（`add_instrument`／`add_actor`，QuoteTick 驱动撮合） |
| `demo/`、`tests/` | 五个可运行演示；单测基于 NT `TestClock`／`Cache`／`MessageBus`／`Portfolio` |
| `demo/realdata.py` | 真实 CTP feather 适配：`fut_basic` → `FuturesContract`、`daily` → 交易日历／昨日统计、`kline` → 分钟 `Bar` |
| `demo/run_real_data.py` | 真实数据全链路演示：四角色 → 换月 → `BACKWARD_SPREAD` 复权（RB／IF，2026-01-05—05-29） |
| `demo/run_adjustment_factor.py` | 复权因子核验：`fut_adjustment_factors` 语义、因子链与 D13 主力对照、`BACKWARD_RATIO` 等价性（RB） |

本地运行结果：

- `python -m unittest discover -s tests -t .`：77 项通过，覆盖四角色规则、文件校验、换月链、Actor 边界刷新与锚点恢复。
- `python -m demo.run_roles`：2026-12-07／08 主力保持 RB2705，12-09 前移 RB2710、次主力为空，并生成 RB2705→RB2710 换月记录。
- `python -m demo.run_continuous_bars`：仅 `add_data` 时历史为空，订阅段收到连续目标 Bar（3555／3556）。
- `python -m demo.run_continuous_history`：临时 Parquet 目录加 `BacktestNode`，历史请求返回 `BACKWARD_SPREAD` 序列 3546—3550（前段 +50）与 3550—3554（新合约不调整），随后订阅接续。
- `python -m demo.run_real_data`：真实 CTP 数据 2026-01-05—05-29（95 个交易日）。RB 主力 2026-04-03 由 rb2605 前移至 rb2610（旧口径 04-07），次主力 2026-03-18 切至 rb2610；IF 按昨日成交量于 2026-03-20 前移 IF2603→IF2606（旧口径 03-19）。真实分钟 Bar 经 `BACKWARD_SPREAD` 前段 +31（rb2605 收盘 3106 → rb2610 收盘 3137），换月同刻价差由 +31 变为 0，订阅段 rb2610 原值不调整；演示只取日盘 09:00—15:00，夜盘归属约定不在本例范围。
- `python -m demo.run_adjustment_factor`：`fut_adjustment_factors` 每段 `pcr_factor`／`pcr_cumfactor` 恒定且满足链式乘积，`pcr_factor` 等于换月前一日收盘比 pre/post（RB2605→RB2610 为 0.990118）；RB 因子主力链与 D13 快照逐日一致（95/95），IF 因子链为逐月链、与 D13 不同 49 天，不能按日期直接套用。同一批分钟 Bar 上 `BACKWARD_RATIO` 的旧段乘数 1.009980 与因子比值 `cum_pre/cum_post` 相差 2.2e-7，逐根取整后与 `BACKWARD_SPREAD` 在该日无价位差异，换月同刻 3094→3125 与 rb2610 真实 3125 衔接。

仍未核验：活动连续订阅在新换月资料到达后的更新、指标接续、真实持仓换月政策、Live 文件监控与崩溃恢复；单测与演示不替代部署 SDK 运行验证。

### NT 与当前框架参照

- [Actor.request_aggregated_bars：连续历史请求入口](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/common/actor.pyx#L3931)、[subscribe_quote_ticks：真实合约报价订阅](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/common/actor.pyx#L1633)
- [Cache.quote_tick：原生报价查询](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/cache/cache.pyx#L3204)、[OrderFactory.limit：原生限价单创建](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/common/factories.pyx#L312)
- [BacktestEngine.add_venue：撮合开关](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/backtest/engine.pyx#L502)、[add_data：回测数据输入](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/backtest/engine.pyx#L783)
- [NT 连续期货说明（固定源码基线）](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/docs/concepts/continuous_futures.md)
- [ContinuousFutureAdjustmentType](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/model/enums.py#L196)
- [BarBuilder 复权计算入口](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/data/aggregation.pyx#L201)
- [DataEngine 连续行情订阅入口](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/nautilus_trader/data/engine.pyx#L4363)
- [连续行情历史请求与订阅接续用例](https://github.com/nautechsystems/nautilus_trader/blob/1724de21fc92a301f936c6b2328db63d6aba701c/tests/acceptance_tests/test_backtest.py#L2998)
- [旧版抽取参考：框架职责](../../../bomber/framework/README.md)、[角色及可见时间管理](../../../bomber/framework/datahub/sector_roles.py)、[角色价格管理](../../../bomber/framework/datahub/role_prices.py)、[现有因子处理](../../../bomber/framework/dataprep/history/factors.py)

相关入口：[确认内容目录](README.md)、[目标仓位 D01](01_STRATEGY_VIRTUAL_ACCOUNT_TARGET_POSITION_2026-12-03.md)、[部署约束 D03](03_EXECUTION_DEPLOYMENT_2026-12-04.md)、[平仓选择 D04](04_CLOSE_POSITION_EXECUTION_2026-12-04.md)、[Bar／Tick 与算法 D05](05_EXECUTION_ALGORITHM_TEMPLATE_2026-12-05.md)、[共享资金及预留 D08](08_RISK_FUNDS_RESERVATION_2026-12-06.md)、[原生虚拟户 D11](11_NATIVE_VIRTUAL_ACCOUNT_PORTFOLIO_2026-12-06.md)。
