# 著名学者引用智能体

追踪上海交通大学俞凯（[OpenAlex A5043098653](https://openalex.org/A5043098653)）的代表作如何被后续研究使用。系统将引用原句、参考文献、正文位置、论文署名和学术荣誉来源整理为可回查的中文 HTML 报告，并导出 CSV 与 JSONL 证据表。

**当前版本仅支持俞凯。** 适合回答“哪些论文实际采用或扩展了这项工作”“哪些经核验的学者参与了这些论文”等问题。系统优先核查有正向线索的论文，达到配额后提前停止，因此结果不能用于估算全部引用中的正向比例。

## 快速开始

以下命令使用 PowerShell 和 Python 3.12。命令行调查无需安装前端依赖。

~~~powershell
git clone https://github.com/wengzheng2006/scholar-citation-agent.git
Set-Location scholar-citation-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -X utf8 run.py tools check-roster
~~~

已有 .env 时跳过复制。名册检查可离线执行。完整调查需要联网并会产生模型调用费用。将下列变量写入本机 [.env](.env.example) 或进程环境，切勿将真实密钥提交到仓库。

| 变量 | 用途 |
| --- | --- |
| `LLM_API_KEY` | 模型服务密钥，默认使用 Bearer 认证。DeepSeek 官方地址仍兼容旧的 `DEEPSEEK_API_KEY` |
| `LLM_BASE_URL` | 默认 `https://api.deepseek.com`。填服务根路径（按服务要求含版本号）或以 `/chat/completions` 结尾的完整地址 |
| `LLM_MODEL` | 模型标识，默认服务沿用 `deepseek-flash`，其他服务必须填写 |
| `LLM_INPUT_USD`、`LLM_OUTPUT_USD` | 每百万输入、输出 Token 的美元单价。自定义模型使用默认调查预算时两者都要填 |
| `LLM_CACHED_INPUT_USD` | 可选，缓存命中输入的单价，留空按普通输入计费 |
| `OPENALEX_API_KEY` | 推荐配置，用于索引访问及 OpenAlex XML 正文获取 |
| `S2_API_KEY` | 可选，用于 Semantic Scholar 引用语境，也接受 `SEMANTIC_SCHOLAR_API_KEY` |

### 切换模型服务

网页与命令行共用根目录的 `.env`，同名进程环境变量优先。接口须兼容 OpenAI Chat Completions，返回非流式 `choices[0].message.content` 字符串。只提供原生 Messages 或 Responses 的服务需通过兼容网关接入。切换服务时同时替换密钥、地址、模型和单价。只向可信服务发送调查材料。已有调查续跑会保留已完成的步骤，如需用新模型重做全部判定，请新建任务。

第三方服务示例（地址、模型和价格仅为示例，请按实际服务替换）：

~~~dotenv
LLM_BASE_URL=https://gateway.example.org/v1
LLM_MODEL=your-model-id
LLM_API_KEY=your-key
LLM_INPUT_USD=1.0
LLM_OUTPUT_USD=2.0
~~~

本地免鉴权服务示例：

~~~dotenv
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_MODEL=local-model-id
LLM_AUTH=none
LLM_INPUT_USD=0
LLM_OUTPUT_USD=0
~~~

远程接口要求 HTTPS。仅本机回环地址允许 HTTP 和 `LLM_AUTH=none`。默认 DeepSeek Flash 继续使用项目原有估算单价，可以手动覆盖。启用 Token 或美元预算时，服务须返回相应用量，缺失时调查暂停。美元估算使用 `usage.prompt_tokens` 和 `usage.completion_tokens`，实际费用以服务商账单为准。

- 服务不接受 `response_format` 时设置 `LLM_JSON_MODE=false`，模型仍须按提示返回 JSON，允许外层 Markdown 代码块。
- 服务不接受固定温度时设置 `LLM_SEND_TEMPERATURE=false`。如需更换输出上限字段，设置 `LLM_TOKEN_FIELD=max_completion_tokens`。
- 仅 DeepSeek 官方地址默认发送关闭思考的参数。设置 `LLM_DISABLE_THINKING=false` 可省略此参数。
- `LLM_TIMEOUT` 是读取超时秒数，默认 60。

先执行离线配置检查。第二条命令可选，会发送一次合成测试请求，可能产生少量费用。

~~~powershell
python -X utf8 run.py tools check-llm
python -X utf8 run.py tools check-llm --live
~~~

### 命令行调查

启动交互向导，按回车接受默认值。保存配置后输入 `y` 启动调查，或稍后使用任务编号续跑。

~~~powershell
python -X utf8 run.py wizard
python -X utf8 run.py tasks
~~~

### 本地网页

网页使用 FastAPI、React、TypeScript 和 Vite。先安装 Node.js 和 pnpm，建议使用 Node.js 24。首次使用或前端源码更新后，在仓库根目录执行以下命令。

~~~powershell
python -m pip install -r requirements-web.txt
Set-Location frontend
pnpm install --frozen-lockfile --node-linker=hoisted --ignore-scripts
pnpm run build
Set-Location ..
python -X utf8 run.py web
~~~

打开 [本地工作台](http://127.0.0.1:8000)，新建调查并确认预算。点击「预览并选择代表作」，填写关注关键词时，预览列表按设定的代表作数量优先展示系统推荐作品，其余按 OpenAlex 总被引量降序排列。未填关键词时，按代表作数量上限置顶通过筛选的优先推荐作品，其余按总被引量降序排列。手动指定作品时，列表仍按总被引量降序排列。搜索保留原顺序，被引量未知的作品排在同组最后。可按题名或 OpenAlex ID 搜索、勾选、移除，或重新推荐。点击「核对所选作品的区间估算」可补查手动勾选的作品。确认后按选中顺序写入作品 ID，可立即启动或先保存。跳过预览时，留空作品 ID 表示启动后自动选篇。可在调查记录中查看阶段进度、暂停或继续任务、展开原句和下载证据表。下次启动只需运行 `python -X utf8 run.py web`。服务默认仅监听本机，请勿直接暴露到公网。

## 使用 JSON 配置

配置由向导或网页保存在本地。首次使用时，向导默认选择 1 篇代表作，目标为 1 篇正向论文，引用截止日期为当天。引用日期按用户设定的起止区间筛选，含首尾两天。索引中的发表日期可能对应不同版本，故同日或早于代表作发表的引用记录也可进入核查。

运行 `wizard` 后可先保存而不启动。将下方任务编号替换成向导显示的编号，先执行 `select` 查看选篇与索引，再用 `resume` 继续其余阶段。

~~~powershell
$id = "替换为任务编号"
python -X utf8 run.py select --config "investigations/$id/config.json" --output "investigations/$id/output"
python -X utf8 run.py resume $id
~~~

| 配置项 | 调整方式 |
| --- | --- |
| `teacher` | 填写姓名和身份线索。ORCID、Semantic Scholar ID 可交叉核验，个人主页链接用于留档 |
| `scope` | 设置代表作年份、数量和引用日期。指定 `representative_ids` 时使用 OpenAlex 作品 ID，数量须与 `representative_count` 一致 |
| `focus.priority` | 候选核查优先级，默认依次为 prestige（作者声望）、keywords（关键词相关性）、citation_types（引用类型）。三项各出现一次，缺少关键词或关注类型时跳过相应维度 |
| `sources` | 设置引用索引和 PDF 路线。需保留 Semantic Scholar 索引或在线语境获取 |
| `positive_discovery` | `target_per_work` 设置每篇配额，`target_overrides` 按作品 ID 覆盖。每批最多核查 3 篇，最后差 1 篇时逐篇核查 |
| `budget` | 可限制 HTTP 请求、模型调用、Token 和预估费用。实际费用以服务商账单为准 |

可在配置顶层增加 `focus`。关键词只需填写一组。启动后若填写了问题或关键词，系统最多额外调用一次模型，识别调查目标、核心词、通用词与别名。模型错误时使用本地规则，触及预算会暂停。任务内按输入、模型、提示词及策略指纹复用结果。仅填写引用类型时不发起解析调用。调查详情和报告展示分类依据。

~~~json
{
  "focus": {
    "research_directions": ["Text-to-SQL"],
    "citation_types": ["ADOPT", "EXTEND"],
    "question": "后续研究采用了哪些方法，又做了哪些扩展？"
  }
}
~~~

## 代表作预览与可行性

- 网页预览使用本地关键词规则和已配置的索引缓存，不创建调查或调用模型。每次预览独立受 HTTP 上限及主机间隔约束，显示实际请求次数，不计入之后的调查。正式启动时按原规则解析调查目标。网页确认后作品固定，命令行自动选篇可使用模型补充的别名。
- 只选 OpenAlex 索引时，单一版本的被引数不足配额或区间内候选不足配额都会触发跳过。网页区间估算使用去重前的索引数，正式自动选篇在索引完整时检查合并版本后的论文数。启用 Semantic Scholar 索引时不单凭 OpenAlex 数量排除作品。
- 自动预查最多检查请求篇数加 8 篇作品。填写了关键词却无匹配时，系统提示调整条件或手动指定，不用无关作品补足数量。预览中仍可手动选取低储备或未命中的论文。正式调查仍需逐篇验证正向引用，候选数无法保证最终达标。
- 多关键词选篇时，若还含具体主题，benchmark、dataset 及其复数和 cross-domain 按通用词计分。此处理仅影响代表作推荐。

## 如何核验证据

1. **选篇与索引**（`select`）。对齐学者身份，选择代表作，合并 DOI、arXiv 和题名可识别的论文版本。自动选篇优先识别关键词或重点问题中的作品 ID、完整题名和唯一的题名前缀（如 LGESQL），再按题名和摘要节选的主题得分、公开全文线索和发表时间从新到旧选择。作者角色和被引次数均不参与排序。指定作品时沿用输入顺序。
2. **定向检索**（`discovery`）。按引用论文汇总可获取的片段，初筛正向候选进入全文核查。片段残缺但有明确关联原句时补查全文。整篇代表作的候选均缺片段时，轮流探查可能有公开正文的候选，每篇代表作最多 3 篇、全任务最多 5 篇。来源中断且尚未达标时由用户决定继续调查或生成阶段报告。先复核缓存中的成功来源，再按可用条件尝试 OpenAlex XML、arXiv HTML、公开 PDF。程序定位参考文献和正文标记，模型判断归属及用途。首轮没有确认正向用途的论文会对已定位窗口进行独立复核。
3. **声望核验**（`prominence`）。结合论文署名、[本地名册](data/prominence/survey-rules.json)及按需补查的官方网页核对身份、荣誉和机构。核查按自定义顺序逐项比较，声望使用暂定档位，关键词按加权主题分比较，引用类型按初筛用途是否命中比较。最终等级以核验结果为准。S、A、B 对应不同荣誉层级，C 仅表示影响力指标线索，U 表示待核。
4. **报告生成**（`report`）。按论文去重计入配额，保留多处证据。程序校验模型生成的论述及证据编号，再输出报告。共同署名会单独标注，论文中的评价不能直接归为某位署名者的个人观点。

正向用途包括方法采用（`ADOPT`）、扩展（`EXTEND`）、明确肯定（`PRAISE`）、资源复用（`RESOURCE_REUSE`）和已实施的设计启发（`IMPLEMENTED_INSPIRATION`）。仅作背景介绍或罗列已有基线成绩不足以入选。

### 引用来源与分页续跑

- 引用区间只约束引用论文，代表作使用独立的出版年份范围。省略 `citing_from` 时不设引用起始日期。引文关联、全文定位和正向用途判定仍须通过。
- `W-09/discovery/coverage.json` 中的 `citation_status` 区分取得候选（AVAILABLE）、已查索引区间内未发现记录（EMPTY）、筛选后无候选（FILTERED）、来源失败（FAILED）、来源不完整（PARTIAL）及信息不足（UNKNOWN）。仅完整查完且没有区间记录时才标记 EMPTY。该结果只覆盖所查索引。
- Semantic Scholar 按论文标识合并版本别名，校验分页后保存快照。索引和语境使用同一批成功数据。未达标时若来源因限流、超时或服务错误中断，任务会保存检索断点并暂停，等待用户选择。继续调查会沿成功分页读取到缺页，复用已选代表作。达到配额时仍显示来源缺口，但不会为补齐分页自动重跑。
- 历史任务沿用原索引快照。如需对旧调查应用新的日期范围，请新建调查。

### 配额未满时的全文补查

常规核查完成后，若某篇代表作仍有缺口，系统才会补查有公开正文线索的论文。按语境待核、无片段、相关背景的顺序，每轮每篇代表作最多核查一篇，达标即停。待核片段需有可用原句及主题或用途线索。无片段候选需有标题重合或核心关键词命中。背景片段同时需要主题和用途线索。初筛明确非正向、初筛出错和无公开来源线索的候选不进入这条补查路径。

补查每篇代表作最多 3 篇，整次调查最多 5 篇。完全无片段的代表作继续使用原有独立探查限额。补查复用正文缓存，单篇最多实际请求 2 次（含重定向），不重试同一请求，下载总时限 12 秒，首次尝试最多占一半，后续来源可使用剩余时间。始终遵守环境变量中更短的单篇和单来源限制。选候选不额外请求摘要或调用模型，核查仍需正常的全文定位、模型判定及必要的复核。下载上限不包含模型耗时、作者核验等后续步骤。

调查详情及 HTML 报告展示补查结果。`W-09/discovery/coverage.json` 中的 `supplement` 单独统计每篇代表作的补查数、来源类型、定位及新增正向数、正文 HTTP 请求和用时，已计入整体结果。

## 结果与续跑

向导和网页共用 `investigations/<任务编号>/output/`，配置保存在其上一级的 `config.json`。直接指定 `--output` 的调查独立于网页任务列表。下列路径相对于本轮输出目录。

| 路径 | 内容 |
| --- | --- |
| `W-11/report.html` | 主报告，含逐篇分析、覆盖限制和原文链接 |
| `W-11/positive-selection.json` | 最终入选论文、等级、证据编号和配额缺口 |
| `W-11/evidence-appendix.csv`、`W-11/evidence-appendix.jsonl` | 证据表 |
| `W-09/selection.json` | 学者身份、代表作和索引快照引用 |
| `W-09/discovery/` | 片段初筛、核查队列、正文快照、覆盖和耗时统计 |
| `prominence/` | 署名、荣誉及机构的核验记录 |
| `pipeline.json`、`call-budget.json` | 已完成阶段、暂停原因及累计用量 |

- **调查中断后的选择**。在任务详情中点击“继续调查”可以按原断点联网续跑，可能消耗预算。点击“根据现有资料生成报告”仅汇总已保存的资料，不联网、不调用模型。阶段报告和证据表保存在 `W-11-partial/`，不会改写正式报告、断点或预算。选篇前只展示调查范围，初筛候选不计为全文确认，声望阶段未完成时标注待核。之后仍可继续原任务，需要更新阶段报告时再次生成。
- **命令行离线生成**。网页或向导任务用 `python -X utf8 run.py partial-report <任务编号>`，独立调查用 `python -X utf8 run.py partial-report --output <原输出目录>`。正在运行的调查需先暂停。
- **查看进度和续跑**。将任务编号代入 `python run.py status <任务编号>` 或 `python run.py resume <任务编号>`。预算耗尽时可提高对应上限。直接使用 JSON 的任务用原配置和原输出目录重跑 `all`。变更调查范围、来源或配额时使用新目录。
- **配额未满**。先查看 `W-09/discovery/coverage.json` 的停止原因，再检查 `context-sources.json` 和 `acquisition.json`。候选耗尽、语境缺失和正文超时都会限制覆盖，不能据此断言不存在其他正向引用。
- **缓存与超时**。跨任务缓存默认位于 `.scholar-cache/`，压缩内容上限 256 MiB，正文有效期 30 天，元数据 3 天。可通过 `SCHOLAR_CACHE_DIR` 和 `SCHOLAR_CACHE_MIB` 调整。单篇和单来源请求时限默认分别为 45 秒、15 秒，可设置 `SCHOLAR_PAPER_TIMEOUT` 和 `SCHOLAR_SOURCE_TIMEOUT`。这些时限不覆盖整轮调查。
- **数据与隐私**。联网调查会向学术数据源请求论文和作者信息，并将相关文本、署名材料和调查问题发送给模型服务。请避免输入敏感信息。报告使用相对链接，迁移时保留完整输出目录，分享前检查材料的使用权限。

## 第三方资料

仓库附有 [academic-awards 许可](data/prominence/academic-awards-LICENSE.txt) 和 [best 许可](data/prominence/best-LICENSE.txt)。这些声明适用于相应第三方资料。引用调查结论前请复核原文和荣誉来源。

## 作者身份与荣誉补查

声望阶段只核验全文确认正向的引用论文作者。项目默认在 [survey-rules.json](data/prominence/survey-rules.json) 中设置 `online_honor_lookup_limit` 为 8，按候选人数计。设为 0 可关闭在线荣誉补查，未配置该字段的旧规则也保持关闭。该设置不影响其他联网步骤或模型调用。

- 优先使用本地荣誉材料。人工复核记录保存在 [manual-honors.json](data/prominence/manual-honors.json)，限定适用论文。专项[作者身份材料](data/prominence/verified-paper-authors.json)按 DOI、署名位置及姓名匹配，并排除身份冲突。身份材料本身不能证明荣誉。
- 对只有指标或缺少本地荣誉线索的作者，优先跨论文分配补查名额。系统将作者姓名与荣誉检索词发送给 DuckDuckGo Lite，每人最多读取两个搜索结果中的学会或高校页面。未获得线索时再查 AAAI 和 AIMBE 名录。搜索受限时，本轮后续候选跳过通用搜索。请求受调查总预算和主机预算限制。
- 模型核对署名、机构、身份标识及原文摘录。网页线索不直接确定等级。证据不足或等级矛盾时保留待核。已核荣誉、仅指标、待核及未获得有效判定分别统计。
- 在 `W-11/positive-authors.html` 查看逐人核验结果。`prominence/prominence-attempts.jsonl` 保存补查过程和来源，`prominence/honor-web-pages/` 保存命中页面的文本快照。原始页面按 SHA-256 命名。
- 使用 `python run.py tools check-roster` 离线检查名册。`python run.py tools import-manual-honors` 适用于协作者既有复核记录格式和预设姓名映射，建议先通过 `--output` 导出至新文件复核。名册变更会使旧调查的核查顺序失效，使用新任务目录运行。

## 调查偏好与离线回放

在 `focus.research_directions` 中填写关键词。用户配置的 `focus.priority` 仍按先后顺序逐项比较。未填写关键词时跳过该维度，问题中提到的词不会自行加入关键词列表。仅在有效维度和补查顺序均相同时，才参考调查目标线索。方法线索可通过别名、完整题名、无歧义的作者年份或同一引用标记关联的完整点名句识别。所有线索都需要全文核查。

同一概念及其别名仅按最强位置计一次。自动选篇时标题权重 3，摘要节选 2。候选核查时初筛正向片段权重 3，标题 1，已有摘要节选 0.5，背景与待核片段不计分。仅在填写关键词时，才随 OpenAlex 和 Semantic Scholar 的候选列表请求获取摘要，不单独查论文详情。合并版本时优先采用主记录的摘要，缺失时沿用同一作品其他版本的节选。旧快照中缺少的摘要不会自动补抓。每个概念乘以 `min(2, 1 + ln((N+1)/(df+1)))`，N 是去重论文数，df 是命中该概念的论文数。通用词再乘 0.25，通用词总贡献最多 1 分。自动选篇和每篇代表作的候选池分别计算。

- `W-09/investigation-goals.json` 和 `W-09/keyword-analysis.json` 记录调查目标、别名与分类依据。
- `W-09/discovery/keyword-statistics.json` 和 `screened-queue.json` 记录各池词频、分数、命中位置和排序依据。
- 使用 `python -m agent.offline_intent_review investigations/<任务编号>/output/W-09 tmp/replay.json` 比较第一轮与当前规则。可用 `--focus` 指定一个只包含关注偏好的 JSON 对象。输出路径必须是历史任务外的新文件。回放仅按本地规则重排存档队列，未复核的候选标记为未知。回放不会重新选篇、请求网络或调用模型。
