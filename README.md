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
| `DEEPSEEK_API_KEY` | 完整调查必需，使用 DeepSeek Flash 进行语义判断、身份核验和报告写作 |
| `OPENALEX_API_KEY` | 推荐配置，用于索引访问及 OpenAlex XML 正文获取 |
| `S2_API_KEY` | 可选，用于 Semantic Scholar 引用语境，也接受 `SEMANTIC_SCHOLAR_API_KEY` |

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

打开 [本地工作台](http://127.0.0.1:8000)，新建调查并确认预算。可在调查记录中查看阶段进度、暂停或继续任务、展开原句和下载证据表。下次启动只需运行 `python -X utf8 run.py web`。服务默认仅监听本机，请勿直接暴露到公网。

## 使用 JSON 配置

配置由向导或网页保存在本地。首次使用时，向导默认选择 1 篇代表作，目标为 1 篇正向论文，引用截止日期为当天。后续论文须晚于对应代表作。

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

可在配置顶层增加 `focus`。关注词按标题和摘要摘录匹配，建议使用英文论文中的常见写法。偏好影响选篇、同档核查顺序和报告写作，所有入选论文仍须满足相同的原文证据要求。

~~~json
{
  "focus": {
    "research_directions": ["Text-to-SQL"],
    "citation_types": ["ADOPT", "EXTEND"],
    "question": "后续研究采用了哪些方法，又做了哪些扩展？"
  }
}
~~~

## 如何核验证据

1. **选篇与索引**（`select`）。对齐学者身份，选择代表作，合并 DOI、arXiv 和题名可识别的论文版本。自动选篇优先匹配关注词，再按公开全文线索和发表日期从新到旧选择。作者角色和被引数仅供展示。指定作品时沿用输入顺序。
2. **定向检索**（`discovery`）。按引用论文汇总可获取的片段，初筛正向候选进入全文核查。片段残缺但有明确关联原句时补查全文。整篇代表作的候选均缺片段时，轮流探查可能有公开正文的候选，每篇代表作最多 3 篇、全任务最多 5 篇。来源中断且尚未达标时可查看阶段报告并续跑。先复核缓存中的成功来源，再按可用条件尝试 OpenAlex XML、arXiv HTML、公开 PDF。程序定位参考文献和正文标记，模型判断归属及用途。首轮没有确认正向用途的论文会对已定位窗口进行独立复核。
3. **声望核验**（`prominence`）。结合论文署名和[本地名册](data/prominence/survey-rules.json)核对身份、荣誉和机构。核查按自定义顺序逐项比较，声望使用暂定档位，关键词按标题与初筛原句命中的不同关键词数比较，引用类型按初筛用途是否命中比较。最终等级以核验结果为准。S、A、B 对应不同荣誉层级，C 仅表示影响力指标线索，U 表示待核。
4. **报告生成**（`report`）。按论文去重计入配额，保留多处证据。程序校验模型生成的论述及证据编号，再输出报告。共同署名会单独标注，论文中的评价不能直接归为某位署名者的个人观点。

正向用途包括方法采用（`ADOPT`）、扩展（`EXTEND`）、明确肯定（`PRAISE`）、资源复用（`RESOURCE_REUSE`）和已实施的设计启发（`IMPLEMENTED_INSPIRATION`）。仅作背景介绍或罗列已有基线成绩不足以入选。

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

- **查看进度和续跑**。将任务编号代入 `python run.py status <任务编号>` 或 `python run.py resume <任务编号>`。预算耗尽时可提高对应上限。直接使用 JSON 的任务用原配置和原输出目录重跑 `all`。变更调查范围、来源或配额时使用新目录。
- **配额未满**。先查看 `W-09/discovery/coverage.json` 的停止原因，再检查 `context-sources.json` 和 `acquisition.json`。候选耗尽、语境缺失和正文超时都会限制覆盖，不能据此断言不存在其他正向引用。
- **缓存与超时**。跨任务缓存默认位于 `.scholar-cache/`，压缩内容上限 256 MiB，正文有效期 30 天，元数据 3 天。可通过 `SCHOLAR_CACHE_DIR` 和 `SCHOLAR_CACHE_MIB` 调整。单篇和单来源请求时限默认分别为 45 秒、15 秒，可设置 `SCHOLAR_PAPER_TIMEOUT` 和 `SCHOLAR_SOURCE_TIMEOUT`。这些时限不覆盖整轮调查。
- **数据与隐私**。联网调查会向学术数据源请求论文和作者信息，并将相关文本、署名材料和调查问题发送给模型服务。请避免输入敏感信息。报告使用相对链接，迁移时保留完整输出目录，分享前检查材料的使用权限。

## 第三方资料

仓库附有 [academic-awards 许可](data/prominence/academic-awards-LICENSE.txt) 和 [best 许可](data/prominence/best-LICENSE.txt)。这些声明适用于相应第三方资料。引用调查结论前请复核原文和荣誉来源。
