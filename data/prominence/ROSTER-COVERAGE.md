# 本地领域名册与声望终审（2026-12-11）

配置调查读取 `survey-rules.json` 指定的三份固定基础名册及 `manual-honors.json`。手工增补和离线检查见[维护说明](README.md)。各文件按证据条目计数，同一位作者可有多条证据。

| 文件 | 条目数 | 用途 |
|---|---:|---|
| field-honors.json | 1,077 | 学会、学校和研究机构发布的荣誉、任职及身份资料 |
| field-leads.json | 1,708 | 按研究主题建立的 OpenAlex 作者档案 |
| field-supplement.json | 3,693 | 1,096 条历史名册线索、2,536 条获奖论文署名、61 条作者指标 |

### 来源与更新

用 `python run.py tools import-roster <快照目录> --captured 2026-12-11 --author-index <作者快照目录>` 在快照目录生成待审核的 `field-supplement.json`，不会覆盖项目名册。日期应使用实际采集日期。导入工具只读取已有来源文件。输入文件摘要与两个上游仓库的版本号写入补充名册。更新后运行原调查的 `all` 命令会重新核验声望和生成报告。

- `academic-awards.zip` 来自 [academic-awards](https://github.com/xiaohk/academic-awards/tree/67f157bce057223752c8bb0f23241a633c226690)。使用 IEEE、ACM、AAAS 和美国院士历史名录，保留 [MIT 声明](academic-awards-LICENSE.txt)。各名录只覆盖至 2023 或 2024 年。按贡献说明及学科筛选，缺少学科的 ACM 记录仅按领域人名交集保留，不能仅凭同名认定身份。
- `best.zip` 来自 [awesome-ai-best-papers](https://github.com/shunk031/awesome-ai-best-papers/tree/e0956d5c6b3eac39b362c57e772d2a819b9f85ac)，保留 [CC0 声明](best-LICENSE.txt)。使用获奖索引与来源链接。
- `YYYY.venue.xml` 取自 [ACL Anthology](https://github.com/acl-org/acl-anthology/tree/master/data/xml)。本次使用 2020 至 2026 年 ACL、EMNLP 和 2021、2022、2024、2025 年 NAACL 共 18 份 XML。优先读取论文的 award 字段，也按论文链接与标题对照开源获奖索引。只绑定同一个 author 节点中的 ORCID 和机构。
- `aaai.html` 取自 [AAAI 会议论文奖官网](https://aaai.org/about-aaai/aaai-awards/aaai-conference-paper-awards-and-recognition/)。导入能与获奖索引核对题名的署名。会议论文奖记录是领域成就线索，不能作为院士或 Fellow 身份依据。
- 可选的 `--author-index` 接收已按领域筛选的 OpenAlex `authors-*.json` 快照。本次使用 `runs-kaiyu-field-review-20261211/prominence/index`。指标只能支持 C 级。未提供此目录时不追加该批指标。

### 上轮核验与报告

运行时仅从本地取证，模型终审和报告写作仍使用配置的模型服务。正向作者优先，领域名册命中者使用剩余终审名额。普通队列预算不截断正向作者。自动终审总上限为 120，受调查全局模型预算约束。未命中者保留 U，不生成搜索词。按编号查看 `prominence-attempts.jsonl`，按人查看 `W-11/positive-authors.html`。

本次对比目录为 `runs-kaiyu-local-roster-103-20261211`，快照位于其 `upstream` 子目录。原 103 个候选编号及关联的 27 条引文均保持一致。确认记录从 11 增至 15，去重后从 10 人增至 14 人。新增 4 人均为 B 级。

### 本地增补与 88 条复核

本轮在 field-honors.json 原有 661 条之后追加 416 条，三个文件合计 6,478 条材料。同名线索保持独立，人员计数按最终确认身份去重。补充名册导入命令只重建 field-supplement.json，保留这些人工整理的资料。

| 新增类别 | 条目 | 来源与范围 |
|---|---:|---|
| 学术组织任职 | 26 | [中国中文信息学会](https://sc.cipsc.org.cn/mt/index.php/member.html)、[CCF 语音对话与听觉](https://www.ccf.org.cn/Chapters/TC/11_list/TFSDAP/)、[CCF 中文信息技术](https://www.ccf.org.cn/Chapters/TC/11_list/TCCI/)及高校资料。历届职务以原公告为准 |
| 国家级人才与基金 | 34 | 中科院自动化所[杰青](https://ia.cas.cn/rcdw/jcqn/)与[优青](https://ia.cas.cn/rcdw/yxqnjj/)名单中领域相关人员、[南京大学 MLA 2026](https://www.lamda.nju.edu.cn/conf/mla26/experts.html)及高校教师资料。年份未知时不推测 |
| Interspeech 论文署名 | 258 | [ISCA 历届奖项](https://www.isca-speech.org/ISCA-Awards)中 2004 至 2026 年的 64 篇最佳学生论文和 3 篇最具影响力论文，年份按颁奖时间。部分早期署名只有首字母 |
| ICASSP 论文署名 | 97 | 2018 至 2026 年抽取 24 篇，含[会议获奖页](https://2020.ieeeicassp.org/general/icassp-best-paper-awards/index.html)、IEEE SPS 和机构公告。各年均有样本，并非全部获奖名单 |
| 独立项目获奖证据 | 1 | [深圳北理莫斯科大学的获奖公告](https://www.smbu.edu.cn/info/1031/10335.htm)提供项目名、等级和主要完成人身份 |

原 103 条中的 46 条 C、42 条 U 使用同一批冻结署名及引文重新终审。已有 15 条确认记录在新目录标为 carried_from。原 14 人均保留，新增李舟军和胡希平两人，均为 B 级。Jian Sun 的同名人才资料未被归入阿里巴巴作者。另有 8 条原材料不变的 C 转 U。结果目录为 `runs-kaiyu-extended-roster-88-20261211`，查看 `review-88.html` 与 `snapshot-info.json`。引用 PDF 链接沿用上一轮冻结目录。

---

## 历史审计（早期单项名册，以下统计仅对应当时版本）

# 名册覆盖审计（2026-12-11）

> 本节记录早期单项名册完善后的覆盖范围。
> 完善只新增 `aliases` / `affiliations` / `field` / `bindable` 字段，未改动 `source_url`、`captured_on`、`source_sha256`、`coverage`。

## 一、总览

| 名册文件 | 覆盖说明 | 条目 | 可绑定 | 有别名 | 机构变体 | 学部标注 | 抓取日 |
|---|---|---:|---:|---:|---:|---:|---|
| `aaai-fellows-20261211.json` | AAAI Fellow 公开名录中可解析的署名与单位，1990–2026 | 376 | 376 | 11 | 275 | 0 | 2026-12-11 |
| `aimbe-fellows-20261211.json` | AIMBE Fellow 公开名录中可解析的署名与单位，1992–2026 | 3250 | 3250 | 161 | 2245 | 0 | 2026-12-11 |
| `cae-members-20261210.json` | 中国工程院全体院士目录 | 1046 | 0 | 0 | 0 | 0 | 2026-12-10 |
| `cas-members-20261210.json` | 中国科学院全体院士目录 | 881 | 0 | 0 | 0 | 881 | 2026-12-10 |
| `ieee-fellows-2026-20261210.json` | IEEE 2026 年度完整新晋 Fellow 公告 | 350 | 350 | 20 | 215 | 0 | 2026-12-10 |
| `isca-fellows-20261210.json` | ISCA Fellow 官方名录，2008–2026 | 126 | 2 | 12 | 2 | 0 | 2026-12-10 |
| `nae-new-members-2014-20261210.json` | 美国国家工程院 2014 年新成员与外籍成员公告 | 78 | 3 | 1 | 2 | 0 | 2026-12-10 |
| `nobel-chemistry-2024-20261210.json` | 瑞典皇家科学院官方公告 · 2024 年诺贝尔化学奖 | 3 | 3 | 1 | 1 | 0 | 2026-12-10 |
| `nobel-physics-2024-20261210.json` | 瑞典皇家科学院官方公告 · 2024 年诺贝尔物理学奖 | 2 | 2 | 2 | 2 | 0 | 2026-12-10 |
| `turing-nsf-1966-2025-20261210.json` | 美国 NSF 图灵奖获奖名单，1966–2025 | 81 | 0 | 24 | 0 | 0 | 2026-12-10 |
| **合计** | — | **6193** | **3986** | — | — | — | — |

## 二、能绑定的比例

`可绑定 = 有 affiliation 或 orcid`。没有机构的名册条目只能靠姓名匹配，遇到同名无法证伪。

| 项 | 数值 |
|---|---:|
| 条目总数 | 6193 |
| 可绑定 | 3986（64%） |
| 仅姓名可用 | 2207（36%） |

## 三、已知缺口（官方来源不提供，无法自动补齐）

| 名册 | 缺什么 | 核查结论 |
|---|---|---|
| CAS 院士 881 条 | 工作单位 | 详情页只写研究方向、出生年月与毕业院校；名单页无「单位」列。**不可自动补全**。 |
| CAE 院士 1046 条 | 工作单位 | 同上（例：曹喜滨条目只有「1991 年毕业于哈尔滨工业大学」）。**不可自动补全**。 |
| 图灵奖 81 条 | 工作单位 | 名录只有姓名与年份，无机构字段。 |
| ISCA 126 条 | 工作单位 | 官方名录表格只有「姓 名 年份 贡献」，无机构列；126 条即该页全部（已用年份标记数交叉验证）。 |
| ACL Fellows | 未能获取 | 官方页返回 403/406，无法抓取，本轮未纳入。 |

## 四、本轮回归

用同一批 15 个名册姓名命中候选，比较完善前后 `roster_identity` 的判定：

| 结果 | 完善前 | 完善后 |
|---|---:|---:|
| 可绑定（通过） | 4 | 4 |
| 不通过 | 11 | 11 |

**结论：完善不改变本轮判定，未引入新误判。** 这也印证了前一轮分析——瓶颈是「缺数据」，不是「数据格式」。
4 位通过者（Haizhou Li / Eric Fosler-Lussier / Chi Harold Liu / Xiang Bai）依旧通过，
8 位机构冲突的同名者依旧被挡住。

## 五、领域相关性（比条目数更影响产出）

本轮 15 个名册姓名命中，来源分布是：

| 名册 | 命中数 |
|---|---:|
| IEEE Fellow 2026 | 11 |
| ISCA Fellow | 4 |
| 其余 8 个名册 | 0 |

也就是说，**AIMBE（3,250 条，占名册 52%）在本轮一次都没命中**——它覆盖的是生物医学工程，与俞凯的 NLP / 语音领域几乎无交集。

同理，CAS 881 + CAE 1,046 + 图灵 81 共 2,008 条也没有命中。

这给出一个直接结论：**扩大名册规模之前，先考虑领域的匹配度**。把 3,250 条 AIMBE 换成 300–500 条本领域头部学者（带机构与 ORCID），命中数的提升会远大于继续堆量。

## 六、下一步建议

| 优先级 | 事项 | 说明 |
|---|---|---|
| P0 | 接最后一公里 | 名册命中且身份通过后，取该作者论文全文 → 定位 → 判定。否则 4 位 Fellow 的论文永远不进正文核查。 |
| P1 | 补 ISCA / IEEE 历史届次 | 现在 ISCA 只有该页 126 条、IEEE 只有 2026 届；历史届次能显著扩大覆盖 |
| P2 | 自建领域名册 200–500 人 | 带 `affiliation` + `orcid` + 头衔出处，命中率远高于批量扩源 |
| P3 | CAS / CAE 单位补全 | 官方页面不提供，只能外部检索，成本高、易错，建议放弃 |
