# 声望名册维护

配置调查默认从本目录读取名册。无需下载、构建索引或保留历史运行目录。正常核验只读取名册，在调查输出目录中保存本次使用的副本。论文检索与模型终审仍按项目配置运行。

## 日常增补

1. 用 UTF-8 编辑 [manual-honors.json](manual-honors.json)。把新记录放入 `entries` 数组，每条记录对应一项有来源的荣誉或任职。多条之间用英文逗号分隔，最后一条后面不要加逗号。
2. 在含有 `run.py` 的项目根目录执行 `python run.py tools check-roster`。检查命令只读取本地文件，显示各文件条数和 SHA-256 总摘要。它不会访问网页、核实事实或调用模型。
3. 检查通过后，下次配置调查会直接读取新记录。修改名册不会改写已经生成的报告。在旧输出目录重新执行 `all` 时，名册或配置摘要变化会触发声望复核和报告更新，可能消耗模型额度。需要保留旧版时请使用新输出目录。

下面是虚构的格式示例，请替换成真实材料后再保存。

```json
{
  "entries": [
    {
      "name": "Example Scholar",
      "aliases": ["示例学者"],
      "field": "语音识别",
      "label": "ISCA_FELLOW",
      "affiliation": "Example University",
      "year": 2024,
      "url": "https://example.org/fellows",
      "quote": "Example Scholar, Example University, was elected an ISCA Fellow in 2024.",
      "captured_on": "2026-12-11"
    }
  ]
}
```

- 必填项为姓名 `name`、领域 `field`、荣誉类型 `label`、HTTPS 来源 `url`、来源原文 `quote` 和你查阅材料的日期 `captured_on`（YYYY-MM-DD）。原文尽量同时包含人名和荣誉名称。授奖年份另填数字 `year`。
- 常用类型包括 `ISCA_FELLOW`、`IEEE_FELLOW`、`ACADEMIC_LEADERSHIP`（学术组织重要任职）、`NATIONAL_TALENT`（国家级人才项目）和 `PAPER_AWARD`（会议论文奖）。可用 `heading` 补充具体奖项或职务名称。最终身份和等级由模型结合论文署名和名册证据判断。
- 遇到重名时，建议补充机构 `affiliation`、中英文别名数组 `aliases`、OpenAlex 作者编号 `id`（A 加数字）或 `orcid`（四组、每组四位，末位可为 X）。编号不带网址。不确定的可选字段直接省略。
- 手工记录和基础记录会并列提供给模型。纠正旧证据时请修改原记录，避免同时保留互相矛盾的两条材料。若要增加团队或机构，在 [survey-rules.json](survey-rules.json) 的 `affiliation_roster` 中参照同类记录填写，再执行同一检查命令。

## 固定资产清单

下表为 2026-12-11 的初始状态。三份基础文件合计 6,478 条材料，同一人可有多条。

| 文件 | 初始条数 | 内容 |
|---|---:|---|
| field-honors.json | 1,077 | 荣誉、任职及身份资料 |
| field-leads.json | 1,708 | 按研究主题整理的作者档案 |
| field-supplement.json | 3,693 | 历史名录、会议论文奖及作者指标 |
| manual-honors.json | 0 | 后续手工增补 |
| survey-rules.json | 17 | 团队和机构记录，另含各文件路径与核验设置 |

迁移时将表中五份文件放在同一目录，并保留[来源说明](ROSTER-COVERAGE.md)、[MIT 声明](academic-awards-LICENSE.txt)和 [CC0 声明](best-LICENSE.txt)。本目录中其余旧版名册和备份无需用于默认配置调查。两个批量工具 `field-roster` 与 `import-roster` 仅用于手工导出待审核数据，日常维护无需运行。
