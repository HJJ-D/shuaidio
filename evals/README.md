# MoodDJ Evals

把历史 bug + 硬约束固化成可复现的回归集，回答 LLM 应用最常被问的两句：
**「你怎么知道它工作？」** 和 **「改了 prompt / 换了模型怎么确认没退化？」**

测的都是**线上同款**节点工厂（`make_intent_router` / `make_planner` / `make_responder` /
`make_reflector`），不是 mock —— 保证的是实际会上线的 prompt + 模型 + 工具集。
全程**离线**（不碰 DB / Spotify / CLAP 推理），每条用例 1~2 次 LLM 调用。

## 套件

| 套件 | 测什么 | 被测对象 | 数据集 |
|---|---|---|---|
| routing · 意图层 | `intent` 分类 + 槽位清洗 + 指代继承 | `make_intent_router()` | `datasets/routing_intent.yaml` |
| routing · 规划层 | 给定 intent+槽位+模式，planner **选对工具** | `make_planner()` | `datasets/routing_planner.yaml` |
| responder | DJ 回复**只讲候选内的歌**（防幻觉）+ 人格底线 | `make_responder()` | `datasets/responder_grounding.yaml` |
| reflector | 反思动作分支（ok/retry/cap、换路重试、非-vibe 早退） | `make_reflector()` | `datasets/reflector_behavior.yaml` |

- **responder** 用 LLM-as-judge 校验 grounding（歌名匹配模糊，正则不可靠），并把**用户自己的参照**
  （"像 Bon Iver 那种"）与 **DJ 的推荐**区分开——只有 DJ 把候选外的歌当推荐报出来才算违规；
  人格底线（无 markdown / 无客服腔）用确定性正则。对应 `prompts.py` +
  `recommend_source_toggle.md §3.7` 那条此前**零程序校验**的硬约束。
- **reflector** 构造一段含 ToolMessage 的 state，断言 `reflection_action`，覆盖
  `conversation_context.md §2.C` 的 Bug A 兜底换路 + reflector 的非-vibe 早退。

## 跑法

需要当前 provider 的 API key（默认 `google` → `GOOGLE_API_KEY`，自动读根目录 `.env`）。

```bash
# 计分器（日常调 prompt 看逐条明细）
D:/Anaconda3/envs/llm/python.exe -m evals.run                  # 全部
D:/Anaconda3/envs/llm/python.exe -m evals.run --suite routing
D:/Anaconda3/envs/llm/python.exe -m evals.run --suite responder
D:/Anaconda3/envs/llm/python.exe -m evals.run --suite reflector

# pytest 阈值守门（接 CI / 防退化；需先 pip install pytest）
D:/Anaconda3/envs/llm/python.exe -m pytest tests/ -v
```

计分器退出码：`0` 全过 / `1` 有失败 / `2` 缺 key 跳过。
pytest 在无 key 环境自动 skip；断言的是**整套通过率 ≥ 阈值**（各 `tests/test_*_eval.py` 顶部可调），
不是逐条硬断言——LLM 有抖动，逐条硬断言会 flaky。

## 当前基线（真实 Gemini）

```
意图层 25/25 · 规划层 10/10 · responder 5/5 · reflector 7/7   = 100%
```

## 加用例（无需改代码）

往对应 YAML 的 `cases` 里加一条即可，字段说明见每个 YAML 文件头部注释。要点：

- 意图层 `expect` 里 **`artist: null`** = 断言「不该抽出艺人」（防幻觉出名字）；省略某槽位 key = 不检查。
- `vibe` 是模糊量：写子串做包含匹配，写 `"<any>"` 只断言非空，写 `null` 断言为空。
- 规划层断言「选对工具」（`expect_tool`）+ 可选「不许调某工具」（`forbid_tool`，验证模式物理隔离）。
- reflector 断言 `expect_action`（ok/retry/cap）+ 可选 `expect_note_contains` / `expect_revised_query`。

每条用例带 `source` 字段，注明它防的是哪个历史 bug / 哪条设计决策。

## 后续可扩

- 槽位**参数级** eval（artist 清洗的边角、track 解析准确度）
- **CLAP 检索质量 eval（Recall@k / nDCG）** —— 需先定义「相关」的 ground truth（人工标注小金标集
  最可靠；用 CLAP 自身派生的簇当标签会有循环论证问题，需注意）
- intent 混淆矩阵已在计分器里输出错判方向，可进一步落盘做趋势
- 接入可观测（LangSmith / OTel）后，eval 可附带每条的延迟 / token / 成本
