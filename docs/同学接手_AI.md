# 项目接手说明 · 给同学的 AI

基于 2026-12-01 对远程 `master` 的只读核查。请先读本文件、仓库根目录 `AGENTS.md`、[ROADMAP](ROADMAP.md) 的对应章节和 [FILE_INDEX](FILE_INDEX.md)，再按同学的新指令工作。下述链接指向 `master` 快照；其他分支可能没有后续文档或实验。

## 项目目标与状态

- F1 研究自然、有力的音色美化，F2 研究保留自然唱法的修音。Jade 已说明原完整项目取消，目前希望探索可量化的技术改进及专利申请。此处是研究目标，专利可授予性尚未确定。
- F2 无参考首次试训的实际听感为 `jade_rejected`，见[报告及反馈](../experiments/F2_REFERENCE_FREE_TRIAL_2026-11-14_v001/REPORT.md)。MusicBERT 原权重次线为 0 微调、工程通过、预定效果门槛未过、听感待 Jade，见[报告](../experiments/F2_MUSICBERT_FROZEN_2026-11-14_v001/REPORT.md)。不要把任一实验称为已验收默认模型。
- F1 的 NeuralSVB 官方权重复跑出现鼻音和跳变，最近一轮三路试调的工程检查结果与听感状态见[报告](../experiments/F1_NEURALSVB_REPAIR_TRIAL_2026-11-22_v001/REPORT.md)。该报告记录听感待 Jade，查看是否有更新反馈时应以实际记录为准。
- [F2 旧分工文档](F2_TEAM_HANDOFF.md) 是 2026-11-09 的历史记录。17 对切口后来已确认，同学独立排查是否完成未核实。不要把旧待办直接当作当前任务。

## 三首重录素材

相对路径为 `test_dataset/my_singing/rerecord_2026-11-04_f2/`，详见该目录的 [README](../test_dataset/my_singing/rerecord_2026-11-04_f2/README.md)。`wav/` 有 15 条本人清唱 WAV，`raw/` 有 15 条手机原录音，`ref_vocals/` 有三条原唱分离人声。本人录音包含 5 个 take、每个 take 三档。`对照微微跑调` 并非完全准确演唱；严重档保留，旧阶段研究范围为对照和轻度。

2026-12-01 实查 GitHub 远程 `master`（核查时 `b18b5d05`）、`f2`（`8bb12c15`）、`f2-task1-coarse-align-pack`（`baa41dd8`）和 `cursor/f2-round1-handoff-plan-176d`（`204fb90e`）均包含上述 15 + 15 + 3 条音频。四个分支的本人 `wav/` 和 `raw/` 各自全部一致，`master` 的三条 `ref_vocals/` 与另外三个分支的同名文件均不同。同学截图中星号在 `master`，未提供其本机 `HEAD`、完整目录或报错，因此缺失的直接原因未确定。

先让同学在其项目根目录运行 [本人说明](同学接手_本人.md#本机先这样查)里的只读检查，核实远程地址、当前分支和提交、Git 树以及实际目录。若 Git 树有文件而工作区没有，再结合 `git status --short` 和 `git sparse-checkout list` 调查。先保护同学工作区，再确定更新方案，不要强制切换、覆盖、清理或强推。

## 已确认切口和文件身份

[confirmed_pairs.json](../experiments/F2_CONFIRMED_RETRAIN_2026-11-09_v001/confirmed_pairs.json) 保存 17 对已确认的切口。它记录的是同词范围和修／保留意图，不是逐帧的正确音高标签。表中绝对路径属于 Jade 的机器，不可直接当作同学机器上的路径。

[source_bindings.csv](../experiments/F2_PROJECT_ORGANIZATION_2026-11-14_v001/source_bindings.csv) 记录每对的来源路径、SHA-256、秒数和采样位置。先用 `Get-FileHash -Algorithm SHA256 -LiteralPath '实际文件路径'` 核对对应文件，不能将同名原唱统一替换。例子中《心墙》原唱的 `master` 人声指纹前缀为 `3e98a6b0`，`f2` 和截图两个旧 F2 分支的人声为 `e96ab53f`。确认表的第 1、2 对绑定后者，其他对逐条查表。[历史核查](版本与引用核查_2026-11-14.md)也指出同名文件的 PCM 内容不同。

## 代码与运行材料

| 位置 | 作用 |
|---|---|
| `f2/` | 音高检测、对齐、局部修音与拼接的实验代码。旧有参考流程见 `poc_phase4b.py`、`poc_phase4c.py`，是否适合新任务需先复核。 |
| `neuralsvb_f1/` | NeuralSVB 官方模型的单条录音适配代码。 |
| `experiments/` | 每轮的脚本、报告、试听页、检查和反馈。目录编号或日期不自动决定正式版本。 |
| `docs/` | 项目路线、索引、历史过程和协作说明。 |
| `test_dataset/` | 录音与参考素材，原文件只读。 |

远程仓库并不包含所有本机资产。`.gitignore` 排除了新实验音频、多个本地环境和部分权重。例如五版 NeuralSVB 页面已跟踪，但其 `trial_v002/audio/` WAV 没有跟踪，MusicBERT 官方大权重也没有跟踪。运行或试听前逐项检查文件、环境和路径，缺少什么就明确报告；不要把旧机器的绝对路径直接写入新环境。

## 协作边界

保留原始素材及旧实验。新实验放独立目录，记录输入哈希、参数、输出和工程检查。AI 不能听音，工程通过与 Jade 的实际听感分开记录。F1 不改音高，保留用户对混响、双叠、硬吸附和谐波激励的否决。不要假设双方已经确认新的分工或后续训练安排。
