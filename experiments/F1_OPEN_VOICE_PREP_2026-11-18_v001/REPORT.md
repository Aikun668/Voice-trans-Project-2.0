# 本人薄音与唱开录音预处理

2026-11-18。输入为本人旧 4 对和新 13 对录音，覆盖 7 首歌，双侧合计 382.42 秒。正常版按 Jade 给出的唱法标签作为目标。研究问题是薄音能否在等响、保留本人音色和音高的条件下，更接近本人唱开的状态。

## 能交给下一步什么

| 用途 | 完整配对 | 通过筛选的配对 | 可比较的同字窗口 | 薄音侧时间 |
|---|---:|---:|---:|---:|
| 训练候选 | 14 | 12 | 108 | 50.40 秒 |
| 验证《岁月神偷》 | 1 | 1 | 13 | 5.20 秒 |
| 测试《传奇》 | 2 | 2 | 24 | 14.96 秒 |

同曲新旧录音、同一段的重复演唱均归同一组。训练候选实际来自 4 首，旧《我们的歌》与新《因为刚好遇见你》04 没有通过筛选的同字窗口。后两对完整保留，排除原因可在 [配对索引](index_v001/pairs.json) 查到。

读取 [训练](index_v001/train.json)、[验证](index_v001/validation.json)、[测试](index_v001/test.json) 清单。每条有歌曲、配对号、两侧文件名及各自起止秒数；文件名相对 [音频目录](audio_v002)。训练输入只取薄音，正常版作训练参照，测试时正常版仅供事后比较。允许输入更长上下句，在清单指定的位置计算局部目标。独立演唱在字内部仍会有滑音和节奏差异，避免把两个波形逐样本作差。同曲同句多次出现时建议按歌曲及句子均衡取样。整条正常版可以用作保持原样的对照。

## 实际检查

1. [文件清单](audio_v002/files.json) 绑定 34 个源文件和输出的 SHA-256。保留解码样本数与原采样率。仅做声道平均和固定增益，34 份分析副本读回均为 −23.0 LUFS，最高真峰值 −4.7 dBTP，无输出削波。读回音高与等权单声道源比较，浊音重合均为 100%，各文件音高中位绝对差均低于 0.001 音分。[独立回读](verify_v001/verification.json) 确认副本等于源音经上述处理及浮点舍入。手机 AAC 的容器标称时长和实际解码样本数可能有少量差别。采用实际解码长度，不补零或截尾。audio_v001 是该差异触发早期脚本退出时的部分输出，数据入口统一使用 audio_v002。
2. 本地 Whisper 分别识别每次演唱，Qwen 强制对齐分别定位字边界。两侧识别均作繁简归一，要求同序连续匹配至少 3 个字且这段文本在各自转写中唯一。逐字校验时间范围、识别置信度（≥0.45）、两种定位的一致性（字中点在识别词区间向两边放宽 0.35 秒以内）。字长为 0.10–2.50 秒，字中部至少 5 个有音高的测量点且占比至少 45%；两侧字长比例为 0.5–2，字中部音高的中位数相差至多 120 音分。这些是本轮探索性筛选值，不能充当“唱开”的数值定义。
3. 《岁月神偷》薄音源在约 7.262 秒有一个声道样点解码后越过满刻度。脚本将与其前后 0.1 秒相交的窗口排除。工程合格针对输出质量，不据此判定原始录音全无瑕疵。
4. [原始识别](asr_v001/asr.json) 和 [自动时间戳](alignment_v001/words.json) 留存。两遍录音可能被识别成同一个错字，自动定位也可能有偏差。此次没有人工逐字校验。相同整条响度仍允许保留字内自然的强弱变化。手机录音条件可能影响音色，未从音频证明声带的生理变化。

**结论。** 工程检查通过。这批数据可以进行小规模、低参数量的监督试验。训练候选约 50 秒，歌曲与重复句分布不均，成对录音本身不能证明模型已学会“唱开”。Agent 不能听音。本轮未启动训练或产出新的美化权重。

## 复跑与复用

每个命令的末项都须使用新的输出目录。以下从本实验目录运行，脚本不修改源文件。对应环境已存在。

```powershell
python -B prepare.py asr asr_replay
& '../../third_party_neuralsvb/venv/Scripts/python.exe' -B prepare.py audio audio_replay
& 'D:/My_Grand_Projects2026/Videos-Master-Project/.venvs/qwen3-aligner/Scripts/python.exe' -B align.py asr_replay audio_replay alignment_replay
& '../../third_party_neuralsvb/venv/Scripts/python.exe' -B index_pairs.py audio_replay asr_replay alignment_replay index_replay
& '../../third_party_neuralsvb/venv/Scripts/python.exe' -B verify.py audio_replay index_replay verify_replay
```

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1，MIT；本机 small 快照 536b0662742c02347bc0e980a01041f333bce120；逐条调用 transcribe，中文识别、CPU int8、保留时间和概率。
- [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)，本机模型卡 Apache-2.0；复用项目既有 Qwen3ForcedAligner.align 接口，本轮分别输入两遍独立转写。
- [FFmpeg](https://ffmpeg.org/) 9.0.1 full build，以 ffprobe、解码与 ebur128 测量为主；许可随构建配置。复用项目 audio_qa.levels/pitch，[Praat-Parselmouth](https://github.com/YannickJadoul/Parselmouth) 0.4.7（GPLv3+），[SoundFile](https://github.com/bastibe/python-soundfile) 0.14.0（BSD-3-Clause）。适配代码只负责清单、时间定位、测量和筛选。
