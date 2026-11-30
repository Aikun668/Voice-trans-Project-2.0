# 《传奇》NeuralSVB 复跑

沿用 11 月 18 日试听的《传奇》01 薄音和正常音。两遍分别处理，每遍使用自己的音高曲线。复用之前对音高检测错误的修复和对齐，正常音录音用于对照。官方英文声学权重 `1030_vae_mle@200000` 已含歌词特征提取器，声码器用 `1012_hifigan_all_songs_nsf@1170000`。复跑固定随机种子 0，训练与微调步数均为 0。[官方实现与权重](https://github.com/MoonInTheRiver/NeuralSVB/tree/7a80bc51806103f09c7448b0daf93f49615ce52f) · [论文](https://aclanthology.org/2022.acl-long.549/)

当年的作者流程一边参照专业演唱的音高，一边把业余唱法向专业唱法转换，最后合成整段声音。我们用单条录音的自身音高做 F1 音色实验。以前官网样例能复现，本人部分录音的沙哑、鼻音、跳变在多项排查后仍存在。[旧轮记录](../F1_neuralsvb_pitch_target_v001/HANDOFF_NEURALSVB.md)

| 文件 | 本人原音与输出的有声帧重合 | 局部最深衰减 | 工程结果 |
|---|---:|---:|---|
| [薄音 · 原模型](audio/thin_a2p.wav) | 90.34% | −22.36 dB | 拦截，故障样本 |
| [薄音 · 原模型加音量校准](audio/thin_a2p_level.wav) | 89.18% | −11.40 dB | 拦截，故障样本 |
| 薄音 · 仅声码器 | 93.04% | −7.28 dB | 拦截，内部对照 |
| 正常音 · 原模型 | 97.56% | −16.02 dB | 拦截，内部对照 |
| [正常音 · 原模型加音量校准](audio/normal_a2p_level.wav) | 97.85% | −7.56 dB | 通过 |
| 正常音 · 仅声码器 | 98.72% | −3.43 dB | 通过，内部对照 |

音量校准沿用旧实验的设置，按平滑增益恢复原音的局部强弱。正常音通过工程门槛。薄音的响度掉坑有所收敛，但有声帧重合率仍低于 95%。薄音仅用声码器时也没过这项，同时音高跟踪器在薄音上的结果有明显分歧。优先核对这些时间点的音高输入和仅声码器输出，再试把唱法改动减半。若关掉唱法转换后能干净重建，才值得用已核对的同歌词、相近音高字对微调负责转换唱法的小模块。《传奇》整首继续留作独立试听。

每条 WAV 跟对应单声道原音样本数和 48 kHz 采样率一致，24-bit PCM，−23.0 LUFS（FFmpeg ebur128 回读），无削波，原始权重和录音指纹见 [核验数据](audio/qa.json)。模型内部合成 22.05 kHz，输出重采样到原音规格。旧合同还单列内部 22.05 kHz 的响度检查，薄音原模型在该检查也被标记。正式[试听页](index.html)仅载入工程通过项。Agent 不能听音，听感待 Jade。

复跑命令在仓库根目录执行，两个输出路径须全新。

```powershell
$trial = 'experiments/F1_NEURALSVB_REVISIT_2026-11-21_v001'
& third_party_neuralsvb/venv/Scripts/python.exe -B "$trial/run.py" "$trial/inference_v002"
& third_party_neuralsvb/venv/Scripts/python.exe -B "$trial/export.py" "$trial/inference_v002" "$trial/audio_v002" --calibrate
```
