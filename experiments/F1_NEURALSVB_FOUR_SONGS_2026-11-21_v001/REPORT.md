# NeuralSVB 四首对照

[试听页](index.html) · [逐文件检查](audio/qa.json) · [Jade 的《传奇》反馈和本轮要求](feedback.md)

《传奇》正常音通过工程检查后，Jade 仍听到明显鼻音，判定更不自然。这轮增选四首本人薄音与正常录音，沿用《传奇》的 NeuralSVB 官方权重、每遍自身音高和音量校准。训练 0 步。每首两遍录音各有原音和处理版，按同一响度播放。按本轮明确要求，工程告警的处理版也在试听页里，作为鼻音诊断样本。Agent 不能听音，四首听感待 Jade。

| 歌曲 | 素材编号 | 薄音原音 | 薄音 SVB | 正常原音 | 正常 SVB |
|---|---|---|---|---|---|
| 若把你 | 若把你01 | [WAV](audio/ruobani_thin_original.wav) | [WAV](audio/ruobani_thin_svb.wav) | [WAV](audio/ruobani_normal_original.wav) | [WAV](audio/ruobani_normal_svb.wav) |
| 因为刚好遇见你 | 因为刚好遇见你05 | [WAV](audio/ganghao_thin_original.wav) | [WAV](audio/ganghao_thin_svb.wav) | [WAV](audio/ganghao_normal_original.wav) | [WAV](audio/ganghao_normal_svb.wav) |
| 平凡之路 | old01 | [WAV](audio/pingfan_thin_original.wav) | [WAV](audio/pingfan_thin_svb.wav) | [WAV](audio/pingfan_normal_original.wav) | [WAV](audio/pingfan_normal_svb.wav) |
| 雅俗共赏 | old03 | [WAV](audio/yasu_thin_original.wav) | [WAV](audio/yasu_thin_svb.wav) | [WAV](audio/yasu_normal_original.wav) | [WAV](audio/yasu_normal_svb.wav) |

16 条为 48 kHz 单声道、24-bit PCM，实测均为 −23.0 LUFS，最高真峰值 −4.7 dBTP，合计 177.2 秒。浏览器完整解码了 16 条，验证了按钮切换、同遍续听和反馈文本生成。8 条处理版中 3 条通过既有工程门槛，5 条有音高或局部音量告警。源录音、预处理副本及模型文件的 SHA-256 均已核对。

复跑命令在仓库根目录执行，末项须使用全新的输出路径。

```powershell
$env:PYTHONUTF8='1'
$trial='experiments/F1_NEURALSVB_FOUR_SONGS_2026-11-21_v001'
& third_party_neuralsvb/venv/Scripts/python.exe -B "$trial/batch.py" "$trial/audio_replay"
```
