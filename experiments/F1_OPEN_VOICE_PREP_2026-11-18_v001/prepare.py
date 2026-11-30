"""Prepare independent, immutable stages. Invoke stages with their documented runtimes."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "test_dataset/f1_dataset_v2"
NEW = ROOT / "test_dataset/my_singing/recordings_2026-11-18_phone_m4a"
WHISPER = (
    Path.home()
    / ".cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120"
)


def sources():
    rows = []
    with (OLD / "catalog.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["id"].startswith("A_self_"):
                num = int(r["id"].split("_")[-1])
                kind = {
                    "薄音版": "thin",
                    "清唱版": "thin",
                    "正常版": "normal",
                    "原版": "normal",
                }[r["variant"]]
                rows.append(
                    (f"old{(num + 1) // 2:02d}", r["song"], kind, OLD / r["wav_path"])
                )
    for path in sorted(NEW.glob("*.m4a")):
        song, index, kind = re.fullmatch(r"(.+?)(\d+)-(正常|薄音)", path.stem).groups()
        rows.append(
            (f"new_{song}{index}", song, "thin" if kind == "薄音" else "normal", path)
        )
    groups = {}
    for pair, song, kind, _ in rows:
        groups.setdefault(pair, []).append((song, kind))
    if len(groups) != 17 or any(
        len(g) != 2 or g[0][0] != g[1][0] or {k for _, k in g} != {"thin", "normal"}
        for g in groups.values()
    ):
        raise ValueError("Unexpected pair membership in the 17-pair intake")
    return rows


def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def asr(dest):
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(WHISPER),
        device="cpu",
        compute_type="int8",
        cpu_threads=6,
        local_files_only=True,
    )
    rows = {}
    for pair, song, kind, path in sources():
        segs, _ = model.transcribe(
            str(path),
            language="zh",
            beam_size=5,
            condition_on_previous_text=False,
            word_timestamps=True,
            vad_filter=False,
        )
        rows[pair + "_" + kind] = [
            {
                "text": s.text,
                "words": [[w.word, w.start, w.end, w.probability] for w in s.words],
            }
            for s in segs
        ]
    save(dest / "asr.json", rows)


def audio(dest):
    import numpy as np
    import soundfile as sf

    sys.path.insert(
        0, str(ROOT / "experiments/F2_REFERENCE_FREE_TRIAL_2026-11-14_v001")
    )
    from audio_qa import levels, pitch
    from fractions import Fraction

    rows = {}
    for pair, song, kind, path in sources():
        key = pair + "_" + kind
        sha = fingerprint(path)
        meta = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_streams",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )["streams"][0]
        rate, channels = int(meta["sample_rate"]), int(meta["channels"])
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-f",
                "f64le",
                "-",
            ]
        )
        decoded = np.frombuffer(raw, dtype="<f8").reshape(-1, channels)
        declared = round(int(meta["duration_ts"]) * Fraction(meta["time_base"]) * rate)
        samples = len(decoded)
        padding = samples - declared
        if abs(padding) > 2048 or (path.suffix.lower() == ".wav" and padding):
            raise ValueError((key, padding))
        x = decoded.mean(axis=1)
        before = levels(x, rate)
        gain = -23 - before["lufs"]
        target = dest / (key + ".wav")
        sf.write(target, x * 10 ** (gain / 20), rate, subtype="FLOAT")
        y, sr = sf.read(target)
        after = levels(y, sr)
        t, f = pitch(x, rate)
        u, h = pitch(y, sr)
        shared = np.isfinite(f) & np.isfinite(h)
        overlap = shared.sum() / max(1, (np.isfinite(f) | np.isfinite(h)).sum())
        delta = np.median(abs(f[shared] - h[shared])) if shared.any() else 999
        mix_db = float(10 * np.log10(np.mean(x * x) / np.mean(decoded * decoded)))
        source_clips = int((abs(decoded) >= 1).sum())
        ok = bool(
            sr == rate
            and len(y) == samples
            and np.isfinite(y).all()
            and np.max(abs(y)) < 1
            and abs(after["lufs"] + 23) <= 0.2
            and after["true_peak_dbtp"] <= -1
            and np.array_equal(t, u)
            and overlap >= 0.95
            and delta < 2
            and mix_db >= -3
        )
        assert sha == fingerprint(path)
        split = {"传奇": "test", "岁月神偷": "validation"}.get(song, "train")
        rows[key] = dict(
            pair=pair,
            song=song,
            kind=kind,
            split=split,
            source=str(path.relative_to(ROOT)),
            source_sha256=sha,
            output=target.name,
            output_sha256=fingerprint(target),
            rate=rate,
            samples=samples,
            channels=channels,
            codec=meta["codec_name"],
            decoded_minus_declared_samples=padding,
            source_clipped_channel_samples=source_clips,
            downmix_energy_db=mix_db,
            before=before,
            gain_db=gain,
            after=after,
            voiced_overlap=float(overlap),
            median_pitch_error_cents=float(delta),
            technical_pass=ok,
        )
    save(dest / "files.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["asr", "audio"])
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    a.dest.mkdir(exist_ok=False)
    {"asr": asr, "audio": audio}[a.stage](a.dest)
