"""Export conservative character windows. Times refer to the complete unwarped WAV."""

import argparse
import ctypes
import difflib
import json
import re
import sys
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf
from prepare import ROOT, fingerprint, save

sys.path.insert(0, str(ROOT / "experiments/F2_REFERENCE_FREE_TRIAL_2026-11-14_v001"))
from audio_qa import pitch


def simple(char):
    buf = ctypes.create_unicode_buffer(8)
    if not ctypes.windll.kernel32.LCMapStringW(
        0x804, 0x02000000, char, len(char), buf, len(buf)
    ):
        raise OSError("Chinese character normalization failed")
    return buf.value


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def track(key, files, words, asr, audio):
    rec = files[key]
    path = audio / rec["output"]
    assert fingerprint(path) == rec["output_sha256"]
    x, sr = sf.read(path)
    ts, cents = pitch(x, sr)
    peak_times = np.array([])
    if rec["source_clipped_channel_samples"]:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(ROOT / rec["source"]),
                "-map",
                "0:a:0",
                "-f",
                "f64le",
                "-",
            ]
        )
        decoded = np.frombuffer(raw, "<f8").reshape(-1, rec["channels"])
        peak_times = np.flatnonzero((abs(decoded) >= 1).any(axis=1)) / sr
    probes = []
    for segment in asr[key]:
        for word, a, b, prob in segment["words"]:
            for char in re.findall(r"[\u3400-\u9fff]", word):
                probes.append((simple(char), a, b, prob))
    units = []
    text = "".join(simple(w[0]) for w in words[key])
    if text != "".join(p[0] for p in probes):
        return [], "token_mismatch"
    for (char, a, b), (_, start, end, prob) in zip(words[key], probes):
        midpoint = (a + b) / 2
        voiced = cents[(ts >= a + 0.2 * (b - a)) & (ts <= b - 0.2 * (b - a))]
        valid = voiced[np.isfinite(voiced)]
        ok = (
            0 <= a < b <= len(x) / sr
            and 0.10 <= b - a <= 2.5
            and start - 0.35 <= midpoint <= end + 0.35
            and prob >= 0.45
            and len(valid) >= 5
            and len(valid) >= 0.45 * len(voiced)
        )
        units.append(
            dict(
                char=simple(char),
                start=a,
                end=b,
                pitch_cents=float(np.median(valid)) if len(valid) else None,
                usable=bool(ok),
                source_peak=bool(
                    np.any((peak_times >= a - 0.1) & (peak_times <= b + 0.1))
                ),
            )
        )
    return units, "ok"


def main():
    parser = argparse.ArgumentParser()
    for field in ("audio", "asr", "alignment", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    files = read(args.audio / "files.json")
    asr = read(args.asr / "asr.json")
    words = read(args.alignment / "words.json")
    pairs = []
    candidates = []
    for pair in sorted({f["pair"] for f in files.values()}):
        keys = [pair + "_" + s for s in ("thin", "normal")]
        a, b = [files[k] for k in keys]
        assert a["split"] == b["split"] and a["song"] == b["song"]
        tracks = [track(k, files, words, asr, args.audio) for k in keys]
        units, other = [t[0] for t in tracks]
        seq = "".join(u["char"] for u in units)
        ref = "".join(u["char"] for u in other)
        reasons = Counter()
        windows = []
        blocks = difflib.SequenceMatcher(
            None, seq, ref, autojunk=False
        ).get_matching_blocks()
        for i, j, n in blocks:
            context = seq[i : i + n]
            if n < 3 or seq.count(context) != 1 or ref.count(context) != 1:
                continue
            for d in range(n):
                s, t = units[i + d], other[j + d]
                ratio = (t["end"] - t["start"]) / max(0.001, s["end"] - s["start"])
                if not s["usable"] or not t["usable"]:
                    reasons["uncertain_timing_voicing_or_asr"] += 1
                elif (
                    not 0.5 <= ratio <= 2
                    or abs(s["pitch_cents"] - t["pitch_cents"]) > 120
                ):
                    reasons["different_pitch_or_duration"] += 1
                elif not (a["technical_pass"] and b["technical_pass"]):
                    reasons["audio_qa_failed"] += 1
                elif s["source_peak"] or t["source_peak"]:
                    reasons["source_peak_review"] += 1
                else:
                    windows.append(
                        dict(
                            pair=pair,
                            song=a["song"],
                            split=a["split"],
                            char=s["char"],
                            thin=[s["start"], s["end"]],
                            normal=[t["start"], t["end"]],
                            thin_file=a["output"],
                            normal_file=b["output"],
                            pitch_diff_cents=round(
                                t["pitch_cents"] - s["pitch_cents"], 1
                            ),
                        )
                    )
        candidates.extend(windows)
        pairs.append(
            dict(
                pair=pair,
                song=a["song"],
                split=a["split"],
                transcripts=[seq, ref],
                track_status=[t[1] for t in tracks],
                matched_chars=sum(n for _, _, n in blocks),
                eligible_windows=len(windows),
                exclusions=dict(reasons),
                unmatched_or_short_context=len(seq)
                - len(windows)
                - sum(reasons.values()),
            )
        )
    save(args.out / "pairs.json", pairs)
    for split in ("train", "validation", "test"):
        save(
            args.out / (split + ".json"), [w for w in candidates if w["split"] == split]
        )


if __name__ == "__main__":
    main()
