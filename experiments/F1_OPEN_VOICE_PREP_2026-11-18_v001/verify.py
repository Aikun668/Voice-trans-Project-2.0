"""Independently read back WAVs, source files, split assignments and exported windows."""

from pathlib import Path
import argparse
import subprocess
import json
import numpy as np
import soundfile as sf
from prepare import ROOT, fingerprint, save


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    for name in ("audio", "index", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    files = load(args.audio / "files.json")
    pairs = load(args.index / "pairs.json")
    song_splits = {}
    hashes = set()
    worst = 0
    for key, r in files.items():
        src = ROOT / r["source"]
        wav = args.audio / r["output"]
        assert (
            fingerprint(src) == r["source_sha256"]
            and fingerprint(wav) == r["output_sha256"]
        )
        assert r["source_sha256"] not in hashes
        hashes.add(r["source_sha256"])
        assert song_splits.setdefault(r["song"], r["split"]) == r["split"]
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(src),
                "-map",
                "0:a:0",
                "-f",
                "f64le",
                "-",
            ]
        )
        mono = np.frombuffer(raw, "<f8").reshape(-1, r["channels"]).mean(axis=1)
        decoded, sr = sf.read(wav)
        assert (
            len(decoded) == len(mono) == r["samples"]
            and sr == r["rate"]
            and r["technical_pass"]
        )
        err = float(np.max(abs(decoded - mono * 10 ** (r["gain_db"] / 20))))
        assert err < 1e-7
        worst = max(worst, err)
    assert len(hashes) == 34 and len(pairs) == 17 and len(song_splits) == 7
    counts = {}
    for split in ("train", "validation", "test"):
        rows = load(args.index / (split + ".json"))
        counts[split] = dict(
            windows=len(rows),
            pairs=len({w["pair"] for w in rows}),
            seconds_thin=round(sum(w["thin"][1] - w["thin"][0] for w in rows), 2),
        )
        ends = {}
        for w in rows:
            assert w["split"] == split == song_splits[w["song"]]
            for side in ("thin", "normal"):
                key = w["pair"] + "_" + side
                r = files[key]
                a, b = w[side]
                assert r["output"] == w[side + "_file"] and r["split"] == split
                assert (
                    0 <= a < b <= r["samples"] / r["rate"]
                    and a >= ends.get(key, 0) - 1e-6
                )
                ends[key] = b
        assert len(rows) == sum(
            p["eligible_windows"] for p in pairs if p["split"] == split
        )
    save(
        args.out / "verification.json",
        dict(
            files=len(files),
            pairs=len(pairs),
            song_splits=song_splits,
            windows=counts,
            max_waveform_error=worst,
            all_source_hashes_verified=True,
            technical_pass=True,
        ),
    )


if __name__ == "__main__":
    main()
