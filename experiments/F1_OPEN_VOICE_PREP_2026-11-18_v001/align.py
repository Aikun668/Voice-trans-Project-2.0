"""Time the two independently transcribed takes with the existing local aligner."""

import argparse
import json
import os
import re
from pathlib import Path
from prepare import save


def main():
    parser = argparse.ArgumentParser()
    for name in ("asr", "audio", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    asr = json.loads((args.asr / "asr.json").read_text(encoding="utf-8"))
    files = json.loads((args.audio / "files.json").read_text(encoding="utf-8"))
    args.out.mkdir(exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ForcedAligner

    torch.set_num_threads(5)
    model = Qwen3ForcedAligner.from_pretrained(
        "D:/My_Grand_Projects2026/Videos-Master-Project/Qwen3-ForcedAligner-0.6B",
        dtype=torch.float32,
        device_map="cpu",
        local_files_only=True,
    )
    words = {}
    for key, take in files.items():
        text = "".join(
            re.findall(r"[\u3400-\u9fff]", "".join(s["text"] for s in asr[key]))
        )
        x, rate = sf.read(args.audio / take["output"], dtype="float32")
        units = (
            model.align(audio=(x, rate), text=text, language="Chinese")[0]
            if text
            else []
        )
        words[key] = [[w.text, float(w.start_time), float(w.end_time)] for w in units]
        print(key, flush=True)
    save(args.out / "words.json", words)


if __name__ == "__main__":
    main()
