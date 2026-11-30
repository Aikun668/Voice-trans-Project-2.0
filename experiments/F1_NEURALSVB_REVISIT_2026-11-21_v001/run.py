"""Replay frozen NeuralSVB on the same two recordings as the prior F1 trial."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
ROOT = EXPERIMENTS.parent
PREP = EXPERIMENTS / 'F1_OPEN_VOICE_PREP_2026-11-18_v001' / 'audio_v002'
sys.path.insert(0, str(EXPERIMENTS / 'F1_neuralsvb_pitch_target_v001'))
from pipeline import Beautifier, build_target
from run_poc_batch import resample


def sha(path):
    with path.open('rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(out):
    out.mkdir(exist_ok=False)
    manifest = json.loads((PREP / 'files.json').read_text(encoding='utf-8'))
    torch.set_num_threads(2)
    model = Beautifier()
    records = {}
    for side in ('thin', 'normal'):
        name = f'new_传奇01_{side}'
        prepared = PREP / f'{name}.wav'
        item = manifest[name]
        source = ROOT / item['source']
        if sha(prepared) != item['output_sha256'] or sha(source) != item['source_sha256']:
            raise ValueError(f'Source fingerprint mismatch: {name}')
        x, rate = sf.read(prepared)
        if x.ndim != 1 or len(x) != item['samples'] or rate != item['rate']:
            raise ValueError(f'Source metadata mismatch: {name}')
        print(f'Analysing {name} ({len(x) / rate:.2f} s)', flush=True)
        analysis = model.analyse(resample(x, rate, 22050))
        target, target_report = build_target(analysis, use_target=True)
        if not analysis.count <= 5000 or np.max(np.abs(analysis.wav)) == 0:
            raise ValueError(f'Invalid model input: {name}')
        model_audio = model.synthesise(analysis, target, seed=0)
        np.savez(out / f'{side}.npz', a2p=model_audio['a2p'], vocoder=model_audio['vocoder'],
                 samples_22k=len(analysis.wav), f0=analysis.f0, target_f0=target)
        records[side] = dict(prepared=str(prepared.relative_to(ROOT)), **item,
                             target_diagnostics=target_report)
        if sha(source) != item['source_sha256'] or sha(prepared) != item['output_sha256']:
            raise ValueError(f'Source changed during inference: {name}')
        print(f'Generated {side}: a2p and vocoder', flush=True)
    checkpoint_files = [model.n.VAE_DIR / 'model_ckpt_steps_200000.ckpt',
                        model.n.VOC_DIR / 'model_ckpt_steps_1170000.ckpt',
                        model.n.VAE_DIR / 'config.yaml']
    report = dict(inputs=records, code_commit='7a80bc51806103f09c7448b0daf93f49615ce52f',
                  checksums={str(p.relative_to(ROOT)): sha(p) for p in checkpoint_files},
                  acoustic_step=model.eng.global_step, seed=0, training_steps=0,
                  normalize_pitch=model.eng.hp['normalize_pitch'])
    (out / 'inference.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
