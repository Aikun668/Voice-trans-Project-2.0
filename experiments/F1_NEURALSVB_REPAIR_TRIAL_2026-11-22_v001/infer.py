"""Reproduce the baseline and test an alternative F0 reading on the marked phrase."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth
from scipy import signal
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
BATCH = HERE.with_name('F1_NEURALSVB_FOUR_SONGS_2026-11-21_v001')
sys.path.insert(0, str(BATCH))
from batch import Beautifier, MODEL_HOP, MODEL_RATE, ROOT, build_target, level_match, resample, sha
from pipeline import F0_DELAY_FRAMES

MARK = 3.067, 3.485
CLIP = 2.700, 3.900


def load_input():
    audio = BATCH / 'audio'
    report = json.loads((audio / 'qa.json').read_text(encoding='utf-8'))
    entry = report['records']['ganghao_thin']
    item = entry['input']
    files = {ROOT / name: digest for name, digest in report['checksums'].items()}
    files[ROOT / item['source']] = item['source_sha256']
    files[ROOT / item['prepared']] = item['output_sha256']
    for key in ('original', 'svb'):
        files[audio / entry[key]['file']] = entry[key]['sha256']
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError(f'Input fingerprint mismatch: {path}')
    prepared, rate = sf.read(ROOT / item['prepared'])
    original, original_rate = sf.read(audio / entry['original']['file'])
    svb, svb_rate = sf.read(audio / entry['svb']['file'])
    if (rate, original_rate, svb_rate) != (48000, 48000, 48000):
        raise ValueError('The three inputs must share the same 48 kHz time axis')
    if any(x.shape != (item['samples'],) for x in (prepared, original, svb)):
        raise ValueError('The three inputs must share the same mono sample axis')
    return prepared, original, svb, rate, entry, files


def alternative_f0(analysis, target):
    """Read the strong 350 Hz component while keeping the source recording's voiced boundaries."""
    highpass = signal.butter(4, 230, btype='highpass', output='sos', fs=MODEL_RATE)
    focused = signal.sosfiltfilt(highpass, analysis.wav)
    track = parselmouth.Sound(focused, MODEL_RATE).to_pitch_ac(
        time_step=MODEL_HOP / MODEL_RATE, pitch_floor=220, pitch_ceiling=520, voicing_threshold=.55)
    clock = (np.arange(analysis.count) - F0_DELAY_FRAMES) * MODEL_HOP / MODEL_RATE
    idx = np.clip(np.rint((clock - track.x1) / track.dx).astype(int), 0, len(track.xs()) - 1)
    frequency = track.selected_array['frequency'][idx]
    strength = track.selected_array['strength'][idx]
    selected = ((clock >= MARK[0]) & (clock < MARK[1]) & (analysis.f0 > 0) & (target > 0)
                & (strength >= .8) & (frequency >= 325) & (frequency <= 380))
    source_f0 = np.where(selected, frequency, analysis.f0)
    target_f0 = np.where(selected, frequency, target)
    if not np.any(selected):
        raise ValueError('No candidates with enough support for the alternative F0 reading')
    evidence = {'bandpass_floor_hz': 230, 'checked_frames': int(selected.sum()),
                'changed_over_half_semitone': int((np.abs(np.log2(target_f0[selected] / target[selected])) > 1 / 24).sum()),
                'selected_time_s': [float(clock[selected].min()), float(clock[selected].max())],
                'median_old_hz': float(np.median(target[selected])), 'median_trial_hz': float(np.median(frequency[selected])),
                'frames': [[round(float(t), 5), round(float(a), 2), round(float(b), 2), round(float(c), 3)]
                           for t, a, b, c in zip(clock[selected], target[selected], frequency[selected], strength[selected])]}
    return source_f0, target_f0, evidence


def main(out):
    out.mkdir(exist_ok=False)
    prepared, original, svb, rate, entry, files = load_input()
    native = resample(prepared, rate, MODEL_RATE)
    torch.set_num_threads(2)
    engine = Beautifier()
    analysis = engine.analyse(native)
    target, report = build_target(analysis, use_target=True)
    if report != entry['input']['target_diagnostics']:
        raise ValueError('Baseline F0 preparation differs from the archived processing')
    print('Rendering baseline and original spectrum through the vocoder', flush=True)
    baseline = engine.synthesise(analysis, target, seed=0)
    old_raw = baseline['a2p'][:len(native)]
    old_calibrated, _ = level_match(native, old_raw, MODEL_RATE)
    baseline_48k = resample(old_calibrated, MODEL_RATE, rate)[:len(prepared)]
    old_gain = 10 ** (entry['svb']['gain_db'] / 20)
    reconstruction_delta = float(np.max(np.abs(svb - baseline_48k * old_gain)))
    np.savez(out / 'baseline.npz', raw=resample(old_raw, MODEL_RATE, rate)[:len(prepared)],
             vocoder=resample(baseline['vocoder'][:len(native)], MODEL_RATE, rate)[:len(prepared)])
    source_f0, trial_f0, evidence = alternative_f0(analysis, target)
    print(f"Rendering the F0 trial in {evidence['checked_frames']} supported frames", flush=True)
    trial = engine.synthesise(replace(analysis, f0=source_f0), trial_f0, seed=0)['a2p'][:len(native)]
    calibrated, level_info = level_match(native, trial, MODEL_RATE)
    rendered = resample(calibrated, MODEL_RATE, rate)[:len(original)]
    if rendered.shape != original.shape or not np.isfinite(rendered).all():
        raise ValueError('F0 trial output differs in geometry or contains an invalid value')
    np.save(out / 'pitch_input.npy', rendered)
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError(f'Input changed during inference: {path}')
    record = {'f0_input_evidence': evidence, 'trial_level_calibration': level_info,
              'baseline_max_abs_difference': reconstruction_delta, 'seed': 0, 'training_steps': 0}
    (out / 'inference.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Inference complete; baseline maximum difference {reconstruction_delta:.8g}', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
