"""Render the previous NeuralSVB settings on four matched recordings."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.with_name('F1_NEURALSVB_REVISIT_2026-11-21_v001')
sys.path.insert(0, str(PREVIOUS))
from export import MODEL_HOP, MODEL_RATE, check_output, level_match, levels, measure_loudness, pitch, run_ffmpeg
from run import PREP, ROOT, Beautifier, build_target, resample, sha

PAIRS = {'ruobani': 'new_若把你01', 'ganghao': 'new_因为刚好遇见你05',
         'pingfan': 'old01', 'yasu': 'old03'}
SIDES = ('thin', 'normal')


def prepare(model, name, item):
    prepared = PREP / f'{name}.wav'
    source = ROOT / item['source']
    if sha(prepared) != item['output_sha256'] or sha(source) != item['source_sha256']:
        raise ValueError(f'Source fingerprint mismatch: {name}')
    original, rate = sf.read(prepared)
    if original.ndim != 1 or len(original) != item['samples'] or rate != item['rate']:
        raise ValueError(f'Source format mismatch: {name}')
    print(f'Running SVB on {name} ({len(original) / rate:.2f} s)', flush=True)
    native = resample(original, rate, MODEL_RATE)
    analysis = model.analyse(native)
    if analysis.count > 5000:
        raise ValueError(f'Model input exceeds the frame limit: {name}')
    target, target_report = build_target(analysis, use_target=True)
    output = model.synthesise(analysis, target, seed=0)['a2p']
    if len(output) < len(native) or not np.isfinite(output).all():
        raise ValueError(f'Invalid native model output: {name}')
    # Remove only the feature extractor's right padding, as in the previous run.
    fixed, adjustment = level_match(native, output[:len(native)], MODEL_RATE)
    rendered = resample(fixed, MODEL_RATE, rate)
    if len(rendered) < len(original):
        raise ValueError(f'Resampled model output is too short: {name}')
    provenance = dict(item, prepared=str(prepared.relative_to(ROOT)),
                      target_diagnostics=target_report, level_adjustment=adjustment)
    return original, rendered[:len(original)], rate, provenance


def write_wav(path, audio, rate, before, target):
    gain = target - before['lufs']
    expected = audio * 10 ** (gain / 20)
    sf.write(path, expected, rate, subtype='PCM_24')
    actual, read_rate = sf.read(path)
    if (read_rate != rate or actual.shape != audio.shape or not np.isfinite(actual).all()
            or np.max(np.abs(actual - expected)) > 2 ** -22 or np.max(np.abs(actual)) >= 1 - 2 ** -23):
        raise ValueError(f'Invalid exported WAV: {path}')
    decoded = run_ffmpeg(['-v', 'error', '-xerror', '-i', str(path), '-f', 's32le', 'pipe:1']).stdout
    if not np.array_equal(np.frombuffer(decoded, dtype='<i4') / 2 ** 31, actual):
        raise ValueError(f'FFmpeg decode mismatch: {path}')
    measured = levels(actual, rate)
    if abs(measured['lufs'] - target) > .2 or measured['true_peak_dbtp'] > -3:
        raise ValueError(f'WAV outside loudness or peak limit: {path}')
    record = dict(file=path.name, sha256=sha(path), rate=rate, frames=len(actual),
                  seconds=len(actual) / rate, gain_db=gain, loudness=measured)
    return actual, record


def compare(anchor, output, rate):
    hp = {'hop_size': MODEL_HOP, 'audio_sample_rate': MODEL_RATE}
    result = check_output(SimpleNamespace(hp=hp), anchor, rate, measure_loudness(anchor, rate),
                          resample(output, rate, MODEL_RATE), MODEL_RATE)
    a_time, a_pitch = pitch(anchor, rate)
    b_time, b_pitch = pitch(output, rate)
    if not np.array_equal(a_time, b_time):
        raise ValueError('Pitch time axes differ')
    a_voiced, b_voiced = np.isfinite(a_pitch), np.isfinite(b_pitch)
    shared = a_voiced & b_voiced
    overlap = float(shared.sum() / max(1, (a_voiced | b_voiced).sum()))
    error = np.abs(a_pitch[shared] - b_pitch[shared])
    result['praat_full_wav'] = dict(voiced_overlap=overlap,
                                   median_cents=float(np.median(error)) if len(error) else None,
                                   p95_cents=float(np.percentile(error, 95)) if len(error) else None)
    if overlap < .95:
        result['errors'].append('Praat voiced overlap below 95%')
    result['technical_pass'] = not result['errors']
    return result


def main(out):
    out.mkdir(exist_ok=False)
    manifest = json.loads((PREP / 'files.json').read_text(encoding='utf-8'))
    previous = json.loads((PREVIOUS / 'inference_v001' / 'inference.json').read_text(encoding='utf-8'))
    for path, expected in previous['checksums'].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'Model fingerprint changed since the previous run: {path}')
    torch.set_num_threads(2)
    model = Beautifier()
    clips = {}
    for song_id, pair in PAIRS.items():
        for side in SIDES:
            key = f'{song_id}_{side}'
            name = f'{pair}_{side}'
            a, b, rate, item = prepare(model, name, manifest[name])
            clips[key] = (a, b, rate, item, levels(a, rate), levels(b, rate))
            print(f'Finished model inference for {key}', flush=True)

    target = min(-23.0, *(m['lufs'] - 3.1 - m['true_peak_dbtp'] for clip in clips.values() for m in clip[-2:]))
    records = {}
    for key, (a, b, rate, item, before_a, before_b) in clips.items():
        anchor, a_report = write_wav(out / f'{key}_original.wav', a, rate, before_a, target)
        rendered, b_report = write_wav(out / f'{key}_svb.wav', b, rate, before_b, target)
        checks = compare(anchor, rendered, rate)
        b_report['checks'] = checks
        if sha(ROOT / item['source']) != item['source_sha256'] or sha(ROOT / item['prepared']) != item['output_sha256']:
            raise ValueError(f'Source changed during batch: {key}')
        records[key] = dict(input=item, original=a_report, svb=b_report)
        print(f'{key} technical_pass={checks["technical_pass"]}: {checks["errors"]}', flush=True)
    report = dict(target_lufs=target, listening_status='pending_jade', training_steps=0,
                  acoustic_step=model.eng.global_step, checksums=previous['checksums'], records=records)
    (out / 'qa.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
