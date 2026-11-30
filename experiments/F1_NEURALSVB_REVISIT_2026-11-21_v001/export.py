"""Export level-matched model runs and check the actual WAV files."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from run import EXPERIMENTS, ROOT, sha
from run_poc_batch import check_output, resample
from f1_poc import measure_loudness, run_ffmpeg
from level_match import level_match

sys.path.insert(0, str(EXPERIMENTS / 'F2_REFERENCE_FREE_TRIAL_2026-11-14_v001'))
from audio_qa import levels, pitch

MODEL_RATE = 22050
MODEL_HOP = 128


def export(inference, out, calibrate):
    out.mkdir(exist_ok=False)
    provenance = json.loads((inference / 'inference.json').read_text(encoding='utf-8'))
    clips, sources, adjustments = {}, {}, {}
    for side, item in provenance['inputs'].items():
        prepared = ROOT / item['prepared']
        if sha(prepared) != item['output_sha256'] or sha(ROOT / item['source']) != item['source_sha256']:
            raise ValueError(f'Source fingerprint mismatch: {side}')
        original, rate = sf.read(prepared)
        source_native = resample(original, rate, MODEL_RATE)
        sources[side] = (original, rate)
        clips[f'{side}_original'] = (original, rate, side)
        with np.load(inference / f'{side}.npz') as data:
            for name in ('a2p', 'vocoder'):
                native = data[name]
                if len(native) != data['samples_22k'] or not np.isfinite(native).all():
                    raise ValueError(f'Invalid native output: {side} {name}')
                if len(native) < len(source_native):
                    raise ValueError(f'Model output too short: {side} {name}')
                # The official feature extractor right-pads to a complete hop.
                native = native[:len(source_native)]
                versions = {name: native}
                if calibrate and name == 'a2p':
                    fixed, info = level_match(source_native, native, MODEL_RATE)
                    versions['a2p_level'] = fixed
                    adjustments[f'{side}_a2p_level'] = info
                for variant, audio in versions.items():
                    external = resample(audio, MODEL_RATE, rate)
                    if len(external) < len(original):
                        raise ValueError(f'Model output too short: {side} {variant}')
                    clips[f'{side}_{variant}'] = (external[:len(original)], rate, side)

    loud = {name: levels(x, rate) for name, (x, rate, _) in clips.items()}
    target = min(-23, *(m['lufs'] - 3.1 - m['true_peak_dbtp'] for m in loud.values()))
    readbacks, final_levels, report = {}, {}, {}
    for name, (x, rate, side) in clips.items():
        src, source_rate = sources[side]
        gain = target - loud[name]['lufs']
        expected = x * 10 ** (gain / 20)
        path = out / f'{name}.wav'
        sf.write(path, expected, rate, subtype='PCM_24')
        y, actual_rate = sf.read(path)
        metadata = sf.info(path)
        if (metadata.subtype != 'PCM_24' or y.shape != src.shape or actual_rate != source_rate
                or not np.isfinite(y).all() or np.max(np.abs(y - expected)) > 2 ** -22):
            raise ValueError(f'Export readback mismatch: {name}')
        decoded = run_ffmpeg(['-v', 'error', '-nostdin', '-xerror', '-i', str(path), '-f', 's32le', 'pipe:1']).stdout
        if not np.array_equal(np.frombuffer(decoded, dtype='<i4') / 2 ** 31, y):
            raise ValueError(f'FFmpeg PCM decode mismatch: {name}')
        readbacks[name] = y
        final = measure_loudness(y, rate)
        final_levels[name] = final
        measured = levels(y, rate)
        common_errors = []
        if measured['true_peak_dbtp'] > -3 or abs(measured['lufs'] - target) > .2:
            common_errors.append('Export loudness or true peak outside limit')
        if np.max(np.abs(y)) >= 1 - 2 ** -23:
            common_errors.append('Clipped export')
        report[name] = dict(file=path.name, sha256=sha(path), rate=rate, frames=len(y),
                            side=side, seconds=len(y) / rate, gain_db=gain,
                            input_sha256=provenance['inputs'][side]['source_sha256'],
                            loudness=measured, technical_pass=not common_errors, errors=common_errors)

    hp = {'hop_size': MODEL_HOP, 'audio_sample_rate': MODEL_RATE}
    for name, (_, rate, side) in clips.items():
        ref_name = f'{side}_original'
        anchor, y = readbacks[ref_name], readbacks[name]
        t0, f0 = pitch(anchor, rate)
        t1, f1 = pitch(y, rate)
        if not np.array_equal(t0, t1):
            raise ValueError(f'Pitch time axes differ: {name}')
        shared = np.isfinite(f0) & np.isfinite(f1)
        union = np.isfinite(f0) | np.isfinite(f1)
        overlap = float(shared.sum() / max(1, union.sum()))
        delta = np.abs(f1[shared] - f0[shared])
        summary = report[name]
        summary['praat'] = dict(voiced_overlap=overlap, shared_frames=int(shared.sum()),
                                median_cents=float(np.median(delta)) if len(delta) else None,
                                p95_cents=float(np.percentile(delta, 95)) if len(delta) else None)
        if name != ref_name:
            native = resample(y, rate, MODEL_RATE)
            check = check_output(SimpleNamespace(hp=hp), anchor, rate, final_levels[ref_name], native, MODEL_RATE)
            summary['previous_contract'] = check
            summary['errors'].extend(check['errors'])
        if overlap < .95:
            summary['errors'].append('Praat voiced overlap below 95%')
        summary['technical_pass'] = not summary['errors']
        if name in adjustments:
            summary['level_adjustment'] = adjustments[name]
        print(name, summary['technical_pass'], summary['errors'], summary['praat'], flush=True)

    result = dict(target_lufs=target, listening_status='pending_jade', outputs=report, provenance=provenance)
    (out / 'qa.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    export(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), '--calibrate' in sys.argv[3:])
