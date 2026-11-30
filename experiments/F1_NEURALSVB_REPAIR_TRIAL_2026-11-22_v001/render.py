"""Compare rendering with a revised pitch input, a local splice, and source-based colour."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from infer import CLIP, HERE, MARK, ROOT, load_input, sha
from batch import compare, levels, pitch, write_wav


def load_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(ROOT / 'f2'))
from poc_phase4b import PAD_S, XFADE_S, splice

render_reference = load_at('prior_f1_render', HERE.with_name('F1_OPEN_VOICE_TRIAL_2026-11-18_v001') / 'train.py')


def source_colour(original, guide, rate, strength, max_db):
    """Transfer a bounded, smoothly varying spectral envelope to the source waveform."""
    freq, time, source, window, hop = render_reference.transform(original, rate)
    _, _, model, _, _ = render_reference.transform(guide, rate)
    # Approximate the broad spectral shape rather than ratios at individual harmonics.
    edges = np.array([250., 430., 680., 1050., 1600., 2500., 3900., 5800., 8000.])
    centers = np.sqrt(edges[:-1] * edges[1:])
    masks = (freq[None, :] >= edges[:-1, None]) & (freq[None, :] < edges[1:, None])
    source_power = masks @ (np.abs(source) ** 2)
    model_power = masks @ (np.abs(model) ** 2)
    source_total = source_power.sum(axis=0)
    model_total = model_power.sum(axis=0)
    source_ratio = source_power / np.maximum(source_total, 1e-12)
    model_ratio = model_power / np.maximum(model_total, 1e-12)
    relative = 10 * np.log10(np.maximum(model_ratio, 1e-4) / np.maximum(source_ratio, 1e-4))
    stamps, cents = pitch(original, rate)
    source_voicing = np.interp(time, stamps, np.isfinite(cents).astype(float), left=0., right=0.)
    active = (source_voicing > .5) & (source_total > source_total.max() * 1e-3)
    active &= model_total > model_total.max() * 1e-3
    per_band = gaussian_filter1d(np.clip(relative * strength, -max_db, max_db) * active[None, :], 3., axis=1)
    frequency_axis = np.r_[250., centers, 9500.]
    weights = np.array([np.interp(np.log(np.maximum(freq, 1.)), np.log(frequency_axis), curve)
                        for curve in np.eye(len(frequency_axis))[1:-1]])
    delta_db = weights.T @ per_band
    _, result = signal.istft(source * 10 ** (delta_db / 20.), rate, nperseg=window, noverlap=window-hop)
    return result[:len(original)], {'strength': strength, 'max_gain_db': max_db,
                                    'measured_max_gain_db': float(np.abs(delta_db).max()),
                                    'active_frames': int(active.sum()), 'band_edges_hz': edges.tolist()}


def checked_clip(audio, anchor, rate, target=-23.):
    a, b = (round(t * rate) for t in CLIP)
    clip = audio[a:b].astype(np.float64)
    measured = levels(clip, rate)
    rendered = clip * 10 ** ((target - measured['lufs']) / 20)
    return rendered, compare(anchor, rendered, rate)


def exposure_change(original, rendered, rate):
    """Record differences in quiet frames, voiced tails and sibilant energy after export."""
    freq, time, a, _, _ = render_reference.transform(original, rate)
    _, _, b, _, _ = render_reference.transform(rendered, rate)
    power_db = lambda z: 10 * np.log10(1e-14 + np.sum(np.abs(z) ** 2, axis=0))
    level = power_db(a)
    level_diff = power_db(b) - level
    quiet = level <= np.percentile(level, 10)
    high = power_db(a[freq > 5000]) - level
    hiss = (level > np.percentile(level, 50)) & (high >= np.percentile(high, 80))
    stamps, f0 = pitch(original, rate)
    voiced = np.isfinite(f0)
    spans = np.flatnonzero(np.diff(np.r_[False, voiced, False])).reshape(-1, 2)
    tails = np.zeros(len(time), dtype=bool)
    for first, stop in spans:
        if stop - first >= 12:
            tails |= (time >= stamps[stop - 1] - .08) & (time <= stamps[stop - 1])
    return {'quiet_median_db': float(np.median(level_diff[quiet])),
            'tail_median_db': float(np.median(level_diff[tails])) if tails.any() else None,
            'sibilant_high_band_median_db': float(np.median((power_db(b[freq > 5000]) -
                                                           power_db(a[freq > 5000]))[hiss])) if hiss.any() else None}


def main(inference, out):
    out.mkdir(exist_ok=False)
    output = out / 'audio'
    output.mkdir()
    _, original, svb, rate, entry, source_files = load_input()
    analysis = json.loads((inference / 'inference.json').read_text(encoding='utf-8'))
    pitch_trial = np.load(inference / 'pitch_input.npy', allow_pickle=False)
    with np.load(inference / 'baseline.npz', allow_pickle=False) as saved:
        controls = {key: saved[key] for key in ('raw', 'vocoder')}

    first, last = (round(t * rate) for t in CLIP)
    original_cut = original[first:last]
    gain_target = -23.0
    anchor = original_cut * 10 ** ((gain_target - levels(original_cut, rate)['lufs']) / 20)
    trials = {'pitch_input': (pitch_trial, {'category': 'pitch_input'})}
    # A wider fallback is tested only to check whether the boundary contributes to the jump.
    for label, span in (('local_original', MARK), ('local_original_wide', (2.98, 3.58))):
        replaced, mask = splice(svb, original, rate, [(*span, 0.)])
        if not np.array_equal(replaced[mask == 0], svb[mask == 0]) or not np.array_equal(replaced[mask == 1], original[mask == 1]):
            raise ValueError('Local splice changed unselected samples or failed to keep the original in the core')
        trials[label] = (replaced, {'category': 'local_original', 'span_s': list(span),
                                    'pad_s': PAD_S, 'crossfade_s': XFADE_S,
                                    'fraction_of_clip_from_original': float(np.mean(mask[first:last]))})

    for label, guide, strength, cap in (
        ('source_colour', svb, .8, 4.5), ('source_colour_mild', svb, .4, 2.5),
        ('source_colour_revised_pitch', pitch_trial, .8, 4.5),
    ):
        coloured, details = source_colour(original, guide, rate, strength, cap)
        trials[label] = (coloured, {'category': 'source_colour', **details})

    checks = {}
    for name, (wav, params) in {'svb': (svb, {}), **{k: (v, {}) for k, v in controls.items()}, **trials}.items():
        if wav.shape != original.shape or not np.isfinite(wav).all():
            raise ValueError(f'Invalid input geometry or content: {name}')
        clip, result = checked_clip(wav, anchor, rate, gain_target)
        difference = float(20 * np.log10(max(np.linalg.norm(clip - anchor) / np.linalg.norm(anchor), 1e-12)))
        checks[name] = dict(params=params, technical_pass=result['technical_pass'], errors=result['errors'],
                            pitch=result['pitch_vs_original'], praat=result['praat_full_wav'], delta_rms_db=difference)
        print(name, checks[name]['technical_pass'], checks[name]['errors'], flush=True)

    role_options = [['pitch_input', 'source_colour_revised_pitch'], ['local_original', 'local_original_wide'],
                    ['source_colour', 'source_colour_mild']]
    selected = [next((name for name in options if checks[name]['technical_pass']), None) for options in role_options]
    selected = [name for name in selected if name is not None]
    clips = {'original': original_cut, 'svb': svb[first:last],
             **{name: trials[name][0][first:last] for name in selected}}
    records, exported = {}, {}
    for name, clip in clips.items():
        exported[name], rec = write_wav(output / f'{name}.wav', clip, rate, levels(clip, rate), gain_target)
        records[name] = rec
    for name in ('svb', *selected):
        result = compare(exported['original'], exported[name], rate)
        if name in selected and not result['technical_pass']:
            raise ValueError(f'Selected candidate failed after WAV export: {name}: {result["errors"]}')
        records[name]['readback_checks'] = result
        records[name]['exposure_change'] = exposure_change(exported['original'], exported[name], rate)
    for path, digest in source_files.items():
        if sha(path) != digest:
            raise ValueError(f'Input changed during the trial: {path}')
    data = {'source_pair': entry['input']['pair'], 'clip_s': CLIP, 'user_mark_s': MARK, 'sample_rate': rate,
            'clip_samples': [first, last], 'target_lufs': gain_target, 'original_svb_baseline_is_diagnostic': True,
            'analysis': analysis, 'checks': checks, 'selected': selected, 'outputs': records, 'listening': 'pending_jade',
            'input_hashes': {str(path.relative_to(ROOT)): digest for path, digest in source_files.items()}}
    (out / 'qa.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f"Selected {len(selected)} distinct repair approaches: {selected}", flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
