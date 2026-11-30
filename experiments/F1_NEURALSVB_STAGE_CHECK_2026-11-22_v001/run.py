"""Rebuild the selected take with only SVB's vocal-style mapping bypassed."""
import json
from pathlib import Path
import sys

import soundfile as sf
import torch


HERE = Path(__file__).resolve().parent
FOUR_SONGS = HERE.with_name('F1_NEURALSVB_FOUR_SONGS_2026-11-21_v001')
BATCH_AUDIO = FOUR_SONGS / 'audio'
sys.path.insert(0, str(FOUR_SONGS))
from batch import Beautifier, ROOT, compare, levels, prepare, sha, write_wav

LOOP = (2.7, 3.9)
MARK = (3.067, 3.485)


def previous_wav(item):
    path = BATCH_AUDIO / item['file']
    if sha(path) != item['sha256']:
        raise ValueError(f'Previous audio fingerprint differs: {path}')
    wav, rate = sf.read(path)
    if wav.shape != (item['frames'],) or rate != item['rate']:
        raise ValueError(f'Previous audio format differs: {path}')
    return wav, rate


def main(out):
    out.mkdir(exist_ok=False)
    previous = json.loads((BATCH_AUDIO / 'qa.json').read_text(encoding='utf-8'))
    take = previous['records']['ganghao_thin']
    for path, expected in previous['checksums'].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'Model fingerprint differs: {path}')
    original, rate = previous_wav(take['original'])
    svb, rate_svb = previous_wav(take['svb'])
    if rate_svb != rate or svb.shape != original.shape:
        raise ValueError('Previous original and SVB audio do not share a sample axis')

    torch.set_num_threads(2)
    model = Beautifier()
    bypasses = []

    def bypass_mapping(_module, args, kwargs):
        if kwargs.get('disable_map') is not False:
            raise ValueError('Unexpected inference option from the shared pipeline')
        bypasses.append(True)
        return args, {**kwargs, 'disable_map': True}

    def unexpected_mapping(_module, _args):
        raise RuntimeError('Vocal-style mapping ran in the bypassed comparison')

    item = take['input']
    print('Running the entire recording with vocal-style mapping off', flush=True)
    with model.eng.model.register_forward_pre_hook(bypass_mapping, with_kwargs=True):
        with model.eng.model.z_mapping_function.register_forward_pre_hook(unexpected_mapping):
            _, rebuilt, new_rate, provenance = prepare(model, Path(item['output']).stem, item)
    if len(bypasses) != 1 or new_rate != rate or rebuilt.shape != original.shape:
        raise ValueError('Reconstruction did not run once on the same sample axis')
    if provenance['target_diagnostics'] != item['target_diagnostics']:
        raise ValueError('Pitch input preparation differs from the full SVB run')

    first, last = (round(t * rate) for t in LOOP)
    clips = {name: wav[first:last] for name, wav in
             [('01_original', original), ('02_reconstruction', rebuilt), ('03_full_svb', svb)]}
    measured = {name: levels(wav, rate) for name, wav in clips.items()}
    target = min(-23.0, *(v['lufs'] - 3.1 - v['true_peak_dbtp'] for v in measured.values()))
    records, readbacks = {}, {}
    for name, wav in clips.items():
        readbacks[name], records[name] = write_wav(out / f'{name}.wav', wav, rate, measured[name], target)

    for name in ('02_reconstruction', '03_full_svb'):
        records[name]['checks'] = compare(readbacks['01_original'], readbacks[name], rate)
    if sha(ROOT / item['source']) != item['source_sha256'] or sha(ROOT / item['prepared']) != item['output_sha256']:
        raise ValueError('Source audio changed during the run')
    if any(sha(BATCH_AUDIO / take[name]['file']) != take[name]['sha256'] for name in ('original', 'svb')):
        raise ValueError('Previous comparison files changed during the run')
    result = dict(pair=item['pair'], source_seconds=len(original) / rate, focus_seconds=MARK, clip_seconds=LOOP,
                  clip_samples=[first, last], target_lufs=target, mapping_disabled_for_reconstruction=True,
                  seed=0, training_steps=0, listening_status='pending_jade', source=provenance,
                  previous_files={key: take[key] for key in ('original', 'svb')},
                  model_checksums=previous['checksums'], outputs=records)
    (out / 'qa.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for name, info in records.items():
        print(name, info['frames'], info['loudness'], info.get('checks', {}).get('errors', []), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
