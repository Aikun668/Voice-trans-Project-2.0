"""Make display peaks from the sixteen existing WAVs, with the QA hashes checked."""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


HERE = Path(__file__).resolve().parent
BATCH = HERE.with_name('F1_NEURALSVB_FOUR_SONGS_2026-11-21_v001')
BLOCK = 480  # 10 ms at 48 kHz


def track(item):
    file = BATCH / 'audio' / item['file']
    if hashlib.sha256(file.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError(f'WAV differs from the four-song QA record: {file}')
    audio, rate = sf.read(file, dtype='float32')
    if audio.ndim != 1 or len(audio) != item['frames'] or rate != 48000:
        raise ValueError(f'Unexpected WAV geometry: {file}')
    blocks = np.pad(audio, (0, -len(audio) % BLOCK)).reshape(-1, BLOCK)
    peaks = np.column_stack((blocks.min(axis=1), blocks.max(axis=1)))
    return {'file': item['file'], 'sha256': item['sha256'],
            'peaks': np.rint(peaks.ravel() * 1000).astype(int).tolist()}


def main():
    qa = json.loads((BATCH / 'audio' / 'qa.json').read_text(encoding='utf-8'))
    takes = []
    for key, entry in qa['records'].items():
        song_id, side = key.rsplit('_', 1)
        original, svb = entry['original'], entry['svb']
        if (original['frames'], original['rate']) != (svb['frames'], svb['rate']):
            raise ValueError(f'Original and SVB take lengths differ: {key}')
        takes.append({'id': key, 'song_id': song_id, 'song': entry['input']['song'], 'side': side,
                      'rate': original['rate'], 'frames': original['frames'], 'block': BLOCK,
                      'original': track(original), 'svb': track(svb)})
    if len(takes) != 8 or len({item['song_id'] for item in takes}) != 4:
        raise ValueError('Expected two takes of each of the four songs')
    payload = json.dumps(takes, ensure_ascii=False, separators=(',', ':'))
    with (HERE / 'waveforms.js').open('x', encoding='utf-8') as file:
        file.write(f'const NASAL_TAKES = {payload};\n')
    print('8 takes and 16 WAV hashes verified')


if __name__ == '__main__':
    main()
