"""Recheck provenance, partition training windows and render matched-level review excerpts."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREP = ROOT / 'experiments/F1_OPEN_VOICE_PREP_2026-11-18_v001'
sys.path.insert(0, str(ROOT / 'experiments/F2_REFERENCE_FREE_TRIAL_2026-11-14_v001'))
from audio_qa import levels, pitch


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    with path.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def excerpt(out, tag, side, row, files, spans):
    key = row['pair'] + '_' + side
    rec = files[key]
    source = PREP / 'audio_v002' / rec['output']
    assert sha(source) == rec['output_sha256']
    words = spans[key]
    t0,t1 = row[side]
    hit, = [i for i,w in enumerate(words) if w[1:] == [t0,t1]]
    first = max(0, hit - 2)
    last = min(len(words)-1,hit + 3)
    # Match the actual lyric around the chosen character. Avoid crossing into the next line.
    if tag == 'old': first,last=hit,hit+5
    if tag == 'risk': first,last=hit-2,hit+1
    if tag == 'new': first,last=0,6
    x, sr = sf.read(source)
    i0 = max(0, round((words[first][1]-.12)*sr))
    i1 = min(len(x), round((words[last][2]+.12)*sr))
    cut = x[i0:i1]
    gain = -23 - levels(cut,sr)['lufs']
    file = out/'audio'/f'{tag}_{side}.wav'
    sf.write(file,cut*10**(gain/20),sr,subtype='PCM_24')
    y,rate = sf.read(file)
    measured = levels(y,rate)
    t,f = pitch(cut,sr); u,h = pitch(y,rate)
    shared = np.isfinite(f)&np.isfinite(h)
    overlap = float(shared.sum()/(np.isfinite(f)|np.isfinite(h)).sum())
    error = float(np.median(abs(h[shared]-f[shared])))
    assert rate==sr and np.array_equal(t,u) and len(y)==len(cut) and np.isfinite(y).all() and np.max(abs(y))<1
    assert abs(measured['lufs']+23)<=.2 and measured['true_peak_dbtp']<=-1 and overlap>=.95 and error<2
    assert np.max(abs(y-cut*10**(gain/20))) < 2**-22
    assert sha(ROOT/rec['source'])==rec['source_sha256']
    return dict(file='audio/'+file.name, source=rec['source'],source_sha256=rec['source_sha256'],wav_sha256=sha(file),rate=sr,samples=len(y),source_samples=[i0,i1],gain_db=gain,word_in_clip=[t0-i0/sr,t1-i0/sr],context_asr=''.join(w[0] for w in words[first:last+1]),duration=len(y)/sr,voiced_overlap=overlap,pitch_error_cents=error,**measured)


def main(out):
    out.mkdir(exist_ok=False); (out/'audio').mkdir()
    for name in ('train','validation','test','pairs'):
        assert load(HERE/'reindexed'/f'{name}.json')==load(PREP/'index_v001'/f'{name}.json')
    train=load(HERE/'reindexed/train.json')
    keep=[r for r in train if abs(r['pitch_diff_cents'])<100]
    hold=[r for r in train if abs(r['pitch_diff_cents'])>=100]
    assert len(keep)+len(hold)==108
    save(out/'train_candidates.json',keep); save(out/'pitch_review.json',hold)
    files=load(PREP/'audio_v002/files.json'); spans=load(PREP/'alignment_v001/words.json')
    cases=[('new','new_因为刚好遇见你05','刚',keep),('old','old04','因',keep),('risk','new_因为刚好遇见你01','哭',hold)]
    samples=[]
    for tag,pair,char,group in cases:
        row,=[r for r in group if r['pair']==pair and r['char']==char]
        samples.append(dict(tag=tag,pair=pair,char=char,pitch_diff=row['pitch_diff_cents'],**{side:excerpt(out,tag,side,row,files,spans) for side in ('thin','normal')}))
    summary={}
    for name,rows in [('candidate',keep),('held',hold)]:
        summary[name]=dict(count=len(rows),thin_seconds=round(sum(r['thin'][1]-r['thin'][0] for r in rows),2),songs=sorted({r['song'] for r in rows}),old=sum(r['pair'].startswith('old') for r in rows))
    save(out/'audit.json',dict(status='pending_jade',summary=summary,samples=samples))
    page=(HERE/'review_template.html').read_text(encoding='utf8').replace('/*SAMPLES*/[]',json.dumps(samples,ensure_ascii=False))
    (out/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('out',type=Path); main(p.parse_args().out)
