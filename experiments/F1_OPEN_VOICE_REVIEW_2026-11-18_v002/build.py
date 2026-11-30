from pathlib import Path
import sys
import json
from itertools import groupby

HERE = Path(__file__).resolve().parent
V1 = HERE.with_name('F1_OPEN_VOICE_REVIEW_2026-11-18_v001')
PREP = HERE.with_name('F1_OPEN_VOICE_PREP_2026-11-18_v001')
sys.path.insert(0, str(V1))
sys.path.insert(0, str(PREP))
from review import excerpt, load, save
sys.path.insert(0, str(PREP))
from index_pairs import simple

# Purposeful coverage of all eleven candidate recording pairs, including borderline cases.
picks = [('old01','海'),('old01','跨'),('old01','切'),('old03','要'),('old03','房'),('old03','娘'),
         ('old04','因'),('new_因为刚好遇见你01','笑'),('new_因为刚好遇见你02','抱'),
         ('new_因为刚好遇见你05','许'),('new_因为刚好遇见你06','遇'),
         ('new_若把你01','蒸'),('new_若把你02','流'),('new_若把你03','你'),('new_若把你04','歌'),('new_若把你02','作')]
risk = [('old01','眼'),('old03','快'),('new_因为刚好遇见你01','哭'),('new_若把你03','比')]

def shared_context(row, spans):
    keys = [row['pair']+'_'+s for s in ('thin','normal')]
    tracks = [spans[k] for k in keys]
    centers = []
    for track,side in zip(tracks, ('thin','normal')):
        hit, = [i for i,w in enumerate(track) if w[1:]==row[side]]
        centers.append(hit)
    left = right = 0
    for direction in (-1,1):
        for distance in (1,2):
            ix = [c+distance*direction for c in centers]
            if any(i<0 or i>=len(t) for i,t in zip(ix,tracks)):
                break
            if len({simple(t[i][0]) for i,t in zip(ix,tracks)}) != 1:
                break
            if direction<0: left=distance
            else: right=distance
    return {k:t[c-left:c+right+1] for k,t,c in zip(keys,tracks,centers)}

def main():
    out = HERE/'batch'
    out.mkdir(exist_ok=False)
    (out/'audio').mkdir()
    files=load(PREP/'audio_v002/files.json')
    spans=load(PREP/'alignment_v001/words.json')
    cases=[]
    for status,selection,manifest in [('候选',picks,'train_candidates'),('单列复核',risk,'pitch_review')]:
        rows=load(V1/'review_v001'/f'{manifest}.json')
        for pair,char in selection:
            row, = [r for r in rows if r['pair']==pair and r['char']==char]
            assert row['split']=='train'
            context=shared_context(row,spans)
            tag=f'{len(cases)+1:02}'
            item=dict(id=tag,status=status,word=char,song=row['song'],pair=pair,pitch=row['pitch_diff_cents'])
            for side in ('thin','normal'):
                item[side]=excerpt(out,tag,side,row,files,context)
            cases.append(item)
    assert len({c['pair'] for c in cases if c['status']=='候选'})==11
    save(out/'audit.json',cases)
    html=(HERE/'template.html').read_text(encoding='utf8').replace('/*CASES*/[]',json.dumps(cases,ensure_ascii=False))
    (out/'index.html').write_text(html,encoding='utf8')
    print(sum(c[k]['duration'] for c in cases for k in ('thin','normal')))

if __name__=='__main__':
    main()

