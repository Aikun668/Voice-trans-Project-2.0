"""Train, select on validation renders, freeze, then render held-out audio with thin input only."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import hashlib
import sys
import json
import argparse

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREP = HERE.with_name('F1_OPEN_VOICE_PREP_2026-11-18_v001')
REV = HERE.with_name('F1_OPEN_VOICE_REVIEW_2026-11-18_v002')
sys.path.insert(0,str(HERE.with_name('F2_REFERENCE_FREE_TRIAL_2026-11-14_v001')))
from audio_qa import levels, pitch

edges = np.array([80,240,480,900,1600,2700,4500,7500])
bands = len(edges)-1
load = lambda path: json.loads(path.read_text(encoding='utf8'))
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

def save(path,data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def key(row):
    return (row['pair'],row['char'],*np.round(row['thin'],5),*np.round(row['normal'],5))

def select():
    review = load(REV/'batch/audit.json')
    rejected = set('06 12 13 14 15 16 17 19'.split())
    seen = {}
    for item in review:
        row=dict(pair=item['pair'],char=item['word'])
        for side in ('thin','normal'):
            d=item[side]
            row[side]=np.array(d['word_in_clip'])+d['source_samples'][0]/d['rate']
        seen[key(row)]=item['id']
    full=load(PREP/'index_v001/train.json')
    assert len(full)==108 and len(seen)==20 and set(seen)<=set(map(key,full))
    kept=[]
    for r in full:
        idx=seen.get(key(r))
        if idx in rejected or abs(r['pitch_diff_cents'])>=100: continue
        note='抽样未点名' if idx else '未抽听'
        if r['pair']=='new_因为刚好遇见你05' and r['char']=='刚':note='Jade 确认明显'
        kept.append(dict(**r,review=note,review_id=idx))
    assert len(kept)==len(set(map(key,kept)))==88
    return kept

meta=load(PREP/'audio_v002/files.json')
def read(name):
    m=meta[Path(name).stem]; path=PREP/'audio_v002'/name
    assert digest(path)==m['output_sha256'] and digest(ROOT/m['source'])==m['source_sha256']
    y,sr=sf.read(path);assert len(y)==m['samples'] and sr==m['rate']
    return y,sr

def transform(x,sr):
    n=round(.046*sr);n+=n%2
    hop=round(.010*sr)
    f,t,z=signal.stft(x,sr,nperseg=n,noverlap=n-hop)
    return f,t,z,n,hop

def features(x,sr):
    f,t,z,_,_=transform(x,sr)
    power=np.abs(z)**2
    energy=np.stack([power[(f>=a)&(f<b)].sum(axis=0) for a,b in zip(edges,edges[1:])],axis=1)
    db=10*np.log10(np.maximum(energy,1e-11))
    shape=db-db.mean(axis=1,keepdims=True)
    stamp,cents=pitch(x,sr)
    ix=np.clip(np.rint((t-stamp[0])/.01).astype(int),0,len(cents)-1)
    voiced=np.isfinite(cents[ix])&(t>=stamp[0])&(t<=stamp[-1])
    inputs=np.column_stack((shape,gaussian_filter1d(shape,18,axis=0),np.nan_to_num(cents[ix])/1200,voiced))
    return t,shape,inputs,voiced

@lru_cache(None)
def source_features(name):
    return features(*read(name))

def portion(feat,span):
    t,shape,inp,v=feat
    a,b=span
    mask=(t>=a+.2*(b-a))&(t<=b-.2*(b-a))&v
    if not mask.any():raise ValueError(span)
    return shape[mask].mean(axis=0),inp[mask]

def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32)

def network():
    return nn.Sequential(nn.Linear(2*bands+2,12),nn.Tanh(),nn.Linear(12,bands),nn.Tanh())

def gains(net,x,mu,scale):
    g=net((x-mu)/scale)*3.5
    return (g-g.mean(dim=-1,keepdim=True)).clamp(-4,4)

def render(name,net,mu,scale,fixed=None):
    x,sr=read(name);f,t,z,n,hop=transform(x,sr)
    _,_,inp,v=source_features(name)
    with torch.no_grad():
        pred=gains(net,tensor(inp),mu,scale).numpy() if fixed is None else np.tile(fixed,(len(t),1))
    pred=gaussian_filter1d(pred*v[:,None],3,axis=0)
    centers=np.r_[50,np.sqrt(edges[:-1]*edges[1:]),10000]
    weights=np.stack([np.interp(np.log(np.maximum(1,f)),np.log(centers),np.eye(len(centers))[i]) for i in range(1,bands+1)])
    curve=weights.T@pred.T
    _,y=signal.istft(z*10**(curve/20),sr,nperseg=n,noverlap=n-hop)
    return y[:len(x)],sr

def evaluate(rows,net,mu,scale,fixed=None):
    rendered={name:render(name,net,mu,scale,fixed) for name in sorted({r['thin_file'] for r in rows})}
    feats={name:features(*wav) for name,wav in rendered.items()}
    diffs=[];base=[]
    for r in rows:
        target=portion(source_features(r['normal_file']),r['normal'])[0]
        diffs.append(np.abs(portion(feats[r['thin_file']],r['thin'])[0]-target).mean())
        base.append(np.abs(portion(source_features(r['thin_file']),r['thin'])[0]-target).mean())
    return dict(original=float(np.mean(base)),processed=float(np.mean(diffs))),rendered

def deliver(out,label,x,sr,source):
    wav=out/(label+'.wav')
    gain=-23-levels(x,sr)['lufs']; sf.write(wav,x*10**(gain/20),sr,subtype='PCM_24')
    y,rate=sf.read(wav);original,osr=read(source)
    assert rate==osr==sr and len(y)==len(original) and np.max(abs(y))<1 and np.isfinite(y).all()
    assert np.max(abs(y-x*10**(gain/20)))<2**-22
    measured=levels(y,rate); t,h=pitch(y,sr);u,b=pitch(original,sr)
    shared=np.isfinite(h)&np.isfinite(b);union=np.isfinite(h)|np.isfinite(b)
    overlap=float(shared.sum()/union.sum());error=float(np.median(abs(h[shared]-b[shared])))
    assert np.array_equal(t,u) and overlap>=.95 and error<2 and abs(measured['lufs']+23)<=.2 and measured['true_peak_dbtp']<=-1
    _,ts,z,_,_=transform(original,sr);f,_,w,_,_=transform(y,sr)
    rms=lambda a:10*np.log10(1e-14+np.sum(abs(a)**2,axis=0))
    level=rms(z);shift=rms(w)-level
    quiet=level<=np.percentile(level,10)
    high=rms(z[f>5000])-level
    hiss=(level>np.percentile(level,50))&(high>=np.percentile(high,80))
    # Last 80 ms of voiced runs at least 120 ms long.
    flags=np.isfinite(b);bounds=np.flatnonzero(np.diff(np.r_[False,flags,False])).reshape(-1,2)
    ends=np.zeros(len(ts),bool)
    for start,end in bounds:
        if end-start>=12: ends|=(ts>=u[end-1]-.08)&(ts<=u[end-1])
    metric=lambda a,mask:float(np.median(a[mask])) if mask.any() else None
    return dict(file=wav.name,sha256=digest(wav),samples=len(y),rate=sr,seconds=len(y)/sr,source=source,source_sha256=meta[Path(source).stem]['source_sha256'],voiced_overlap=overlap,pitch_error_cents=error,quiet_delta_db=metric(shift,quiet),tail_delta_db=metric(shift,ends),sibilant_band_delta_db=metric(rms(w[f>5000])-rms(z[f>5000]),hiss),**measured)

def main(out):
    out.mkdir(exist_ok=False);torch.manual_seed(1811);torch.set_num_threads(1)
    train=select();save(out/'train.json',train)
    val=load(PREP/'index_v001/validation.json')
    assert len(val)==13 and {r['song'] for r in val}=={'岁月神偷'} and len({r['song'] for r in train})==4 and all(r['split']=='train' for r in train)
    frames=[];targets=[]
    for r in train:
        a,inp=portion(source_features(r['thin_file']),r['thin'])
        b,_=portion(source_features(r['normal_file']),r['normal'])
        frames.append(tensor(inp));targets.append(b-a)
    counts=Counter(r['song'] for r in train)
    weights=tensor([1/(len(counts)*counts[r['song']]) for r in train])
    target=tensor(targets); fixed=(weights[:,None]*target).sum(0).clamp(-4,4).numpy()
    allframes=torch.cat(frames);mu=allframes.mean(0);scale=allframes.std(0).clamp(min=.2)
    net=network();opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.02)
    zero,fixed_wav=evaluate(val,net,mu,scale,fixed); del fixed_wav
    curve=[];best=float('inf')
    for epoch in range(1,81):
        pred=gains(net,allframes,mu,scale)
        means=torch.stack([chunk.mean(0) for chunk in torch.split(pred,[len(x) for x in frames])])
        loss=(weights*nn.functional.smooth_l1_loss(means,target,reduction='none').mean(1)).sum()+.015*pred.square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if epoch in [5,15,35,80]:
            score,_=evaluate(val,net,mu,scale);curve.append(dict(epoch=epoch,train_loss=float(loss.detach()),**score))
            if score['processed']<best:
                best=score['processed'];state={k:v.detach().clone() for k,v in net.state_dict().items()};selected=epoch
    ck=out/'personal_f1.pt'
    torch.save(dict(weights=state,mean=mu,scale=scale,epoch=selected,edges=edges.tolist(),train_sha256=digest(out/'train.json')),ck)
    save(out/'selection.json',dict(epoch=selected,model_sha256=digest(ck),validation_fixed=zero,curve=curve))
    frozen=torch.load(ck,map_location='cpu',weights_only=True);net.load_state_dict(frozen['weights']);net.eval()
    test=load(PREP/'index_v001/test.json')
    assert len(test)==24 and {r['song'] for r in test}=={'传奇'} and all(r['song'] not in ('传奇','岁月神偷') for r in train)
    scores,wavs=evaluate(test,net,frozen['mean'],frozen['scale'])
    fixed_scores,_=evaluate(test,net,mu,scale,fixed)
    name='new_传奇01_thin.wav';normal=name.replace('_thin','_normal')
    qa=[deliver(out,'thin',*read(name),name),deliver(out,'model',*wavs[name],name),deliver(out,'normal',*read(normal),normal)]
    assert len({q['sha256'] for q in qa})==3
    save(out/'result.json',dict(test_model=scores,test_fixed=fixed_scores,qa=qa,train_songs=counts,train_seconds=sum(r['thin'][1]-r['thin'][0] for r in train),technical_pass=True,listening='pending_jade'))
    print(json.dumps(dict(validation=curve,epoch=selected,test=scores,qa=qa),ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);main(parser.parse_args().out)
