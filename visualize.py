"""IAUNet spatial, channel and temporal relation visualizations.

Place visualize.py in the repository root or its visualization/ directory.
Run without arguments to sample the datasets and render all modes.
Place the epoch 5 snapshots at weights/market1501/snapshot_05.pt and
weights/mars/snapshot_05.pt. Use --checkpoint PATH with --mode to override.

    python visualize.py --mode spatial --inputs a.jpg b.jpg
    python visualize.py --mode channel --inputs photo.jpg --tau 30
    python visualize.py --mode temporal --inputs first.jpg second.jpg third.jpg

Python API (paths are optional when the datasets are installed):

    from visualize import spatial, channel, temporal
    image, arrays = spatial("a.jpg")
    image, arrays = channel("a.jpg", tau=10)
    image, arrays = temporal(["one.jpg", "two.jpg", "three.jpg"])
    print(arrays["percent"])

Functions return a PIL image and a dictionary of NumPy arrays. Pass out="dir"
to also write PNG, NPZ and JSON. The CLI saves to runs/visualizations by default.
Each view uses a separate softmax before averaging original and flipped views.
Display temperature never changes model inference. 
"""
import argparse
import hashlib
import json
import math
import random
import re
from contextlib import contextmanager
from types import SimpleNamespace
import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import models as tv, transforms

# Edit these defaults to use a different dataset layout or training snapshots.
HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / 'image').is_dir() else HERE.parent
MARKET_ROOT = ROOT / 'datasets' / 'Market-1501-v15.09.15'
MARS_ROOT = ROOT / 'datasets' / 'MARS-v160809'
MARKET_CHECKPOINT = ROOT / 'weights' / 'market1501' / 'snapshot_05.pt'
MARS_CHECKPOINT = ROOT / 'weights' / 'mars' / 'snapshot_05.pt'
DEFAULT_CHECKPOINT = {
    'spatial': MARKET_CHECKPOINT,
    'temporal': MARS_CHECKPOINT,
    'channel': MARKET_CHECKPOINT,
}
DEFAULT_OUT = ROOT / 'runs' / 'visualizations'
DEFAULT_DEVICE = 'cpu'
DEFAULT_SEED = 0
PARTS = ['Head','Upper','Lower','Shoes']
DEFAULT_TAU = {'spatial':.07, 'temporal':.0012, 'channel':30.}
TITLES = {'spatial':'Spatial relations', 'temporal':'Temporal relations', 'channel':'Channel relations'}


def sample_market(root, rng, count):
    for split in ('query', 'bounding_box_train', 'bounding_box_test'):
        people = {}
        for path in sorted((root/split).glob('*.jpg')):
            pid = path.stem.split('_')[0]
            if pid.isdigit() and int(pid) > 0:
                people.setdefault(pid, []).append(path)
        if len(people) >= count:
            ids = sorted(people)
            rng.shuffle(ids)
            return [rng.choice(people[pid]) for pid in ids[:count]]
    raise ValueError(f'Need {count} distinct Market-1501 identities under {root}')


def sample_mars(root, rng):
    # Pick an identity, then a tracklet, then a contiguous window in frame order.
    pattern = re.compile(r'(\d{4}C\d+T\d+)F(\d+)\.jpg', re.I)
    for split in ('bbox_test', 'bbox_train'):
        folder = root/split
        if not folder.is_dir():
            continue
        people = sorted(p for p in folder.iterdir()
                        if p.name.isdigit() and int(p.name) > 0 and p.is_dir())
        rng.shuffle(people)
        for person in people:
            tracks = {}
            for path in sorted(person.glob('*.jpg')):
                match = pattern.fullmatch(path.name)
                if match and match[1][:4] == person.name:
                    tracks.setdefault(match[1], []).append((int(match[2]), path))
            candidates = [sorted(track) for track in tracks.values() if len(track) >= 6]
            if candidates:
                track = rng.choice(candidates)
                start = rng.randrange(len(track)-5)
                return [path for _,path in track[start:start+6]]
    raise ValueError(f'No MARS tracklet with six frames under {root}')


@contextmanager
def model_package(video):
    # Both backbones use absolute imports from "models". Keep them isolated
    # when an application calls image and video functions in the same process.
    def loaded():
        return {k:v for k,v in list(sys.modules.items())
                if k == 'models' or k.startswith('models.')}
    saved = loaded()
    path = str(ROOT / ('video' if video else 'image'))
    sys.path.insert(0,path)
    for name in saved:
        del sys.modules[name]
    try:
        yield
    finally:
        sys.path.remove(path)
        for name in loaded():
            del sys.modules[name]
        sys.modules.update(saved)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def extract(a, images):
    video = a.mode == 'temporal'
    ck = torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    state = ck.get('state_dict',ck)
    state = {k.removeprefix('module.'):v for k,v in state.items()}
    with model_package(video):
        if video:
            from models.iaunet import IAUNet
            # The strict checkpoint load below supplies the entire backbone.
            build = tv.resnet50
            with patch.object(tv,'resnet50',lambda **kw:build(weights=None)):
                model = IAUNet(state['classifier.weight'].size(0))
            block = model.layer2[-1].block
        else:
            from models.IAUNet import IAUNet
            model = IAUNet(pretrained=False)
            block = model.iau['5']
    model.load_state_dict(state,strict=True)
    model.to(a.device).eval()
    prep = transforms.Compose([transforms.Resize((256,128)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    x = torch.stack([prep(im) for im in images]).to(a.device)
    if video:
        x = x.transpose(0,1)[None]
    def capture_channel(m, inputs, out):
        row['F'],row['E'] = inputs[0][0,0],out[0,0]
    def capture_relation(m, inputs, out):
        row['scores'] = out.squeeze(-1)
    def capture_parts(m, inputs, out):
        row['P'],context = inputs[0].chunk(2,-1)
        row['updated'] = out
        scores = row['scores']
        i = torch.arange(scores.size(-1),device=x.device)
        mask = ((i[:,None]//4==i//4)|(i[:,None]%4==i%4)) & (i[:,None]!=i)
        row['native'] = scores.masked_fill(~mask,-torch.inf).softmax(-1)
        torch.testing.assert_close(row['native'].bmm(row['P']),context)
    st = block.spatial_temporal
    handles = ([block.channel.register_forward_hook(capture_channel)] if a.mode == 'channel' else
               [st.relation.register_forward_hook(capture_relation),
                st.part_update.register_forward_hook(capture_parts)])
    views = []
    try:
        for inp in (x,x.flip(-1)):
            row = {}
            model(inp)
            views.append({k:v.cpu().numpy().copy() for k,v in row.items()})
    finally:
        for handle in handles:
            handle.remove()
    return {k:np.stack([v[k] for v in views]) for k in views[0]},ck.get('completed_epochs')


def select_pairs(features):
    z = features - features.mean(-1,keepdims=True)
    norm = np.linalg.norm(z,axis=-1,keepdims=True)
    z /= np.maximum(norm,1e-12)
    sim = z@z.T
    np.fill_diagonal(sim,-np.inf)
    sim[norm[:,0]<=1e-12,:] = -np.inf
    sim[:,norm[:,0]<=1e-12] = -np.inf
    ids = []
    for _ in range(4):
        i,j = np.unravel_index(sim.argmax(),sim.shape)
        if not np.isfinite(sim[i,j]):
            raise ValueError('Fewer than eight varying channels')
        ids.extend([int(i),int(j)])
        sim[[i,j],:] = -np.inf
        sim[:,[i,j]] = -np.inf
    return ids


def compute(a,d):
    if a.mode == 'channel':
        f = d['F'].astype(float).reshape(2,512,-1)
        ids = select_pairs(f[0])
        d['ids'] = np.array(ids)
        z = f[:,ids]
        scores = z@z.transpose(0,2,1)
        # The native channel attention includes all 512 columns.
        all_logits = z@f.transpose(0,2,1)
        q = np.exp(all_logits-all_logits.max(-1,keepdims=True))
        d['native'] = q/q.sum(-1,keepdims=True)
    else:
        scores = d['scores'].astype(float)
        parts = np.stack([d['P'][0],d['updated'][0]])
        if a.mode == 'temporal':
            scores = scores[:,0,2::4,2::4]
            parts = parts[:,:,2::4]
        z = parts.reshape(-1,parts.shape[-1]).astype(float)
        z -= z.mean(0)
        axis = np.linalg.svd(z,full_matrices=False)[2][0]
        if axis[np.argmax(abs(axis))]<0:
            axis = -axis
        d['pc1'] = (z@axis).reshape(parts.shape[:-1])
    np.testing.assert_allclose(scores,scores.swapaxes(-1,-2),atol=1e-6)
    d['display_logits'] = scores.copy()
    if a.mode != 'channel':
        scores[...,np.eye(scores.shape[-1],dtype=bool)] = -np.inf
    # Only display probabilities use tau. Do not average before softmax.
    q = np.exp((scores-scores.max(-1,keepdims=True))/a.tau)
    d['view_prob'] = q/q.sum(-1,keepdims=True)
    d['percent'] = 100*d['view_prob'].mean(0)
    np.testing.assert_allclose(d['percent'].sum(-1),100)

@lru_cache(None)
def font(size,bold):
    for face in (('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'),'Arial.ttf'):
        try:
            return ImageFont.truetype(face,size)
        except OSError:
            pass
    return ImageFont.load_default()


def blend(first,last,t):
    return tuple(round((1-t)*a+t*b) for a,b in zip(first,last))


def render(a,images,d,epoch):
    ink,muted,accent = '#122e48','#425f76','#007a79'
    height = {'spatial':240+420*len(images),'temporal':1000,'channel':1040}[a.mode]
    im = Image.new('RGB',(1600,height),'#f1f5f8')
    dr = ImageDraw.Draw(im)
    def label(x,y,value,size=21,color=ink,bold=False,center=False):
        dr.text((x,y),str(value),font=font(size,bold),fill=color,anchor='mm' if center else 'lm')
    def card(x,y,w,h):
        dr.rounded_rectangle((x,y,x+w,y+h),18,'white')
    def frame(photo,x,y,w):
        im.paste(photo.resize((w,w*2),Image.Resampling.LANCZOS),(x,y))
    label(48,46,'IAUNET    /    STAGE 2',20,accent,True)
    label(46,105,TITLES[a.mode],45,ink,True)
    source = f'Epoch {epoch}' if epoch is not None else a.checkpoint.name
    label(930,54,f'{source}   |   Display tau = {a.tau:g}',22,ink,True)
    label(930,104,'Original + horizontal flip   /   Mean after softmax',21,muted)
    def matrix(x,y,p,names,step):
        n = len(names)
        for i,name in enumerate(names):
            label(x+(i+.5)*step,y-23,name,18,muted,True,True)
            label(x-47,y+(i+.5)*step,name,18,muted,True,True)
            for j,v in enumerate(p[i]):
                xx,yy=x+j*step,y+i*step
                rgb=blend((240,246,251),(8,57,140),min(1,v/80))
                dr.rectangle((xx,yy,xx+step-4,yy+step-4),rgb)
                label(xx+step/2-2,yy+step/2-2,f'{v:.1f}' if v else '0',
                      min(20,step//3),'white' if v>44 else ink,False,True)
        if a.mode == 'channel':
            for h in range(0,8,2):
                dr.rectangle((x+step*h-2,y+step*h-2,x+(h+2)*step-2,y+(h+2)*step-2),
                             outline='#d96431',width=3)
    def pc(x,y,w,v):
        r=float(v)/max(float(abs(d['pc1']).max()),1e-15)
        rgb=blend((240,243,246),(12,93,165) if r>0 else (223,102,38),abs(r))
        dr.rectangle((x,y,x+w-4,y+53),rgb)
    if a.mode == 'spatial':
        for k in range(len(images)):
            y=158+420*k
            card(40,y,1520,400)
            frame(images[k],74,y+40,160)
            label(290,y+52,a.inputs[k].name,21,ink,True)
            label(290,y+100,'Body-part features   /   PC1',19,muted)
            for j,name in enumerate(PARTS):
                label(482+j*130,y+155,name,20,muted,False,True)
            for r,name in enumerate(['Initial','Updated']):
                label(290,y+207+r*78,name,19,ink,True)
                for j,v in enumerate(d['pc1'][r,k]):
                    pc(418+j*130,y+180+r*78,130,v)
            matrix(1115,y+56,d['percent'][k],PARTS,82)
        note='Shared PC1 across images and updates: orange = negative, blue = positive.'
    if a.mode == 'temporal':
        card(40,158,1520,742)
        label(75,218,'Input sequence   /   Lower body',26,ink,True)
        count = len(images)
        pitch = 714 // count
        width = min(110,pitch-6)
        for i,photo in enumerate(images):
            x=76+i*pitch
            label(x+pitch/2,286,i+1,20,muted,True,True)
            frame(photo,x+(pitch-width)//2,426-width,width)
            label(x+pitch/2,568,a.inputs[i].stem[-min(9,pitch//10):],14,muted,False,True)
        for r,title in enumerate(['Initial    /    PC1','Updated    /    PC1']):
            label(76,620+r*118,title,19,ink,True)
            for j,v in enumerate(d['pc1'][r,0]):
                pc(76+j*pitch,640+r*118,pitch,v)
        matrix(950,269,d['percent'],list(range(1,count+1)),564//count)
        note='Shared PC1: orange = negative, blue = positive.   |   Temporal neighbors only.'
    if a.mode == 'channel':
        card(40,158,1520,780)
        ids=d['ids']
        label(74,212,'Channel activations',25,ink,True)
        frame(images[0],76,250,106)
        label(212,296,a.inputs[0].name,21,ink,True)
        label(212,351,'Pairs from spatial correlation',21,accent,True)
        label(212,395,'Eight-channel softmax, including self',19,muted)
        for i,h in enumerate(ids):
            x=78+89*i
            label(x+40,501,int(h),19,ink,True,True)
            pair=np.stack([d[key][0,h] for key in ('F','E')])
            for j,m in enumerate(pair):
                z=(m-pair.min())/max(float(np.ptp(pair)),1e-12)
                rgb=np.stack([np.clip(2*z-.25,0,1),np.clip(1.5-abs(3*z-1.5),0,1),
                              np.clip(1.1-1.65*z,0,1)],-1)
                im.paste(Image.fromarray((255*rgb).astype('uint8')).resize((80,160)),(x,527+j*182))
        matrix(908,249,d['percent'],ids,77)
        note='Channel maps: input above, updated below.   |   Blue to red: low to high within each channel.   |   Zero-based IDs.'
    label(48,height-59,'Matrix (%)   /   Row receives from column',20,ink,True)
    label(576,height-59,note,16,muted)
    return im


def visualize(mode, inputs=None, *, checkpoint=None, tau=None, out=None,
              device=DEFAULT_DEVICE, root=None, seed=DEFAULT_SEED):
    """Render one relation type. Accept a path or ordered iterable of paths."""
    if mode not in TITLES:
        raise ValueError(f'Unknown mode: {mode}')
    tau = DEFAULT_TAU[mode] if tau is None else float(tau)
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    sampled = inputs is None
    if sampled:
        rng = random.Random(seed)
        if mode == 'temporal':
            paths = sample_mars(Path(root or MARS_ROOT),rng)
        else:
            paths = sample_market(Path(root or MARKET_ROOT),rng,2 if mode=='spatial' else 1)
    else:
        if root is not None:
            raise ValueError('Choose either root or inputs')
        paths = [Path(inputs)] if isinstance(inputs,(str,Path)) else list(map(Path,inputs))
    if not paths or (mode == 'channel' and len(paths)!=1):
        raise ValueError('Supply one channel image or at least one spatial image')
    if mode == 'temporal' and not 2 <= len(paths) <= 10:
        raise ValueError('Supply 2 to 10 ordered frames for the temporal grid')
    a = SimpleNamespace(mode=mode,inputs=paths,device=str(device),tau=tau,
                        checkpoint=Path(checkpoint or DEFAULT_CHECKPOINT[mode]))
    for path in [a.checkpoint,*paths]:
        if not path.is_file():
            raise FileNotFoundError(path)
    images=[]
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert('RGB'))
    d,epoch=extract(a,images)
    compute(a,d)
    image=render(a,images,d,epoch)
    if out is None:
        return image,d
    prefix=Path(out)/mode
    prefix.parent.mkdir(parents=True,exist_ok=True)
    image.save(prefix.with_suffix('.png'))
    np.savez_compressed(prefix.with_suffix('.npz'),**d)
    meta=dict(mode=mode,stage=2,seed=seed if sampled else None,
              input_mode='sampled' if sampled else 'provided',tau=tau,device=a.device,
              completed_epochs=epoch,checkpoint=a.checkpoint.name,checkpoint_sha256=digest(a.checkpoint),
              inputs=[dict(path=p.name,sha256=digest(p)) for p in paths],
              views=['original','horizontal_flip'],percent=d['percent'].tolist())
    if mode=='channel':
        meta.update(channels=d['ids'].tolist(),selection='pearson_pairs')
    prefix.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    return image,d


def spatial(images=None, **options):
    """Show body-part relations for one or more image paths."""
    return visualize('spatial',images,**options)


def channel(image=None, **options):
    """Show automatic channel pairs and their activation maps for one image."""
    return visualize('channel',image,**options)


def temporal(frames=None, **options):
    """Show lower-body relations for an ordered sequence of frame paths."""
    return visualize('temporal',frames,**options)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode',choices=tuple(TITLES),help='Default: run all modes')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--tau',type=float)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--device',default=DEFAULT_DEVICE)
    parser.add_argument('--seed',type=int,default=DEFAULT_SEED)
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--root',type=Path,help='Market-1501 or MARS root')
    source.add_argument('--inputs',type=Path,nargs='+',help='Image paths in display order')
    opts=vars(parser.parse_args())
    mode=opts.pop('mode')
    if mode is None and any(opts[k] is not None for k in ('checkpoint','tau','inputs','root')):
        parser.error('Choose --mode for custom inputs, checkpoints or temperatures')
    torch.set_num_threads(4)
    for name in ([mode] if mode else TITLES):
        try:
            _,arrays=visualize(name,**opts)
        except (ValueError,FileNotFoundError) as exc:
            parser.error(str(exc))
        print(opts['out'] / (name+'.png'),arrays['percent'].shape)


if __name__ == '__main__':
    main()
