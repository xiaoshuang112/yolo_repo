from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import sys

import cv2
import numpy as np
import yaml

config=Path(sys.argv[1])
manifest=json.loads(config.read_text())
base=Path('/mnt/harddisk/yolo26n-training/datasets/tcp_labelme')
version=manifest['version']
prefix=base/f'.incoming-{version}'
dataset=base/f'pilot-{version}'
working=base/f'.pilot-build-{version}'

names={'tcp1_nozzle':0,'tcp2_jaw_face':1,'tcp3_jaw_face':2}
parts=[]
cutoff=0
for part in manifest['archive_parts']:
    file=prefix/part['name']
    assert file.stat().st_size==part['bytes']
    with file.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==part['sha256']
    parts.append((cutoff,cutoff+part['bytes'],file))
    cutoff+=part['bytes']

def pull(entry):
    start=entry['offset']
    end=start+entry['bytes']
    assert 0<=start<end<=cutoff
    output=[]
    for left,right,part in parts:
        begin,finish=max(start,left),min(end,right)
        if begin<finish:
            with part.open('rb') as f:
                f.seek(begin-left)
                output.append(f.read(finish-begin))
    raw=b''.join(output)
    assert len(raw)==entry['bytes']
    return raw

def bounds(s):
    xs,ys=zip(*s['points'])
    return min(xs),min(ys),max(xs),max(ys)

groups=defaultdict(Counter)
for row in manifest['samples']:
    groups[row['tcp']][row['group_id']]+=1
val_groups=set()
for tcp, choices in groups.items():
    if len(choices)>=2:
        goal=sum(choices.values())*.2
        group=min(choices,key=lambda g:(abs(choices[g]-goal),g))
        val_groups.add((tcp,group))

working.mkdir()
for subset in ['train','val']:
    for kind in ('images','labels'):
        (working/kind/subset).mkdir(parents=True)
counts=defaultdict(Counter)
for row in manifest['samples']:
    image_raw=pull(row['archive_entries']['image'])
    label_raw=pull(row['archive_entries']['labelme'])
    assert hashlib.sha256(image_raw).hexdigest()==row['image_sha256']
    assert hashlib.sha256(label_raw).hexdigest()==row['labelme_sha256']
    annotation=json.loads(label_raw.decode('utf-8-sig'))
    assert annotation['checked'] is True
    image=cv2.imdecode(np.frombuffer(image_raw,np.uint8),cv2.IMREAD_COLOR)
    assert image is not None and image.shape[:2]==(row['height'],row['width'])
    xmin,ymin,xmax,ymax=bounds(next(s for s in annotation['shapes'] if s['label']=='search_roi'))
    left,top=math.floor(xmin),math.floor(ymin)
    right,bottom=min(row['width'],math.ceil(xmax)+1),min(row['height'],math.ceil(ymax)+1)
    cw,ch=right-left,bottom-top
    assert cw>0 and ch>0
    yolo=[]
    for shape in annotation['shapes']:
        label=shape['label']
        if label=='search_roi':
            continue
        x1,y1,x2,y2=bounds(shape)
        assert left<=x1<x2<=right and top<=y1<y2<=bottom
        values=((x1+x2-2*left)/(2*cw),(y1+y2-2*top)/(2*ch),(x2-x1)/cw,(y2-y1)/ch)
        yolo.append(f'{names[label]} '+' '.join(f'{value:.8f}' for value in values))
    subset='val' if (row['tcp'],row['group_id']) in val_groups else 'train'
    output=f"{row['tcp']}_{Path(row['image']).stem}"
    assert cv2.imwrite(str(working/'images'/subset/f'{output}.png'),image[top:bottom,left:right],[cv2.IMWRITE_PNG_COMPRESSION,2])
    (working/'labels'/subset/f'{output}.txt').write_text('\n'.join(yolo)+'\n')
    counts[subset][row['tcp']]+=1
    row.update(split=subset,search_roi_xyxy=[left,top,right,bottom])

spec={'path':str(dataset),'train':'images/train','val':'images/val','names':{v:k for k,v in names.items()}}
(working/'data.yaml').write_text(yaml.safe_dump(spec,sort_keys=False))
summary={'counts':dict(counts),'pilot':True,'no_independent_validation':[k for k in groups if k not in counts['val']]}
(working/'pilot-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(working/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
assert not dataset.exists()
working.rename(dataset)
print(json.dumps(summary,indent=2),flush=True)
