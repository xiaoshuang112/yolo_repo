from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import hashlib
import json
import os
import re
import shutil

import yaml

from prepare import CLASSES, ROOT, convert_sample

BASE = ROOT / 'datasets' / 'tcp_labelme'
PRIOR = 'reviewed-20261123T151739Z'
VERSION = 'reviewed-merged-20261124T0127'
OLD = BASE / PRIOR
OLD_YOLO = ROOT / 'datasets' / f'tcp_labelme_yolo_full_{PRIOR}'
RAW = BASE / VERSION
DATASET = ROOT / 'datasets' / f'tcp_labelme_yolo_full_{VERSION}'
INCOMING = BASE / 'incoming/tcp3-20261124-0127/tcp3.zip'
AUDIT = INCOMING.parent / '.overlap-audit' / 'overlap.json'
EXPECTED = {'tcp1': 43, 'tcp2': 99, 'tcp3': 117}
SPLIT_COUNTS = {'train': {'tcp1': 34, 'tcp2': 75, 'tcp3': 97}, 'val': {'tcp1': 9, 'tcp2': 24, 'tcp3': 20}}
OLD_VAL = {'manual:TCP2:retracted:20261119', 'manual:TCP3:retracted:20261119', 'run_17954264428420474'}
ADDED_VAL = {'run_17954265784714576', 'run_17954270609592107'}
CONFIRMED = 'tcp3/run_17954267129613694_P15.png'
INCOMING_SHA = 'c8b73ceec4bac1095342d1b900dd8be7a9a441f6d8bfc3bb7f41b40b4ce63a8b'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def file_sha(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()


def raw_staging(root):
    for tcp in EXPECTED:
        (root / tcp).mkdir()
    old_manifest = load(OLD / 'manifest.json')
    previous = load(OLD_YOLO / 'split.json')
    audit = load(AUDIT)
    require(audit['current'] == str(OLD) and audit['incoming'] == str(INCOMING)
            and not audit['warnings'] and not audit['internal_duplicate_groups'], 'Dataset audit mismatch')
    require(set(previous['validation_groups']) == OLD_VAL, 'Previous validation groups changed')
    require(file_sha(INCOMING) == INCOMING_SHA, 'Digest of incoming ZIP changed')
    rows = old_manifest['samples']
    known = {r['image_sha256']: r for r in rows}
    tool_states = {r['group_id']: r['tool_state'] for r in rows}
    require(len(known) == len(rows) == 153, 'Unexpected previous dataset size')
    for row in rows:
        for key in ('image', 'labelme'):
            shutil.copyfile(OLD / row[key], root / row[key])
    removed = []
    added = []
    fixed = []
    expected_overlap = {r['new'] for r in audit['comparison'] if r['kind'] == 'same_png'}
    with ZipFile(INCOMING) as archive:
        entries = [i.filename for i in archive.infolist() if not i.is_dir()]
        images = [s for s in entries if PurePosixPath(s).suffix == '.png']
        labels = {str(PurePosixPath(s).with_suffix('.json')) for s in images}
        require(len(images) == 216 and len(set(entries)) == 432 and set(entries) == set(images) | labels,
                'Unexpected images or annotations in incoming ZIP')
        for image in sorted(images):
            path = PurePosixPath(image)
            require(len(path.parts) == 2 and path.parts[0] in ('tcp2','tcp3'), f'Unexpected path: {image}')
            image_bytes = archive.read(image)
            digest = sha(image_bytes)
            if digest in known:
                require(image in expected_overlap, f'Unaudited duplicate: {image}')
                removed.append(image)
                continue
            require(image not in expected_overlap and not (root / image).exists(),
                    f'Conflicting image path: {image}')
            match = re.fullmatch(r'(run_\d+)_P\d{2}\.png', path.name)
            require(match is not None, f'Missing capture group: {image}')
            label_path = str(path.with_suffix('.json'))
            label_bytes = archive.read(label_path)
            annotation = json.loads(label_bytes.decode('utf-8-sig'))
            if annotation.get('checked') is not True:
                require(image == CONFIRMED, f'Unconfirmed image: {image}')
                annotation['checked'] = True
                label_bytes = (json.dumps(annotation, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
                fixed.append(image)
            tcp = path.parts[0]
            shapes = Counter(s['label'] for s in annotation['shapes'])
            expected = Counter({'search_roi': 1, f'{tcp}_jaw_face': 2})
            require(shapes == expected and annotation['imagePath'] == path.name, f'Annotation mismatch: {image}')
            row = {'image': image, 'image_sha256': digest, 'labelme': label_path,
                   'labelme_sha256': sha(label_bytes), 'tcp': tcp, 'group_id': match.group(1),
                   'capture_id': path.stem, 'tool_state': tool_states.get(match.group(1), 'unknown'),
                   'width': int(annotation['imageWidth']), 'height': int(annotation['imageHeight'])}
            known[digest] = row
            (root / image).write_bytes(image_bytes)
            (root / label_path).write_bytes(label_bytes)
            added.append(row)
    require(set(removed) == expected_overlap and len(removed) == 110 and len(added) == 106
            and fixed == [CONFIRMED], 'Merge counts differ from the audit')
    combined = sorted(rows + added, key=lambda row: row['image'])
    require(Counter(r['tcp'] for r in combined) == EXPECTED, 'Unexpected merged class counts')
    manifest = {**old_manifest, 'version': VERSION,
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'reviewed_counts': EXPECTED, 'unconfirmed_counts': dict.fromkeys(EXPECTED, 0),
                'samples': combined}
    write(root / 'manifest.json', manifest)
    sums = ''.join(f"{r[f'{key}_sha256']}  {r[key]}\n" for r in combined for key in ('image','labelme'))
    (root / 'SHA256SUMS').write_text(sums, encoding='utf-8')
    return combined, {'version': VERSION, 'prior': str(OLD), 'incoming': str(INCOMING),
                      'incoming_sha256': INCOMING_SHA, 'counts': EXPECTED, 'duplicates': len(removed),
                      'added': len(added), 'user_confirmed_checked': fixed,
                      'verified_png_and_labelme': 2 * len(combined)}


def build_yolo(raw, rows, output):
    holdout = OLD_VAL | ADDED_VAL
    previous = load(OLD_YOLO / 'split.json')
    old_split = {r['image_sha256']: r['split'] for r in previous['samples']}
    counts = defaultdict(Counter)
    validated = []
    for kind in ('images','labels'):
        for split in ('train','val'):
            (output / kind / split).mkdir(parents=True)
    for idx, row in enumerate(rows):
        split = 'val' if row['group_id'] in holdout else 'train'
        require(old_split.get(row['image_sha256'], split) == split, 'An existing sample switched splits')
        validated.append(convert_sample(raw, row, output, split, idx))
        counts[split][row['tcp']] += 1
    require({k: dict(v) for k, v in counts.items()} == SPLIT_COUNTS, f'Invalid split counts: {counts}')
    config = {'path': str(DATASET), 'train': 'images/train', 'val': 'images/val',
              'names': {idx: name for name, idx in CLASSES.items()}}
    (output / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    write(output / 'split.json', {'version': VERSION, 'source': str(RAW), 'counts': SPLIT_COUNTS,
                                 'validation_groups': sorted(holdout), 'samples': validated,
                                 'source_manifest_sha256': file_sha(raw / 'manifest.json')})


def main():
    with TemporaryDirectory(prefix='.tcp-merge-', dir=BASE) as directory:
        stage = Path(directory)
        raw, yolo = stage / 'raw', stage / 'yolo'
        if RAW.exists():
            raw = RAW
            transfer = load(raw / 'transfer.json')
            require(transfer['version'] == VERSION and transfer['incoming_sha256'] == INCOMING_SHA
                    and transfer['counts'] == EXPECTED, 'Existing merge mismatch')
            rows = load(raw / 'manifest.json')['samples']
        else:
            require(not DATASET.exists(), 'Prepared data exists without its source')
            raw.mkdir()
            rows, transfer = raw_staging(raw)
            write(raw / 'transfer.json', transfer)
        if DATASET.exists():
            split = load(DATASET / 'split.json')
            require(split['counts'] == SPLIT_COUNTS
                    and split['source_manifest_sha256'] == file_sha(raw / 'manifest.json'), 'Existing split mismatch')
        else:
            yolo.mkdir()
            build_yolo(raw, rows, yolo)
            if raw != RAW:
                raw.rename(RAW)
            yolo.rename(DATASET)
    active = (BASE / 'current').resolve(strict=True)
    require(active in {OLD, RAW}, f'Unexpected active dataset: {active}')
    if active != RAW:
        tmp = BASE / f'.current-{VERSION}-{os.getpid()}'
        tmp.symlink_to(RAW.name)
        try:
            tmp.replace(BASE / 'current')
        finally:
            tmp.unlink(missing_ok=True)
    print(json.dumps({'raw': str(RAW), 'yolo': str(DATASET), 'counts': EXPECTED,
                      'split': SPLIT_COUNTS, 'duplicates': 110, 'added': 106}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
