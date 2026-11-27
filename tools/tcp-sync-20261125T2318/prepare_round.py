from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml

ROOT = Path('/mnt/harddisk/yolo26n-training')
VERSION = 'sync-20261125T2318'
PREVIOUS = 'reviewed-merged-20261124T0127'
DATASET = ROOT / 'datasets' / f'tcp_labelme_yolo_full_{VERSION}'
OLD = ROOT / 'datasets' / f'tcp_labelme_yolo_full_{PREVIOUS}'
DELTA = Path(__file__).parent / 'training-delta'
CLASSES = {'tcp1_nozzle': 0, 'tcp2_jaw_face': 1, 'tcp3_jaw_face': 2}


def check_payload(row, key):
    path = DELTA / row[key]
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != row[f'{key}_sha256']:
        raise ValueError(f'Transfer digest differs: {path}')
    return path


def main():
    past = json.loads((OLD / 'split.json').read_text())
    delta = json.loads((DELTA / 'delta.json').read_text())
    holdout = set(past['validation_groups']) | set(delta['added_validation_groups'])
    edits = {row['image']: row for row in delta['samples']}
    old_splits = {row['image']: row['split'] for row in past['samples']}
    rows = {row['image']: row for row in past['samples']}
    rows.update(edits)
    if len(rows) != 416 or len({row['image_sha256'] for row in rows.values()}) != len(rows):
        raise ValueError('Unexpected input count or duplicate source image')
    if DATASET.exists():
        raise FileExistsError(DATASET)
    with tempfile.TemporaryDirectory(prefix=f'.{DATASET.name}.', dir=DATASET.parent) as staging:
        stage = Path(staging)
        for subset in ('train', 'val'):
            for directory in ('images', 'labels'):
                (stage / directory / subset).mkdir(parents=True)
        counts = defaultdict(Counter)
        converted = []
        for image, row in sorted(rows.items()):
            subset = 'val' if row['group_id'] in holdout else 'train'
            if old_splits.get(image, subset) != subset:
                raise ValueError(f'Existing image changed splits: {image}')
            if image in edits:
                image_path = check_payload(row, 'delta_image')
                label_path = check_payload(row, 'delta_labels')
            else:
                image_path = OLD / row['yolo_image']
                label_path = OLD / row['yolo_labels']
            image_dest = Path('images') / subset / image_path.name
            label_dest = Path('labels') / subset / label_path.name
            os.link(image_path, stage / image_dest)
            os.link(label_path, stage / label_dest)
            counts[subset][row['tcp']] += 1
            converted.append({**row, 'split': subset, 'yolo_image': image_dest.as_posix(),
                              'yolo_labels': label_dest.as_posix()})
        config = {'path': str(DATASET), 'train': 'images/train', 'val': 'images/val',
                  'names': {idx: label for label, idx in CLASSES.items()}}
        (stage / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        split = {'version': VERSION, 'counts': counts, 'validation_groups': sorted(holdout),
                 'excluded_unchecked': delta['excluded_unchecked'], 'samples': converted}
        (stage / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
        stage.rename(DATASET)
    print(json.dumps({'dataset': str(DATASET), 'counts': counts, 'validation_groups': sorted(holdout)}), flush=True)


if __name__ == '__main__':
    main()
