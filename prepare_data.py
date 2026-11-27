"""Recreate the recorded split from user-provided YOLO images/labels, without redistributing images."""
import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path
from wdr.runtime import ROOT, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=('neudet', 'gc10det'))
    p.add_argument('--source', required=True, type=Path, help='Existing dataset root with YOLO .txt annotations')
    p.add_argument('--output', type=Path, help='Defaults to data/<dataset>')
    p.add_argument('--check-only', action='store_true', help='Verify files/hashes without copying')
    a = p.parse_args()
    source = a.source.resolve()
    output = (a.output or ROOT / 'data' / a.dataset).resolve()
    if not source.is_dir(): p.error('Source directory does not exist')
    if not a.check_only and output.exists(): p.error('Output already exists; verify it with --check-only, or choose a new folder')
    if not a.check_only and (output == source or source in output.parents):
        p.error('Output must not be inside the source dataset')
    entries = []
    for split in ('train', 'val', 'test'):
        with (ROOT / 'splits' / a.dataset / f'{split}.csv').open(encoding='utf-8', newline='') as f:
            entries.extend(csv.DictReader(f))
    by_name = defaultdict(list)
    for file in source.rglob('*'):
        if file.is_file() and file.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.txt'}:
            by_name[file.name].append(file)
    digest = {}
    def hash_cached(path):
        if path not in digest: digest[path] = sha256(path)
        return digest[path]
    plan, errors = [], []
    for entry in entries:
        for kind in ('image', 'label'):
            rel = Path(entry[f'{kind}_path'])
            if rel.is_absolute() or '..' in rel.parts: raise ValueError('Unsafe manifest path')
            expected = entry[f'{kind}_sha256']
            direct = source / rel
            candidates = ([direct] if direct.is_file() else []) + by_name[rel.name]
            match = next((f for f in candidates if hash_cached(f) == expected), None)
            if match is None: errors.append(str(rel))
            else: plan.append((match, output / rel))
    if errors:
        p.error(f'{len(errors)} missing/mismatched files. First examples: {errors[:8]}. '
                'Use the same image/annotation version; do not silently regenerate a different split.')
    if not a.check_only:
        for src, dst in plan:
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
    print(f'{a.dataset}: verified {len(entries)} image/label pairs; '
          + ('no files copied.' if a.check_only else f'copied to {output}'))


if __name__ == '__main__': main()
