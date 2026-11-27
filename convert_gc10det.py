"""Convert original GC10 XML labels and reproduce the recorded subset by hashes, not by reshuffling."""
import argparse
import csv
import hashlib
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from wdr.runtime import ROOT, sha256

NAME_TO_ID = {'1_chongkong': 0, '2_hanfeng': 1, '3_yueyawan': 2, '4_shuiban': 3,
              '5_youban': 4, '6_siban': 5, '7_yiwu': 6, '8_yahen': 7, '9_zhehen': 8,
              '10_yaozhe': 9, '10_yaozhed': 9}


def convert(xml):
    root = ET.parse(xml).getroot()
    w = int(float(root.findtext('size/width'))); h = int(float(root.findtext('size/height')))
    if w <= 0 or h <= 0: raise ValueError(f'Invalid dimensions: {xml}')
    lines = []
    for obj in root.iter('object'):
        name = obj.findtext('name')
        if name not in NAME_TO_ID: continue  # Matches the historical converter.
        xmin, ymin, xmax, ymax = [float(obj.findtext('bndbox/' + key)) for key in ('xmin','ymin','xmax','ymax')]
        coords = ((xmin+xmax)/2/w, (ymin+ymax)/2/h, (xmax-xmin)/w, (ymax-ymin)/h)
        coords = [min(max(value, 0), 1) for value in coords]
        lines.append(str(NAME_TO_ID[name]) + ' ' + ' '.join(f'{value:.6f}' for value in coords))
    return root.findtext('filename'), '\n'.join(lines) + '\n' if lines else ''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Raw GC10 root containing JPGs and XMLs (often lable/)')
    p.add_argument('--output', type=Path, default=ROOT / 'data/gc10det')
    a = p.parse_args()
    if not a.source.is_dir(): p.error('Source directory does not exist')
    if a.output.exists(): p.error('Output exists; use a fresh destination')
    images, labels = defaultdict(list), defaultdict(list)
    for file in a.source.rglob('*'):
        if file.suffix.lower() == '.jpg': images[file.name].append(file)
        elif file.suffix.lower() == '.xml':
            name, text = convert(file)
            if name and text: labels[name].append(text)
    plan = []
    for split in ('train','val','test'):
        with (ROOT / 'splits/gc10det' / f'{split}.csv').open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                name = Path(row['image_path']).name
                image = next((x for x in images[name] if sha256(x) == row['image_sha256']), None)
                content = None
                for text in labels[name]:
                    for newline in ('\n', '\r\n'):
                        data = text.replace('\n', newline).encode('utf-8')
                        if hashlib.sha256(data).hexdigest() == row['label_sha256']: content = data; break
                    if content is not None: break
                if image is None or content is None:
                    p.error(f'Input does not match the recorded subset/annotation version: {name}')
                plan.append((image, a.output / row['image_path'], a.output / row['label_path'], content))
    for image, dst_image, dst_label, content in plan:
        dst_image.parent.mkdir(parents=True, exist_ok=True); dst_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, dst_image); dst_label.write_bytes(content)
    print(f'Converted and verified {len(plan)} image/label pairs in the original recorded splits.')


if __name__ == '__main__': main()
