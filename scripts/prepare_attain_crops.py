"""Convert Attain WS_V1.0 YOLO labels into Low/High CNN crop folders.
Supports YOLO boxes (class x_center y_center width height) and polygons
(class x1 y1 x2 y2 ...), with normalized coordinates.
"""
import argparse, json, random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

CLASS_SEVERITY = {
    0: ("Alligator crack - High", "high"),
    1: ("Alligator crack - Low", "low"),
    2: ("Alligator crack - low", "low"),
    3: ("Block crack - Low", "low"),
    4: ("Faded marking - High", "high"),
    5: ("Faded marking - Low", "low"),
    6: ("Linear crack - High", "high"),
    7: ("Linear crack - Low", "low"),
    8: ("Manhole - High", "high"),
    9: ("Manhole - Low", "low"),
    10: ("Patch - Low", "low"),
    11: ("Pothole - High", "high"),
    12: ("Pothole - Low", "low"),
    13: ("Raveling - Low", "low"),
    14: ("Weathering - High", "high"),
    15: ("Weathering - Low", "low"),
}
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

def coords_to_box(parts, width, height):
    vals = [float(v) for v in parts]
    if len(vals) == 4:  # YOLO normalized cx, cy, w, h
        cx, cy, bw, bh = vals
        x1, y1 = (cx - bw / 2) * width, (cy - bh / 2) * height
        x2, y2 = (cx + bw / 2) * width, (cy + bh / 2) * height
    elif len(vals) >= 6 and len(vals) % 2 == 0:  # normalized polygon vertices
        xs, ys = vals[0::2], vals[1::2]
        x1, y1, x2, y2 = min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height
    else:
        return None
    # Allow modest padding around the annotated defect.
    pad_x, pad_y = max(2, (x2 - x1) * 0.05), max(2, (y2 - y1) * 0.05)
    x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    x2, y2 = min(width, int(x2 + pad_x + 1)), min(height, int(y2 + pad_y + 1))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True, help='Folder containing Attain images')
    ap.add_argument('--labels', required=True, help='Folder containing YOLO text labels')
    ap.add_argument('--output', default='data/cnn_severity')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    images_dir, labels_dir, out = Path(args.images), Path(args.labels), Path(args.output)
    if not images_dir.exists() or not labels_dir.exists():
        raise SystemExit(f'Images or labels path not found. images={images_dir} labels={labels_dir}')
    image_map = {}
    for p in images_dir.rglob('*'):
        if p.is_file() and p.suffix.lower() in EXTS:
            image_map[p.stem.lower()] = p
    label_files = sorted(labels_dir.glob('*.txt'))
    if not label_files:
        raise SystemExit(f'No .txt annotation files found in {labels_dir}')
    random.seed(args.seed)
    records, report = [], Counter()
    unmatched = []
    for label in label_files:
        image_path = image_map.get(label.stem.lower())
        if image_path is None:
            unmatched.append(label.name); continue
        try:
            with Image.open(image_path) as im:
                image = im.convert('RGB')
        except Exception:
            report['unreadable_images'] += 1; continue
        w, h = image.size
        for line_no, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
            bits = line.strip().split()
            if len(bits) < 5:  # class + at least 4 coordinates
                continue
            try: class_id = int(float(bits[0]))
            except ValueError: continue
            if class_id not in CLASS_SEVERITY:
                report['unknown_class_ids'] += 1; continue
            box = coords_to_box(bits[1:], w, h)
            if not box:
                report['invalid_annotations'] += 1; continue
            severity = CLASS_SEVERITY[class_id][1]
            crop = image.crop(box)
            if crop.width < 4 or crop.height < 4: continue
            records.append({'source': image_path.name, 'stem': image_path.stem,
                            'class_id': class_id, 'class_name': CLASS_SEVERITY[class_id][0],
                            'severity': severity, 'box': box, 'image_path': str(image_path)})
            report[f'class_{class_id}'] += 1
            report[severity] += 1
    if not records:
        raise SystemExit('No crops were created. Check whether image filenames match label filenames and whether label coordinates are YOLO-normalized.')

    # Split by original image, never by crop, to reduce train/test leakage.
    groups = defaultdict(list)
    for rec in records: groups[rec['stem']].append(rec)
    stems = list(groups.keys()); random.shuffle(stems)
    n = len(stems)
    n_train = max(1, int(n * 0.70))
    n_val = max(1, int(n * 0.15)) if n >= 3 else 0
    split_for_stem = {}
    for i, stem in enumerate(stems):
        split_for_stem[stem] = 'train' if i < n_train else ('val' if i < n_train + n_val else 'test')
    # Clean only generated output folders, not source data.
    for split in ('train', 'val', 'test'):
        for sev in ('low', 'high'):
            (out / split / sev).mkdir(parents=True, exist_ok=True)
            for old in (out / split / sev).glob('*.jpg'): old.unlink()
    saved = Counter()
    current_stem, current_image = None, None
    for idx, rec in enumerate(records, 1):
        split = split_for_stem[rec['stem']]
        if rec['stem'] != current_stem:
            current_image = Image.open(rec['image_path']).convert('RGB')
            current_stem = rec['stem']
        dest = out / split / rec['severity'] / f"{rec['stem']}_c{rec['class_id']}_n{idx:05d}.jpg"
        current_image.crop(rec['box']).save(dest, quality=95)
        saved[f'{split}_{rec["severity"]}'] += 1
    result = {
        'source_images_found': len(image_map), 'label_files': len(label_files),
        'matched_label_files': len(label_files) - len(unmatched), 'unmatched_label_files_count': len(unmatched),
        'unique_source_images_with_crops': len(groups), 'crops_created': len(records),
        'severity_counts': {k: report[k] for k in ('low', 'high')},
        'split_crop_counts': dict(saved), 'class_counts': {CLASS_SEVERITY[i][0]: report[f'class_{i}'] for i in CLASS_SEVERITY},
        'unknown_class_ids': report['unknown_class_ids'], 'invalid_annotations': report['invalid_annotations'],
        'unmatched_label_examples': unmatched[:20],
        'mapping_note': 'Class IDs 0-15 mapped from the supplied Attain WS_V1.0 YAML. Class ID 2 capitalization is normalized to low.'
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'conversion_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(f'\nCNN dataset created at: {out.resolve()}')
    print('Review conversion_report.json before training. Ensure both train classes contain enough crops.')

if __name__ == '__main__': main()
