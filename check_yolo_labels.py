
from pathlib import Path

ROOT = Path(r"D:\yolo dataset\RDD_SPLIT")
SPLITS = ("train", "val", "test")
NUM_CLASSES = 5

for split in SPLITS:
    label_dir = ROOT / split / "labels"
    checked = 0
    invalid = []

    for path in label_dir.rglob("*.txt"):
        checked += 1

        try:
            lines = path.read_text(encoding="utf-8").splitlines()

            for line_no, line in enumerate(lines, start=1):
                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 5:
                    invalid.append(
                        (str(path), line_no, "Expected 5 values")
                    )
                    continue

                try:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    invalid.append(
                        (str(path), line_no, "Non-numeric value")
                    )
                    continue

                if not 0 <= cls < NUM_CLASSES:
                    invalid.append(
                        (str(path), line_no, "Class ID outside 0-4")
                    )

                if not all(map(
                    lambda v: v == v and abs(v) != float("inf"),
                    (x, y, w, h)
                )):
                    invalid.append(
                        (str(path), line_no, "Non-finite coordinate")
                    )
                elif (
                    not all(0 <= v <= 1 for v in (x, y))
                    or not all(0 < v <= 1 for v in (w, h))
                    or x - w / 2 < -1e-6
                    or y - h / 2 < -1e-6
                    or x + w / 2 > 1 + 1e-6
                    or y + h / 2 > 1 + 1e-6
                ):
                    invalid.append(
                        (str(path), line_no, "Invalid bounding box")
                    )

        except (OSError, UnicodeError) as exc:
            invalid.append((str(path), 0, f"Read error: {exc}"))

    print(f"\n--- {split.upper()} ---")
    print(f"Label files checked: {checked}")
    print(f"Invalid entries: {len(invalid)}")

    for item in invalid[:10]:
        print("  ", item)

    if len(invalid) > 10:
        print(f"  ... and {len(invalid) - 10} more")
