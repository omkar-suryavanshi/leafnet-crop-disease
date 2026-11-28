"""Save a few test-set images for the demo's example gallery."""
from pathlib import Path

from leafnet.data import get_splits, CLASSES

out = Path(__file__).parent / "examples"
out.mkdir(exist_ok=True)
_, _, test = get_splits()
seen = {}
for row in test:
    c = CLASSES[row["labels"]]
    if seen.get(c, 0) < 2:
        seen[c] = seen.get(c, 0) + 1
        row["image"].convert("RGB").save(out / f"{c}_{seen[c]}.jpg", quality=90)
print("saved", sum(seen.values()), "examples")
