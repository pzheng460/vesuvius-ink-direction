"""Re-score the packaged TIFF pairs with the end-user command."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
results = []
for folder in sorted((root / "benchmark/pairs").iterdir()):
    cmd = [sys.executable, str(root / "ink_direction.py"),
           str(folder/"forward.tif"), str(folder/"reverse.tif")]
    process = subprocess.run(cmd, text=True, capture_output=True)
    if process.returncode not in (0, 2) or not process.stdout:
        raise RuntimeError(process.stderr)
    result = json.loads(process.stdout)
    result.pop("selected_path")
    result["crop"] = folder.name
    ref = np.asarray(Image.open(folder/"reference.png"))
    for key in ("forward","reverse"):
        predicted = np.asarray(Image.open(folder/(key+".tif"))) >= 128
        tp = np.count_nonzero(predicted & (ref == 255))
        fp = np.count_nonzero(predicted & (ref == 0))
        fn = np.count_nonzero(~predicted & (ref == 255))
        result[key+"_dice"] = 2*tp/(2*tp+fp+fn)
    results.append(result)
print(json.dumps(results, indent=2))
