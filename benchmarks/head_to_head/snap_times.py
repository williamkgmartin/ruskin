"""Write RUN/snap_times.json: when each adapter snapshot was complete (file times). snap_times.py RUN_DIR..."""
import json
import re
import sys
from pathlib import Path

for d in map(Path, sys.argv[1:]):
    times = {}
    for p in (d / "snapshots").iterdir():
        m = re.fullmatch(r"step_(\d+)(\.safetensors)?", p.name)
        if m:
            files = p.glob("*.safetensors") if p.is_dir() else [p]
            times[int(m[1])] = max(f.stat().st_mtime for f in files)
    (d / "snap_times.json").write_text(json.dumps(times))
    print(d.name, len(times), "snapshots")
