#!/usr/bin/env python3
"""pre-commit hook: strip timestamps and hostnames from logger output in .ipynb cells."""

import json
import re
import sys

# Matches: <timestamp> | <hostname> | <rest...>
# Keeps everything from the logger name onward (3rd pipe-delimited field)
LOG_PREFIX = re.compile(
    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"  # timestamp
    r"\s*\|\s*"
    r"[^\|]+"  # hostname
    r"\s*\|\s*"  # delimiter before logger name
)


def scrub_line(line):
    return LOG_PREFIX.sub("", line)


def process_notebook(path):
    with open(path) as f:
        nb = json.load(f)
    changed = False
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            for key in ("text", "data"):
                lines = out.get(key) if key == "text" else (out.get(key, {}).get("text/plain"))
                if not isinstance(lines, list):
                    continue
                new = [scrub_line(_line) for _line in lines]
                if new != lines:
                    if key == "text":
                        out[key] = new
                    else:
                        out[key]["text/plain"] = new
                    changed = True
    if changed:
        with open(path, "w") as f:
            json.dump(nb, f, indent=1)
            f.write("\n")
    return changed


rc = 0
for path in sys.argv[1:]:
    if path.endswith(".ipynb") and process_notebook(path):
        print(f"Scrubbed outputs in {path} -- re-stage before committing")
        rc = 1
sys.exit(rc)
