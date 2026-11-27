#!/usr/bin/env python
"""Inject results/results.md between the RESULTS markers in README.md (keeps README in sync with measurements)."""
import re
from pathlib import Path
r = Path("README.md").read_text(); res = Path("results/results.md").read_text().strip()
r = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->", lambda m: f"<!-- RESULTS:START -->\n{res}\n<!-- RESULTS:END -->", r, flags=re.S)
Path("README.md").write_text(r)
