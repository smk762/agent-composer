import subprocess
import time
from pathlib import Path

import requests


async def handler(path):
    time.sleep(1)
    with open(path) as fh:
        data = fh.read()
    Path(path).write_text(data)
    cfg = Path("/etc/app.yaml")
    cfg.read_text()
    subprocess.run(["true"])
    requests.get("http://example.invalid")
    return data
