"""Save a deployed Spidy Cloud URL. Existing encrypted phone pairing stays in Windows."""

import argparse
import json
import os
from pathlib import Path

from spidy.desktop.cloud_bridge import cloud_url

parser = argparse.ArgumentParser()
parser.add_argument("--url", required=True)
args = parser.parse_args()
url = cloud_url(args.url)
path = Path(os.environ.get("APPDATA", str(Path.home()))) / "Spidy" / "cloud_connection.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"url": url}, indent=2), encoding="utf-8")
print("Spidy Cloud address saved. Restart Spidy after the cloud service and phone are configured.")
