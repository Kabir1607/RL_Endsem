"""Download the VGC-Bench opponent checkpoints listed in vgc.opponents.CHECKPOINTS into models/.

    venv/bin/python scripts/download_models.py            # all
    venv/bin/python scripts/download_models.py bc bcsp20  # some
"""

import argparse
import hashlib
import json
import urllib.request

from vgc import config
from vgc.opponents import CHECKPOINT_REVISION, CHECKPOINTS, HF_REPO, checkpoint_path


def full_revision():
    url = f"https://huggingface.co/api/models/{HF_REPO}/commits/main"
    with urllib.request.urlopen(url) as r:
        commits = json.load(r)
    matches = [c["id"] for c in commits if c["id"].startswith(CHECKPOINT_REVISION)]
    if len(matches) != 1:
        raise RuntimeError(f"revision {CHECKPOINT_REVISION} not found in {HF_REPO}")
    return matches[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=list(CHECKPOINTS))
    args = ap.parse_args()
    rev = full_revision()
    config.MODELS_DIR.mkdir(exist_ok=True)
    for name in args.names:
        path = checkpoint_path(name)
        if not path.exists():
            url = f"https://huggingface.co/{HF_REPO}/resolve/{rev}/{CHECKPOINTS[name]}"
            print(f"downloading {name} from {url}")
            urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        print(f"{name}: {path.name} {path.stat().st_size} bytes sha256={digest}")


if __name__ == "__main__":
    main()
