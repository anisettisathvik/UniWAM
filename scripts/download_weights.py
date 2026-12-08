"""Download the frozen ResNet-18 ImageNet weights (timm "ResNet strikes back" a1_0 release, Apache-2.0)."""

import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth"
SHA256_PREFIX = "d63eafa0"  # the file name carries the first 8 hex digits of its SHA-256

out = Path("weights") / URL.rsplit("/", 1)[1]
out.parent.mkdir(exist_ok=True)
if not out.exists():
    urllib.request.urlretrieve(URL, out)
digest = hashlib.sha256(out.read_bytes()).hexdigest()
assert digest.startswith(SHA256_PREFIX), f"checksum mismatch: {digest}"
print(f"{out} OK ({digest[:16]}...)")
