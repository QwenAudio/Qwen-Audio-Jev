"""Keep the bundled frontend separate from the public funasr package."""
from pathlib import Path


# Wheels put funasr here. Source and editable installs keep its upstream layout.
if not (Path(__file__).parent / "funasr").is_dir():
    runtime = Path(__file__).resolve().parents[3] / "third_party" / "runtime" / "FunASR"
    if not (runtime / "funasr").is_dir():
        raise RuntimeError("The SDK installation is missing its bundled FunASR frontend")
    __path__.append(str(runtime))
