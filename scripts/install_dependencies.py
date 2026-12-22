#!/usr/bin/env python3
"""Install a selected Python dependency profile without replacing torch binaries.

By default only the installation plan is printed. ``--install`` is required to
invoke pip. CUDA extensions and model weights are never installed by this tool.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PROFILES = {name: ROOT / "requirements" / f"{name}.txt"
            for name in ("interface", "hf")}
TORCH_PROFILES = {"hf"}


def torch_constraints() -> dict[str, str]:
    """Require the caller to select a torch/torchaudio binary pair first."""
    versions = {}
    for name in ("torch", "torchaudio"):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            raise ValueError("Install a matching torch and torchaudio pair using the "
                             "official PyTorch instructions before selecting an audio/model profile") from None
        if not re.fullmatch(r"[A-Za-z0-9_.+!-]+", version):
            raise ValueError("Installed torch package metadata has an unsupported version")
        versions[name] = version
    # CUDA build suffixes may differ in formatting; the public release must match.
    if versions["torch"].split("+", 1)[0] != versions["torchaudio"].split("+", 1)[0]:
        raise ValueError("Installed torch and torchaudio releases differ; choose a compatible "
                         "pair before installing frontend dependencies")
    # Keep a GPU environment's existing kernel compiler when it is present.
    try:
        triton = metadata.version("triton")
    except metadata.PackageNotFoundError:
        pass
    else:
        if not re.fullmatch(r"[A-Za-z0-9_.+!-]+", triton):
            raise ValueError("Installed Triton metadata has an unsupported version")
        versions["triton"] = triton
    return versions


def pip_conflicts():
    result = subprocess.run([sys.executable, "-m", "pip", "check"],
                            capture_output=True, text=True, check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError("Cannot obtain the existing pip dependency report")
    return sorted(set(result.stdout.splitlines())) if result.returncode else []


def install(profile: str, *, execute: bool = False, allow_existing_conflicts=False) -> dict:
    requirement = PROFILES[profile]
    if not requirement.is_file():
        raise ValueError("The selected dependency requirements file is missing")
    if profile in TORCH_PROFILES and not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise ValueError("The audio/model reference profiles support Python 3.10-3.12")
    preserved = torch_constraints() if profile in TORCH_PROFILES else {}
    plan = {"profile": profile, "requirements": str(requirement.relative_to(ROOT)),
            "preserved_packages": preserved, "installed": False,
            "gpu_backend_installed": False, "model_loaded": False}
    optional_requirements = []
    if profile == "hf":
        try:
            metadata.version("kernels")
            transformers = metadata.version("transformers")
        except metadata.PackageNotFoundError:
            pass
        else:
            # Transformers 5.3 constructs LayerRepository without a revision.
            # kernels 0.15+ requires one, even when using native SDPA.
            if transformers.startswith("5.3."):
                optional_requirements.append("kernels<0.15")
                plan["optional_requirements"] = optional_requirements
    if not execute:
        return plan
    before = pip_conflicts() if allow_existing_conflicts else []
    with tempfile.TemporaryDirectory(prefix="jev-dependencies-") as temporary:
        command = [sys.executable, "-m", "pip", "install", "-r", str(requirement), *optional_requirements]
        if preserved:
            constraint = Path(temporary) / "preserve-torch.txt"
            constraint.write_text("".join(f"{name}=={version}\n"
                                          for name, version in preserved.items()))
            command.extend(["--constraint", str(constraint)])
        subprocess.run(command, check=True)
    # Detect a package manager or local hook that changed protected binaries.
    if preserved and torch_constraints() != preserved:
        raise RuntimeError("The installed torch binary package versions changed unexpectedly")
    if allow_existing_conflicts:
        after = pip_conflicts()
        introduced = sorted(set(after) - set(before))
        if introduced:
            raise RuntimeError("New dependency conflicts: " + "; ".join(introduced))
        plan.update(pip_check_status="PREEXISTING_CONFLICTS" if after else "PASS",
                    preexisting_conflicts=before, remaining_conflicts=after)
    else:
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    plan["installed"] = True
    return plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="interface")
    parser.add_argument("--install", action="store_true", help="Run pip for this profile")
    parser.add_argument("--allow-existing-conflicts", action="store_true",
                        help="Report existing image conflicts and reject any newly introduced conflict")
    args = parser.parse_args(argv)
    try:
        plan = install(args.profile, execute=args.install,
                       allow_existing_conflicts=args.allow_existing_conflicts)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Dependency setup failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
