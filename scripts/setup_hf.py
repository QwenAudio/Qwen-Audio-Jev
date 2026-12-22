#!/usr/bin/env python3
"""Prepare native HF inference around a caller-selected torch/torchaudio pair."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import site
import subprocess
import sys
import sysconfig
import venv

ROOT = Path(__file__).resolve().parents[1]


OWNER = "qwen-audio-jev-gpu-environment-v1"


def prepare_venv(destination):
    destination = Path(destination).expanduser().absolute()
    marker = destination / ".jev-environment.json"
    if destination.exists():
        if not marker.is_file() or json.loads(marker.read_text()).get("owner") != OWNER:
            raise ValueError("The venv destination already exists and is not owned by this setup tool; "
                             "choose a new --venv directory")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        nested = sys.prefix != sys.base_prefix
        venv.EnvBuilder(with_pip=True, system_site_packages=not nested).create(destination)
        if nested:
            # A nested venv normally inherits only the system interpreter's packages.
            # Expose the active parent's sites behind the new venv's own packages.
            active_sites = set(site.getsitepackages()) | {site.getusersitepackages()}
            parent_sites = [path for path in sys.path if path in active_sites]
            purelib = sysconfig.get_path("purelib", vars={"base": str(destination),
                                                         "platbase": str(destination)})
            (Path(purelib) / "jev-parent-sites.pth").write_text(
                "".join(f"import site; site.addsitedir({path!r})\n" for path in parent_sites),
                encoding="utf-8",
            )
        marker.write_text(json.dumps({"owner": OWNER, "base_python": sys.executable,
                                      "python_version": platform.python_version()}, indent=2) + "\n")
    python = destination / "bin" / "python"
    if not python.is_file():
        raise ValueError("The managed venv is incomplete; choose a new --venv directory")
    return destination, python


def protected_stack():
    from install_dependencies import torch_constraints

    packages = {}
    for name, version in torch_constraints().items():
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"Cannot locate the installed {name} module")
        packages[name] = [version, str(Path(spec.origin).resolve())]
    return packages


def read_child_stack(python, env):
    code = "import json,setup_hf; print(json.dumps(setup_hf.protected_stack()))"
    output = subprocess.run([str(python), "-c", code], cwd=ROOT / "scripts", env=env,
                            text=True, capture_output=True)
    if output.returncode:
        raise ValueError("Cannot verify the selected torch/torchaudio stack in the managed venv. "
                         "Choose a new --venv directory or install in the active environment "
                         "as described in docs/dependencies.md.\n" + output.stderr.strip())
    return json.loads(output.stdout)


def verify_child_stack(python, env, selected):
    actual = read_child_stack(python, env)
    if actual != selected:
        raise ValueError("The managed environment uses a different torch/torchaudio or Triton "
                         "installation. Choose a new --venv directory from the selected Python "
                         "or use the manual install in docs/dependencies.md.")
    return {name: version for name, (version, _) in actual.items()}


def ffmpeg_works(executable, env):
    try:
        result = subprocess.run([str(executable), "-version"], env=env,
                                capture_output=True, text=True, timeout=15, check=False)
        return result.returncode == 0 and result.stdout.startswith("ffmpeg version")
    except (OSError, subprocess.TimeoutExpired):
        return False


def ensure_ffmpeg(python, destination, env):
    executable = shutil.which("ffmpeg", path=env["PATH"])
    if executable and ffmpeg_works(executable, env):
        return {"status": "PASS", "source": "existing", "executable": executable}
    subprocess.run([str(python), "-m", "pip", "install", "imageio-ffmpeg>=0.6.0"],
                   env=env, check=True)
    # Select the bundled binary directly. An environment override could
    # point back at the broken system ffmpeg.
    code = ("import importlib.util,json,pathlib; "
            "root=pathlib.Path(importlib.util.find_spec('imageio_ffmpeg').origin).parent; "
            "print(json.dumps([str(p) for p in (root/'binaries').glob('ffmpeg-linux-x86_64-*') "
            "if p.is_file()]))")
    candidates = json.loads(subprocess.check_output([str(python), "-c", code], env=env, text=True))
    if len(candidates) != 1 or not ffmpeg_works(candidates[0], env):
        raise RuntimeError("The bundled FFmpeg could not run; install a working system FFmpeg")
    link = destination / "bin" / "ffmpeg"
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != Path(candidates[0]).resolve():
            raise ValueError("Refusing to replace an existing venv/bin/ffmpeg; choose a new --venv")
    else:
        link.symlink_to(candidates[0])
    if not ffmpeg_works(link, env):
        raise RuntimeError("FFmpeg failed after installation")
    return {"status": "PASS", "source": "imageio-ffmpeg", "executable": str(link)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv")
    parser.add_argument("--allow-existing-conflicts", action="store_true")
    parser.add_argument("--skip-cuda-check", action="store_true")
    args = parser.parse_args(argv)
    if not (3, 10) <= sys.version_info[:2] <= (3, 12) or platform.system() != "Linux":
        raise ValueError("Use Python 3.10–3.12 on Linux with a compatible torch/torchaudio pair")
    selected = protected_stack()
    destination, python = prepare_venv(args.venv)
    env = dict(os.environ, PATH=str(destination / "bin") + os.pathsep + os.environ.get("PATH", ""),
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    verify_child_stack(python, env, selected)
    # A strict editable puts this checkout on sys.path ahead of inherited SDK copies.
    subprocess.run([str(python), "-m", "pip", "install", "--config-settings", "editable_mode=strict",
                    "-e", str(ROOT)], env=env, check=True)
    command = [str(python), str(ROOT / "scripts/install_dependencies.py"), "--profile", "hf", "--install"]
    if args.allow_existing_conflicts:
        command.append("--allow-existing-conflicts")
    subprocess.run(command, env=env, check=True)
    ffmpeg = ensure_ffmpeg(python, destination, env)
    check = ("import sys,torch,torchaudio,transformers,qwen_audio_jev; from pathlib import Path; "
             "from qwen_audio_jev.hf import JevForAudioDecision; "
             "from transformers.utils.versions import require_version; require_version('transformers>=5.3.0'); "
             "assert Path(qwen_audio_jev.__file__).samefile(sys.argv[1]), 'Another Jev checkout was imported'")
    if not args.skip_cuda_check:
        check += "; assert torch.cuda.is_available(), 'CUDA unavailable'"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([str(python), "-c", check, str(ROOT / "src/qwen_audio_jev/__init__.py")],
                   env=env, check=True)
    preserved = verify_child_stack(python, env, selected)
    report = {"status": "FRONTEND_READY" if args.skip_cuda_check else "HF_GPU_READY", "backend": "huggingface",
              "venv": str(destination), "preserved_packages": preserved, "ffmpeg": ffmpeg,
              "model_loaded": False, "worker_started": False}
    (destination / "jev-hf-setup-result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
