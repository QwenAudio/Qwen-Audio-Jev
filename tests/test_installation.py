"""Verify the HF installer preserves existing packages and environments."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import venv
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"jev_test_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DEPENDENCIES = load_script("install_dependencies")
SETUP = load_script("setup_hf")


class GpuAllocationExamples(unittest.TestCase):
    def test_commands_preserve_gpu_visibility(self):
        root = SCRIPTS.parent
        for folder in ("benchmark", "docs", "examples", "finetune"):
            for path in (root / folder).rglob("*.md"):
                with self.subTest(path=str(path.relative_to(root))):
                    text = path.read_text(encoding="utf-8")
                    for block in re.findall(r"^```(?:bash|sh)\n(.*?)^```", text, re.M | re.S):
                        self.assertNotRegex(block, r"(?m)^\s*(?:export\s+)?CUDA_VISIBLE_DEVICES=")

    def test_esc10_checks_visible_devices_without_selecting_one(self):
        path = SCRIPTS.parent / "finetune" / "esc10.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
        self.assertNotIn('os.environ.setdefault("CUDA_VISIBLE_DEVICES"', code)
        self.assertIn("torch.cuda.device_count() != 1", code)


class DependencyInstallTests(unittest.TestCase):
    def test_plan_has_no_package_manager_side_effect(self):
        with patch.object(DEPENDENCIES.subprocess, "run") as run:
            plan = DEPENDENCIES.install("interface")
        self.assertFalse(plan["installed"])
        run.assert_not_called()

    @patch.object(DEPENDENCIES.sys, "version_info", (3, 12, 0))
    def test_hf_refuses_missing_torch_before_pip(self):
        with patch.object(DEPENDENCIES.metadata, "version", side_effect=DEPENDENCIES.metadata.PackageNotFoundError), \
                patch.object(DEPENDENCIES.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "matching torch and torchaudio"):
                DEPENDENCIES.install("hf", execute=True)
        run.assert_not_called()

    @patch.object(DEPENDENCIES.sys, "version_info", (3, 12, 0))
    def test_hf_refuses_mismatched_binary_releases(self):
        with patch.object(DEPENDENCIES.metadata, "version", side_effect=["2.7.1+cu128", "2.6.0+cu126"]), \
                patch.object(DEPENDENCIES.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "releases differ"):
                DEPENDENCIES.install("hf", execute=True)
        run.assert_not_called()

    @patch.object(DEPENDENCIES.sys, "version_info", (3, 12, 0))
    def test_hf_pins_existing_binaries_and_preserves_them(self):
        installed = {"torch": "2.7.1+cu128", "torchaudio": "2.7.1+cu128"}
        constraints = []

        def version(name):
            if name not in installed:
                raise DEPENDENCIES.metadata.PackageNotFoundError(name)
            return installed[name]

        def package_manager(command, **kwargs):
            if "install" in command:
                path = Path(command[command.index("--constraint") + 1])
                constraints.append(path.read_text())
                self.assertNotIn("--upgrade", command)
                self.assertFalse(any(arg.startswith("kernels") for arg in command))
            return subprocess.CompletedProcess(command, 0)

        with patch.object(DEPENDENCIES.metadata, "version", side_effect=version), \
                patch.object(DEPENDENCIES.subprocess, "run", side_effect=package_manager):
            plan = DEPENDENCIES.install("hf", execute=True)
        self.assertTrue(plan["installed"])
        self.assertEqual(constraints, ["torch==2.7.1+cu128\ntorchaudio==2.7.1+cu128\n"])

    @patch.object(DEPENDENCIES.sys, "version_info", (3, 12, 0))
    def test_hf_resolves_preinstalled_kernels_with_transformers(self):
        binaries = {"torch": "2.11.0+cu130", "torchaudio": "2.11.0+cu130"}
        with patch.object(DEPENDENCIES, "torch_constraints", return_value=binaries), \
                patch.object(DEPENDENCIES.metadata, "version", side_effect={"kernels": "0.16.1", "transformers": "5.3.0"}.__getitem__), \
                patch.object(DEPENDENCIES.subprocess, "run") as run:
            plan = DEPENDENCIES.install("hf", execute=True)

        command = run.call_args_list[0].args[0]
        self.assertIn("kernels<0.15", command)
        self.assertIn(str(DEPENDENCIES.PROFILES["hf"]), command)
        self.assertEqual(plan["optional_requirements"], ["kernels<0.15"])

    @patch.object(DEPENDENCIES.sys, "version_info", (3, 12, 0))
    def test_modern_transformers_keeps_existing_kernels(self):
        versions = {"kernels": "0.16.1", "transformers": "5.27.1"}
        with patch.object(DEPENDENCIES, "torch_constraints", return_value={}), \
                patch.object(DEPENDENCIES.metadata, "version", side_effect=versions.__getitem__):
            self.assertNotIn("optional_requirements", DEPENDENCIES.install("hf"))

    def test_existing_triton_is_also_constrained(self):
        versions = {"torch": "2.7.1", "torchaudio": "2.7.1", "triton": "3.3.1"}
        with patch.object(DEPENDENCIES.metadata, "version", side_effect=versions.__getitem__):
            self.assertEqual(DEPENDENCIES.torch_constraints(), versions)

    def test_failed_pip_is_reported(self):
        with patch.object(DEPENDENCIES.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["pip"])):
            with redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(DEPENDENCIES.main(["--profile", "interface", "--install"]), 2)
        self.assertIn("Dependency setup failed", errors.getvalue())

    def test_existing_conflicts_remain_explicit_in_report(self):
        with patch.object(DEPENDENCIES, 'pip_conflicts', side_effect=[['vendor mismatch'], ['vendor mismatch']]), \
                patch.object(DEPENDENCIES.subprocess, 'run'):
            report = DEPENDENCIES.install('interface', execute=True, allow_existing_conflicts=True)
        self.assertEqual(report['pip_check_status'], 'PREEXISTING_CONFLICTS')
        self.assertEqual(report['remaining_conflicts'], ['vendor mismatch'])

    def test_existing_conflict_opt_in_does_not_allow_new_conflicts(self):
        with patch.object(DEPENDENCIES, 'pip_conflicts', side_effect=[['vendor mismatch'], ['vendor mismatch', 'new conflict']]), \
                patch.object(DEPENDENCIES.subprocess, 'run'):
            with self.assertRaisesRegex(RuntimeError, 'New dependency conflicts: new conflict'):
                DEPENDENCIES.install('interface', execute=True, allow_existing_conflicts=True)


class EnvironmentSetupTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "The managed setup targets Linux")
    def test_nested_venv_inherits_selected_packages_after_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "parent"
            child = Path(directory) / "child"
            venv.EnvBuilder(symlinks=True).create(parent)
            caller = str(parent / "bin/python")
            site_dir = subprocess.check_output(
                [caller, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
            ).strip()
            marker = Path(site_dir) / "jev_parent_venv_probe.py"
            marker.write_text("SELECTED = 42\n")
            create = ["-c", "import sys,setup_hf; setup_hf.prepare_venv(sys.argv[1])", str(child)]
            subprocess.run([caller, *create], cwd=SCRIPTS, check=True)
            child_python = str(child / "bin/python")
            for interpreter in (caller, child_python):
                subprocess.run([interpreter, *create], cwd=SCRIPTS, check=True)
            source = subprocess.check_output(
                [child_python, "-I", "-c", "import jev_parent_venv_probe as m; print(m.__file__)"],
                text=True,
            ).strip()
            self.assertEqual(Path(source), marker)

    def test_rejects_different_binary_origin_before_pip(self):
        identity = {"torch": ["2.10", "/parent/site/torch/__init__.py"]}
        other = {"torch": ["2.10", "/system/site/torch/__init__.py"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(SETUP, "protected_stack", return_value=identity), \
                    patch.object(SETUP, "read_child_stack", return_value=other), \
                    patch.object(SETUP.platform, "system", return_value="Linux"), \
                    patch.object(SETUP.sys, "version_info", (3, 12)), \
                    patch.object(SETUP, "prepare_venv", return_value=(root, root / "bin/python")), \
                    patch.object(SETUP.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "different.*torch"):
                    SETUP.main(["--venv", str(root)])
                run.assert_not_called()
            self.assertFalse((root / "jev-hf-setup-result.json").exists())

    def test_existing_unowned_directory_is_not_modified(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / 'valuable.txt'
            existing.write_text('keep me')
            with self.assertRaisesRegex(ValueError, 'not owned'):
                SETUP.prepare_venv(directory)
            self.assertEqual(existing.read_text(), 'keep me')
            self.assertEqual(list(Path(directory).iterdir()), [existing])

    def test_owned_environment_is_reused_without_recreating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '.jev-environment.json').write_text(json.dumps({'owner': SETUP.OWNER}))
            (root / 'bin').mkdir()
            (root / 'bin/python').write_bytes(b'fixture executable')
            with patch.object(SETUP.venv, 'EnvBuilder') as builder:
                destination, python = SETUP.prepare_venv(root)
            builder.assert_not_called()
            self.assertEqual(destination, root)
            self.assertEqual(python.read_bytes(), b'fixture executable')

    def test_working_ffmpeg_does_not_install_a_replacement(self):
        with patch.object(SETUP.shutil, 'which', return_value='/example/bin/ffmpeg'), \
                patch.object(SETUP, 'ffmpeg_works', return_value=True), \
                patch.object(SETUP.subprocess, 'run') as run:
            result = SETUP.ensure_ffmpeg(Path('/example/python'), Path('/example/venv'), {'PATH': '/bin'})
        run.assert_not_called()
        self.assertEqual(result['source'], 'existing')

    def test_broken_system_ffmpeg_gets_an_isolated_bundled_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bin').mkdir()
            binary = root / 'bundled-ffmpeg'
            binary.write_bytes(b'fixture executable')
            with patch.object(SETUP.shutil, 'which', return_value='/example/broken/ffmpeg'), \
                    patch.object(SETUP, 'ffmpeg_works', side_effect=[False, True, True]), \
                    patch.object(SETUP.subprocess, 'run') as run, \
                    patch.object(SETUP.subprocess, 'check_output', return_value=json.dumps([str(binary)])):
                result = SETUP.ensure_ffmpeg(root / 'bin/python', root, {'PATH': '/bin'})
            self.assertIn('imageio-ffmpeg>=0.6.0', run.call_args.args[0])
            self.assertEqual((root / 'bin/ffmpeg').resolve(), binary.resolve())
            self.assertEqual(result['status'], 'PASS')

    def test_frontend_only_setup_never_reports_gpu_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = {name: ['fixture', '/' + name] for name in ('torch', 'torchaudio')}
            with patch.object(SETUP, 'protected_stack', return_value=selected), \
                    patch.object(SETUP, 'read_child_stack', return_value=selected), \
                    patch.object(SETUP.sys, 'version_info', (3, 12, 3)), \
                    patch.object(SETUP.platform, 'system', return_value='Linux'), \
                    patch.object(SETUP, 'prepare_venv', return_value=(root, root / 'bin/python')), \
                    patch.object(SETUP, 'ensure_ffmpeg', return_value={'status': 'PASS'}), \
                    patch.object(SETUP.subprocess, 'run') as run, redirect_stdout(io.StringIO()):
                SETUP.main(['--venv', str(root), '--skip-cuda-check'])
            result = json.loads((root / 'jev-hf-setup-result.json').read_text())
            self.assertEqual(result['status'], 'FRONTEND_READY')
            self.assertFalse(result['model_loaded'])
            probe = next(call for call in run.call_args_list if '-c' in call.args[0])
            self.assertEqual(probe.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertNotIn('cuda.is_available()', probe.args[0][2])
            self.assertIn('samefile', probe.args[0][2])
            self.assertNotEqual(probe.kwargs['env'].get('PYTHONPATH'), str(SETUP.ROOT / 'src'))



if __name__ == "__main__":
    unittest.main()
