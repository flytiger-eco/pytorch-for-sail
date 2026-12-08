"""Validate CI adaptation and source artifact transfer without PPU, Docker, or network access."""

import ast
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tokenize
import unittest


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".ci/ppu"
COMMIT = "a" * 40


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def executable(path, content):
    put(path, "#!/usr/bin/env bash\nset -eu\n" + content)
    path.chmod(0o755)
    return path


class SourceArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.deploy = Path(self.temp.name)
        self.ci = self.deploy / ".ci/ppu"
        self.ci.mkdir(parents=True)
        shutil.copy(CI / "test_source_env.sh", self.ci)
        put(self.ci / "fixture.py", "# Test script placeholder\n")
        put(self.deploy / "scripts/setup.sh", "# Deployment repository marker\n")
        self.wheels = self.ci / "wheelhouse"
        self.wheels.mkdir()
        put(self.wheels / "ppu-source-commit", COMMIT + "\n")
        self.archive = self.wheels / "ppu-test-source.tar.gz"
        with tarfile.open(self.archive, "w:gz") as archive:
            for name in ("test/run_test.py", ".ci/docker/requirements-ci.txt"):
                data = b"# fixture\n"
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        put(self.wheels / "ppu-test-source.sha256", f"{digest}  {self.archive.name}\n")
        self.env = os.environ.copy()
        # Use a compatible fallback when GNU sha256sum is absent on macOS; production uses GNU tools.
        if not shutil.which("sha256sum"):
            executable(self.deploy / "bin/sha256sum", 'exec shasum -a 256 "$@"\n')
            self.env["PATH"] = str(self.deploy / "bin") + os.pathsep + self.env["PATH"]
        for name in ("WHEEL_DIR", "PPU_UPSTREAM_COMMIT"):
            self.env.pop(name, None)

    def source(self):
        return subprocess.run(
            ["bash", "-c", 'source "$1"; printf "READY:%s:%s:%s\\n" "$PWD" "$WHEEL_DIR" "$PPU_UPSTREAM_COMMIT"',
             "bash", str(self.ci / "test_source_env.sh")],
            env=self.env, capture_output=True, text=True,
        )

    def test_unpack_and_preserve_wheel_location(self):
        result = self.source()
        self.assertEqual(result.returncode, 0, result.stderr)
        source = self.deploy / "pytorch"
        self.assertIn(f"READY:{source}:{self.wheels}:{COMMIT}", result.stdout)
        self.assertTrue((source / "test/run_test.py").is_file())
        self.assertTrue((source / ".ci/ppu/fixture.py").is_file())
        self.assertFalse((source / ".ci/ppu/wheelhouse").exists())
        self.assertEqual(self.source().returncode, 0)

    def test_reject_invalid_commit(self):
        put(self.wheels / "ppu-source-commit", "v2.14.1\n")
        self.assertNotEqual(self.source().returncode, 0)
        self.assertFalse((self.deploy / "pytorch").exists())

    def test_reject_corrupt_archive(self):
        with self.archive.open("ab") as stream:
            stream.write(b"corrupt")
        self.assertNotEqual(self.source().returncode, 0)
        self.assertFalse((self.deploy / "pytorch").exists())

    def test_reject_missing_archive(self):
        self.archive.unlink()
        self.assertNotEqual(self.source().returncode, 0)

    def test_preserve_existing_source_tree(self):
        original = put(self.deploy / "pytorch/user.txt", "must survive\n")
        result = self.source()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(original.read_text(), "must survive\n")

    def test_reject_other_build_source(self):
        put(self.deploy / "pytorch/.ppu-test-source-commit", "b" * 40)
        self.assertNotEqual(self.source().returncode, 0)


class BuildAdapterTests(unittest.TestCase):
    def setUp(self):
        # Replace clone, download, install, and build commands with temporary tools; never access the network or PPU.
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.deploy = Path(self.temp.name)
        self.ci = self.deploy / ".ci/ppu"
        self.ci.mkdir(parents=True)
        shutil.copy(CI / "build_wheel.sh", self.ci)
        put(self.ci / "sdk_env.sh", "export CUDA_HOME=/fixture/stale\n")
        put(self.ci / "ccache_env.sh", "export PPU_CCACHE_ENABLED=0\n")
        for number in range(1, 5):
            put(self.deploy / f"patches/{number:04d}-fixture.patch", "# fixture\n")
        self.sdk = self.deploy / "sdk"
        self.sdk.mkdir()
        executable(self.sdk / "PPU_SDK/CUDA_SDK/bin/nvcc", ":\n")
        self.nccl_archive = self.deploy / "nccl-fixture.tar.gz"
        self.make_nccl_archive()
        # Replace any envsetup bundled in the image with the requested version.
        put(self.sdk / "pccl/envsetup.sh", "exit 99\n")
        self.calls = self.deploy / "calls.log"
        bin_dir = self.deploy / "bin"
        executable(bin_dir / "git", '''
printf 'git %s\\n' "$*" >> "$CALL_LOG"
repo="$PWD"
if [[ "$1" == "-C" ]]; then repo="$2"; shift 2; fi
case "$1" in
    clone)
        exit_code="${MOCK_CLONE_EXIT:-0}"
        [[ "$exit_code" == "0" ]] || exit "$exit_code"
        source_dir="${!#}"
        if [[ -e "$source_dir" || -L "$source_dir" ]]; then
            [[ -d "$source_dir" && -z "$(ls -A "$source_dir")" ]] || exit 128
        fi
        mkdir -p "$source_dir/test" "$source_dir/.ci/docker" "$source_dir/.git" "$source_dir/third_party"
        printf '# fixture\\n' > "$source_dir/test/run_test.py"
        printf '# fixture\\n' > "$source_dir/.ci/docker/requirements-ci.txt"
        printf '# fixture\\n' > "$source_dir/pyproject.toml"
        ;;
    rev-parse)
        if [[ "$repo" == "third_party/cudafy-for-sail" ]]; then
            printf '%s\\n' "${MOCK_CUDAFY_COMMIT:-9d19a24573b8f0405fcd28770f7dee7d53901aac}"
        else
            printf '%s\\n' "$MOCK_UPSTREAM_COMMIT"
        fi
        ;;
    checkout|apply|submodule|show) : ;;
    *) exit 97 ;;
esac
''')
        executable(bin_dir / "apt-get", 'printf "apt-get %s\\n" "$*" >> "$CALL_LOG"\n')
        executable(bin_dir / "nproc", "echo 8\n")
        executable(bin_dir / "cmake", "echo cmake-fixture\n")
        executable(bin_dir / "wget", '''
printf 'wget %s\\n' "$*" >> "$CALL_LOG"
[[ "$*" == *"NCCL/v2.2.3/nccl-2.27.3-v13_ubuntu2404_sdk-v2.2.3.tar.gz"* ]]
while [[ "$1" != "-O" ]]; do shift; done
cp "$MOCK_NCCL_ARCHIVE" "$2"
''')
        executable(bin_dir / "python3", '''
printf 'python3 %s\\n' "$*" >> "$CALL_LOG"
case "$*" in
    '-m pip list') echo 'numpy 2.1.0' ;;
    '-m pip check') exit "${MOCK_PIP_CHECK_EXIT:-0}" ;;
    '-m tools.cudafy_compat --inplace')
        echo 'cudafy-fixture'
        [[ "${TORCH_COMPAT_DERIVED_DIR+set}" != "set" ]]
        printf '# converted\\n' >> test/run_test.py
        exit "${MOCK_CUDAFY_EXIT:-0}"
        ;;
    '-m pip wheel '*)
        [[ "$USE_PPU:$USE_CUDA:$USE_SAIL:$USE_PCCL" == "1:1:0:0" ]]
        [[ "$USE_NCCL:$USE_SYSTEM_NCCL:$BUILD_TEST" == "1:1:1" ]]
        [[ "$USE_FLASH_ATTENTION:$USE_FLEX_FLASH_ATTENTION:$USE_ELEMENTWISE_OPT" == "1:0:0" ]]
        [[ "$PYTORCH_BUILD_VERSION:$PYTORCH_BUILD_NUMBER" == "2.14.1:0" ]]
        [[ "$TORCH_COMPAT_INPLACE" == "1" ]]
        [[ "$CUDA_HOME" == "$SDK_INSTALL_DIR/PPU_SDK/CUDA_SDK" ]]
        [[ "$CUDA_PATH:$CUDA_TOOLKIT_ROOT_DIR" == "$CUDA_HOME:$CUDA_HOME" ]]
        [[ "$CUDACXX" == "$CUDA_HOME/bin/nvcc" ]]
        [[ "$NCCL_HOME" == "$SDK_INSTALL_DIR/pccl/nccl_wrapper" ]]
        [[ "$NCCL_INCLUDE_DIR:$NCCL_LIB_DIR" == "$NCCL_HOME/include:$NCCL_HOME/lib" ]]
        [[ "$LD_LIBRARY_PATH" == "$NCCL_LIB_DIR"* ]]
        [[ "$TORCH_CUDA_ARCH_LIST" == "$MOCK_EXPECTED_ARCH" ]]
        [[ "$*" == *'. -v --no-build-isolation --no-deps --no-cache-dir --wheel-dir dist'* ]]
        echo 'compiler-fixture'
        [[ "${MOCK_WHEEL_EXIT:-0}" == "0" ]] || exit "$MOCK_WHEEL_EXIT"
        mkdir -p dist
        touch dist/torch-2.14.1-cp312-cp312-linux_x86_64.whl
        ;;
esac
''')
        if not shutil.which("sha256sum"):
            executable(bin_dir / "sha256sum", 'exec shasum -a 256 "$@"\n')
        self.env = os.environ.copy()
        self.env.update(
            REPO_DIR=str(self.deploy), SDK_INSTALL_DIR=str(self.sdk),
            PATH=str(bin_dir) + os.pathsep + self.env["PATH"], TMPDIR=str(self.deploy),
            CALL_LOG=str(self.calls), MOCK_UPSTREAM_COMMIT=COMMIT,
            MOCK_NCCL_ARCHIVE=str(self.nccl_archive), MOCK_EXPECTED_ARCH="8.0a;8.9",
            MAX_JOBS="128", PPU_MEM_PER_JOB_GB="4", TORCH_COMPAT_DERIVED_DIR="/fixture/stale",
        )
        for name in ("NCCL_URL", "TORCH_CUDA_ARCH_LIST", "USE_FLASH_ATTENTION",
                     "USE_FLEX_FLASH_ATTENTION", "USE_ELEMENTWISE_OPT"):
            self.env.pop(name, None)

    def make_nccl_archive(self, include_library=True):
        files = {
            "pccl/envsetup.sh": b"export NCCL_HOME=/fixture/stale\n",
            "pccl/release.yaml": b"version: 2.2.3\n",
            "pccl/nccl_wrapper/include/nccl.h": b"// fixture\n",
        }
        if include_library:
            files["pccl/nccl_wrapper/lib/libnccl.so"] = b"fixture\n"
        with tarfile.open(self.nccl_archive, "w:gz") as archive:
            for name, data in files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))

    def build(self):
        return subprocess.run(["bash", str(self.ci / "build_wheel.sh")],
                              env=self.env, text=True, capture_output=True)

    def assert_no_wheel(self):
        self.assertFalse(list((self.deploy / "dist").glob("torch-*.whl")))
        self.assertFalse(list((self.deploy / "dist").glob(".built_*")))

    def test_build_entry_and_artifact_layout_with_mock_toolchain(self):
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        artifacts = self.deploy / "dist"
        self.assertEqual(len(list(artifacts.glob("torch-*.whl"))), 1)
        self.assertEqual((artifacts / "ppu-source-commit").read_text().strip(), COMMIT)
        with tarfile.open(artifacts / "ppu-test-source.tar.gz") as archive:
            names = archive.getnames()
            self.assertEqual(archive.extractfile("./test/run_test.py").read(), b"# fixture\n")
        self.assertIn("./test/run_test.py", names)
        self.assertIn("./.ci/docker/requirements-ci.txt", names)
        self.assertFalse(any(name.startswith("./third_party") or name.startswith("./dist") for name in names))
        self.assertTrue((artifacts / "ppu-test-source.sha256").is_file())
        log = (artifacts / "compile.log").read_text()
        self.assertIn("cudafy-fixture", log)
        self.assertIn("compiler-fixture", log)
        calls = self.calls.read_text().splitlines()
        self.assertIn("git clone --depth 1 --single-branch -b v2.14.1 https://github.com/t-head/pytorch-for-sail.git " + str(self.deploy / "pytorch"), calls)
        stages = [
            "git -C " + str(self.deploy / "pytorch") + " checkout --detach HEAD",
            "git apply --index " + str(self.deploy / "patches/0001-fixture.patch"),
            "git submodule update --init third_party/cudafy-for-sail",
            "git -C third_party/cudafy-for-sail rev-parse HEAD",
            "git apply --index " + " ".join(str(self.deploy / f"patches/{n:04d}-fixture.patch") for n in range(2, 5)),
            "git submodule sync --recursive",
            "git submodule update --init --recursive --jobs 8",
            "python3 -m pip install numpy==2.1.0",
            "python3 -m pip install --ignore-installed packaging>=24.2 typing-extensions>=4.15,<5",
            "python3 -m pip install intel-openmp==2021.1.1 tbb==2021.1.1",
            "python3 -m pip check",
            "python3 -m tools.cudafy_compat --inplace",
            "python3 -m pip wheel . -v --no-build-isolation --no-deps --no-cache-dir --wheel-dir dist",
        ]
        positions = [calls.index(stage) for stage in stages]
        self.assertEqual(positions, sorted(positions))

    def test_reject_wrong_cudafy_revision(self):
        self.env["MOCK_CUDAFY_COMMIT"] = "b" * 40
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cudafy revision mismatch", result.stderr)
        self.assertNotIn("apt-get", self.calls.read_text())
        self.assert_no_wheel()

    def test_pip_check_failure_stops_build(self):
        self.env["MOCK_PIP_CHECK_EXIT"] = "41"
        self.assertEqual(self.build().returncode, 41)
        self.assertFalse(any(line.startswith("wget ") for line in self.calls.read_text().splitlines()))
        self.assert_no_wheel()

    def test_cudafy_failure_is_not_hidden_by_tee(self):
        self.env["MOCK_CUDAFY_EXIT"] = "42"
        self.assertEqual(self.build().returncode, 42)
        self.assertNotIn("pip wheel", self.calls.read_text())
        self.assertIn("cudafy-fixture", (self.deploy / "dist/compile.log").read_text())
        self.assert_no_wheel()

    def test_wheel_failure_is_not_hidden_by_tee(self):
        self.env["MOCK_WHEEL_EXIT"] = "43"
        self.assertEqual(self.build().returncode, 43)
        self.assertIn("compiler-fixture", (self.deploy / "dist/compile.log").read_text())
        self.assert_no_wheel()

    def test_reject_missing_nccl_wrapper_library(self):
        self.make_nccl_archive(include_library=False)
        self.assertNotEqual(self.build().returncode, 0)
        self.assertNotIn("cudafy_compat", self.calls.read_text())
        self.assert_no_wheel()

    def test_preserve_existing_non_git_source(self):
        original = put(self.deploy / "pytorch/user.txt", "must survive\n")
        self.assertEqual(self.build().returncode, 128)
        self.assertEqual(original.read_text(), "must survive\n")
        self.assertNotIn("checkout", self.calls.read_text())
        self.assert_no_wheel()

    def test_preserve_existing_git_source(self):
        (self.deploy / "pytorch/.git").mkdir(parents=True)
        original = put(self.deploy / "pytorch/user.txt", "must survive\n")
        self.assertEqual(self.build().returncode, 128)
        self.assertEqual(original.read_text(), "must survive\n")
        self.assertNotIn("checkout", self.calls.read_text())
        self.assert_no_wheel()

    def test_clone_failure_stops_before_patching(self):
        self.env["MOCK_CLONE_EXIT"] = "44"
        self.assertEqual(self.build().returncode, 44)
        self.assertNotIn("checkout", self.calls.read_text())
        self.assertNotIn("apply", self.calls.read_text())
        self.assertFalse((self.deploy / "pytorch").exists())
        self.assert_no_wheel()

    def test_single_board_arch_override(self):
        self.env.update(TORCH_CUDA_ARCH_LIST="8.0a", MOCK_EXPECTED_ARCH="8.0a")
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class ConfigurationTests(unittest.TestCase):
    def test_workflow_text_is_english(self):
        han = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
        workflows = ROOT / ".github/workflows"
        for path in sorted(set(workflows.glob("*.yml")) | set(workflows.glob("*.yaml"))):
            with self.subTest(workflow=path.name):
                for number, line in enumerate(path.read_text().splitlines(), 1):
                    self.assertIsNone(han.search(line), f"{path}:{number}")

    def test_comments_and_docstrings_are_english(self):
        han = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
        scripts = list(CI.glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
        for script in scripts:
            with self.subTest(script=script.name):
                text = script.read_text()
                for token in tokenize.generate_tokens(io.StringIO(text).readline):
                    if token.type == tokenize.COMMENT:
                        self.assertIsNone(han.search(token.string), f"{script}:{token.start[0]}")
                for node in ast.walk(ast.parse(text)):
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.assertIsNone(han.search(ast.get_docstring(node) or ""), str(script))
        configs = (list(CI.glob("*.sh")) + list((ROOT / "scripts").glob("*.sh"))
                   + list((ROOT / ".github/workflows").glob("*.yml"))
                   + list((ROOT / "docker").glob("Dockerfile*")))
        for config in configs:
            with self.subTest(config=config.name):
                for number, line in enumerate(config.read_text().splitlines(), 1):
                    if line.lstrip().startswith("#"):
                        self.assertIsNone(han.search(line), f"{config}:{number}")

    def test_shell_and_python_syntax(self):
        for script in CI.glob("*.sh"):
            with self.subTest(script=script.name):
                result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
        for script in CI.glob("*.py"):
            with self.subTest(script=script.name):
                compile(script.read_text(), str(script), "exec")

    def test_all_test_entries_prepare_sources(self):
        for name in ("smoke_test", "accuracy_test", "distributed_test", "perf_test", "base_api", "full_ut_test", "model_perf_test"):
            with self.subTest(name=name):
                self.assertIn('/test_source_env.sh"', (CI / f"{name}.sh").read_text())

    def test_workflows_and_local_dependencies(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("工作流结构验证需要 PyYAML")
        workflows = list((ROOT / ".github/workflows").glob("*.yml"))
        self.assertEqual(len(workflows), 17)
        for path in workflows:
            with self.subTest(workflow=path.name):
                data = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
                self.assertIn("on", data)
                self.assertIn("jobs", data)
                for job in data["jobs"].values():
                    use = job.get("uses", "")
                    if use.startswith("./"):
                        self.assertTrue((ROOT / use[2:]).is_file(), use)
                    for step in job.get("steps", []):
                        run = re.sub(r"\$\{\{.*?\}\}", "VALUE", step.get("run", ""), flags=re.S)
                        result = subprocess.run(["bash", "-n"], input=run, text=True, capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                if "TRITON_VERSION" in data.get("env", {}):
                    self.assertEqual(data["env"]["TRITON_VERSION"], "3.8.0")
        for name in ("ppu_ci_810.yml", "ppu_ci_890.yml", "ppu_refresh_cache.yml"):
            data = yaml.load((ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader)
            for event in ("pull_request", "push"):
                if event not in data["on"]:
                    continue
                self.assertIn("v2.14.1", data["on"][event]["branches"])
                self.assertTrue({"patches/**", "scripts/**", "docker/**"} <= set(data["on"][event]["paths"]))
        reusable = yaml.load((ROOT / ".github/workflows/_ppu_build.yml").read_text(), Loader=yaml.BaseLoader)
        upload = next(step for step in reusable["jobs"]["build"]["steps"] if step.get("uses") == "actions/upload-artifact@v4")
        for name in ("ppu-test-source.tar.gz", "ppu-test-source.sha256", "ppu-source-commit"):
            self.assertIn("dist/" + name, upload["with"]["path"])

    def test_build_workflow_matches_2141_recipe(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("工作流结构验证需要 PyYAML")
        data = yaml.load((ROOT / ".github/workflows/_ppu_build.yml").read_text(), Loader=yaml.BaseLoader)
        inputs = data["on"]["workflow_call"]["inputs"]
        self.assertEqual(inputs["max-jobs"]["default"], "128")
        self.assertIn("NCCL/v2.2.3/nccl-2.27.3-v13_ubuntu2404_sdk-v2.2.3.tar.gz", inputs["nccl-url"]["default"])
        job = data["jobs"]["build"]
        self.assertEqual(job["env"]["NCCL_URL"], "${{ inputs.nccl-url }}")
        self.assertIn("inputs.cuda-arch-list", job["env"]["TORCH_CUDA_ARCH_LIST"])
        steps = job["steps"]
        checkouts = [step for step in steps if step.get("uses") == "actions/checkout@v4"]
        self.assertEqual(len(checkouts), 3)
        self.assertTrue(all(step["with"]["submodules"] == "false" for step in checkouts))
        self.assertTrue(all("compat" in step["name"] for step in checkouts))
        start = next(step for step in steps if step.get("id") == "container")
        self.assertIn("-e NCCL_URL", start["run"])
        self.assertFalse(any("bash .ci/ppu/nccl_env.sh" in step.get("run", "") for step in steps))
        cache = next(step for step in steps if step.get("id") == "cache-meta")
        self.assertIn('"${NCCL_URL}"', cache["run"])
        logs = next(step for step in steps if step["name"] == "Upload build logs")
        self.assertIn("always()", logs["if"])
        self.assertIn("dist/compile.log", logs["with"]["path"])
        self.assertEqual(logs["with"]["if-no-files-found"], "ignore")

    def test_skip_expressions_unchanged_from_v213(self):
        available = subprocess.run(["git", "rev-parse", "--verify", "v213"], cwd=ROOT, capture_output=True)
        if available.returncode:
            self.skipTest("本地没有 v213 参考分支")
        for name in ("smoke_test", "accuracy_test", "distributed_test", "perf_test"):
            path = f".ci/ppu/{name}.sh"
            original = subprocess.check_output(["git", "show", f"v213:{path}"], cwd=ROOT, text=True)
            pattern = r'K_SKIP_CASES="(.*?)"'
            self.assertEqual(re.search(pattern, original, re.S).group(1), re.search(pattern, (ROOT / path).read_text(), re.S).group(1))


if __name__ == "__main__":
    unittest.main()
