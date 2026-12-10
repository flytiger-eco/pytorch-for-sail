import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


class TestPPUElementwiseLauncher(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.cmake = shutil.which("cmake")
        if cls.cmake is None or os.name != "posix":
            raise unittest.SkipTest("Requires CMake and POSIX executable fixtures")
        version = subprocess.check_output([cls.cmake, "--version"], text=True)
        match = re.search(r"cmake version (\d+)\.(\d+)", version)
        if match is None or tuple(map(int, match.groups())) < (3, 27):
            raise unittest.SkipTest("Requires CMake 3.27 or newer")
        cls.source = Path(__file__).resolve().parents[2]
        cls.launcher = cls.source / "cmake" / "ppu_elementwise.cmake"

    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory(prefix="ppu_launcher_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.log = self.root / "events.jsonl"
        self.env = os.environ.copy()
        for name in ("CCACHE_PREFIX", "CCACHE_EXTRAFILES", "PPU_ELEMENTWISE_CACHE_MISS"):
            self.env.pop(name, None)
        self.env["TMPDIR"] = str(self.root)
        self.env["PPU_TEST_EVENTS"] = str(self.log)
        fixture = f"#!{sys.executable}\n" + r'''
import json
import os
from pathlib import Path
import sys

name = Path(sys.argv[0]).name
args = sys.argv[1:]
keys = ("CCACHE_PREFIX", "CCACHE_DEPEND", "CCACHE_EXTRAFILES")
with open(os.environ["PPU_TEST_EVENTS"], "a") as log:
    log.write(json.dumps({"name": name, "args": args,
                          "env": {key: os.environ.get(key) for key in keys}}) + "\n")
if name in ("ccache", "sccache"):
    prefix = os.environ.get("CCACHE_PREFIX") if name == "ccache" else None
    if prefix:
        os.execv(prefix, [prefix, *args])
    os.execv(args[0], args)
if name == "nvcc":
    status = int(os.environ.get("PPU_TEST_COMPILER_EXIT", "0"))
    if status:
        sys.exit(status)
    if "--dryrun" in args:
        root = Path(sys.argv[0]).parent
        for cpu in ("ppu001", "ppu0015"):
            print(f'#$ "{root / "stage"}" -fcuda-is-device -target-cpu {cpu} '
                  '-ppu-arch-list ppu001,ppu0015')
        print(f'#$ "{root / "stage"}" -split-host-code')
        print(f'#$ "{root / "hgfatbinary"}"')
'''
        for name in ("nvcc", "ccache", "sccache", "stage", "hgfatbinary"):
            path = self.root / name
            path.write_text(fixture)
            path.chmod(0o755)
        self.prefix = self.root / "cache_prefix"
        self.prefix.write_text(
            "#!/bin/sh\nexec "
            f'"{self.cmake}" -DPPU_ELEMENTWISE_CACHE_MISS=1 '
            f'-P "{self.launcher}" -- "$@"\n'
        )
        self.prefix.chmod(0o755)

    def invoke(self, wrapper, args, *, definitions=()):
        command = [self.cmake, *definitions, f"-DPPU_ELEMENTWISE_PREFIX={self.prefix}",
                   "-P", str(self.launcher), "--"]
        if wrapper:
            command.append(str(self.root / wrapper))
        command.extend([str(self.root / "nvcc"), *args])
        return subprocess.run(command, env=self.env, capture_output=True, text=True,
                              timeout=30)

    def events(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    @parametrize("wrapper", ["", "ccache", "sccache"])
    @parametrize("architecture", ["80a", "89", "dual", "80"])
    @parametrize("dependencies", [False, True])
    def test_compilation_routing(self, wrapper, architecture, dependencies):
        targets = ["80a", "89"] if architecture == "dual" else [architecture]
        args = ["-c", "source with spaces.cu", "-DPPU_VALUE=a;b"]
        for target in targets:
            args.extend(["-gencode", f"arch=compute_{target},code=sm_{target}"])
        if dependencies:
            args.append("-MD")
        result = self.invoke(wrapper, args)
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.events()
        compilers = [event for event in events if event["name"] == "nvcc"]
        self.assertEqual(len(compilers), 1)
        cached = [event for event in events if event["name"] == wrapper] if wrapper else []
        single = architecture in ("80a", "89")
        if single:
            self.assertEqual(compilers[0]["args"], args)
            self.assertEqual(len(cached), int(bool(wrapper)))
            self.assertFalse(any(event["name"] == "stage" for event in events))
        else:
            self.assertIn("--dryrun", compilers[0]["args"])
            self.assertEqual(len(cached), int(wrapper == "ccache" and dependencies))
            devices = [event for event in events if "-fcuda-is-device" in event["args"]]
            self.assertEqual(len(devices), 2)
            self.assertEqual(devices[1]["args"][-1], "ppu0015")
            self.assertTrue(any(event["name"] == "hgfatbinary" for event in events))
            if wrapper == "ccache" and dependencies:
                self.assertEqual(cached[0]["env"]["CCACHE_DEPEND"], "1")
                self.assertEqual(cached[0]["env"]["CCACHE_PREFIX"], str(self.prefix))
            else:
                self.assertIsNone(compilers[0]["env"]["CCACHE_DEPEND"])
                self.assertIsNone(compilers[0]["env"]["CCACHE_PREFIX"])

    @parametrize("flag", ["--version", "-E", "-M", "--dryrun", "-dlink"])
    def test_sccache_noncompile_passthrough(self, flag):
        result = self.invoke("sccache", [flag])
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.events()
        self.assertEqual([event["name"] for event in events], ["sccache", "nvcc"])
        self.assertEqual(events[-1]["args"], [flag])

    @parametrize("wrapper", ["ccache", "sccache"])
    def test_single_target_compiler_failure(self, wrapper):
        self.env["PPU_TEST_COMPILER_EXIT"] = "7"
        result = self.invoke(wrapper, ["-c", "-gencode", "arch=compute_89,code=sm_89"])
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([event["name"] for event in self.events()], [wrapper, "nvcc"])

    def test_sccache_dual_does_not_use_ccache_prefix(self):
        self.env["CCACHE_PREFIX"] = str(self.root / "unrelated_prefix")
        result = self.invoke("sccache", ["-c", "-MD", "-gencode", "arch=compute_80,code=sm_80"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(event["name"] == "sccache" for event in self.events()))
        self.assertTrue(any(event["name"] == "hgfatbinary" for event in self.events()))

    def test_ccache_dual_rejects_existing_prefix(self):
        self.env["CCACHE_PREFIX"] = str(self.root / "unrelated_prefix")
        result = self.invoke("ccache", ["-c", "-gencode", "arch=compute_80,code=sm_80"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires its own CCACHE_PREFIX", result.stderr)
        self.assertEqual(self.events(), [])

    def test_configure_sccache_fallback(self):
        block = re.search(r"^if\(USE_CCACHE\)\n.*?^endif\(\)",
                          (self.source / "CMakeLists.txt").read_text(), re.M | re.S)
        self.assertIsNotNone(block)
        search = self.root / "sccache_only"
        search.mkdir()
        (search / "sccache").symlink_to(self.root / "sccache")
        source = self.root / "configure"
        source.mkdir()
        (source / "fixture.cu").write_text("int fixture;\n")
        (source / "CMakeLists.txt").write_text(f'''
cmake_minimum_required(VERSION 3.27)
project(ppu_cache_fallback LANGUAGES CXX)
set(USE_CCACHE ON)
set(USE_PPU ON)
set(USE_ELEMENTWISE_OPT ON)
set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH FALSE)
set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH FALSE)
set(CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH FALSE)
set(CMAKE_FIND_USE_PACKAGE_ROOT_PATH FALSE)
set(CMAKE_PROGRAM_PATH "{search}")
{block.group()}
if(CCACHE_PROGRAM OR NOT SCCACHE_EXECUTABLE)
  message(FATAL_ERROR "Expected sccache fallback")
endif()
add_library(torch_cuda OBJECT fixture.cu)
set_source_files_properties(fixture.cu PROPERTIES LANGUAGE CXX)
include("{self.launcher}")
torch_ppu_elementwise_launcher(torch_cuda)
get_target_property(launcher torch_cuda CUDA_COMPILER_LAUNCHER)
file(WRITE "${{CMAKE_BINARY_DIR}}/launcher.txt" "${{launcher}}")
''')
        build = self.root / "configure_build"
        result = subprocess.run([self.cmake, "-S", str(source), "-B", str(build)],
                                env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = (build / "launcher.txt").read_text().split(";")
        self.assertEqual(command[-1], str(search / "sccache"))
        args = [str(self.root / "nvcc"), "-c", "-gencode", "arch=compute_89,code=sm_89"]
        result = subprocess.run([*command, *args], env=self.env, capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([event["name"] for event in self.events()], ["sccache", "nvcc"])


instantiate_parametrized_tests(TestPPUElementwiseLauncher)

if __name__ == "__main__":
    run_tests()
