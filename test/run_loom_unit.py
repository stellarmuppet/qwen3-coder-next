#!/usr/bin/env python3
"""Build and run the Loom kernel unit checks in test/loom.

Usage:
    python3 test/run_loom_unit.py [--device amdgpu://1] [--out scratch/loom-test]

The script links each source module into an ignored bytecode library, then
runs test cases one at a time on the requested device. A short pause separates
GPU processes so a previous queue is fully closed before the next launch.
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

DEFAULT_CONFIGS = [
    "flash_next.token_count=384",
    "flash_next.span_capacity=8",
    "flash_next.packet_capacity=384",
    "qwen_coder.rows=1",
    "qwen38.packet_capacity=384",
    "flash_next.context_capacity=512",
    "flash_next.pool_capacity=8192",
    "qwen_coder.experts.retained=128",
    "qwen_coder.experts.host_layers=40",
]

# (library name, source files)
LIBRARIES = {
    "linear": [
        "program/model/linear.cxx",
        "program/model/vector_math.loom",
        "program/model/config.cxx",
    ],
    "fusion": [
        "program/model/linear.cxx",
        "program/model/vector_math.loom",
        "program/service/qwen_sparse/gdn.loom",
        "program/service/qwen_sparse/work.cxx",
        "motif/sequence/qwen3_8/span.loom",
        "motif/tensor/gated_delta.loom",
        "program/model/config.cxx",
    ],
    "attention": [
        "program/model/attention.cxx",
        "program/model/vector_math.loom",
        "program/service/qwen_sparse/pages.cxx",
        "program/service/qwen_sparse/work.cxx",
        "motif/sequence/qwen3_8/span.loom",
        "program/model/config.cxx",
    ],
    "gdn": [
        "program/service/qwen_sparse/gdn.loom",
        "program/service/qwen_sparse/work.cxx",
        "motif/sequence/qwen3_8/span.loom",
        "motif/sequence/qwen3_8/packet.loom",
        "motif/tensor/gated_delta.loom",
        "program/model/config.cxx",
    ],
    "experts": [
        "program/model/experts.cxx",
        "program/model/vector_math.loom",
        "program/model/config.cxx",
    ],
    "expert_cache": [
        "program/service/qwen_sparse/expert_cache.loom",
        "motif/tensor/expert_cache.loom",
        "motif/tensor/expert_routes.loom",
        "program/model/config.cxx",
        "program/model/expert_storage.cxx",
        "program/service/qwen_sparse/work.cxx",
        "motif/sequence/qwen3_8/span.loom",
    ],
    "routing": [
        "program/service/qwen_sparse/routing.loom",
        "program/service/qwen_sparse/work.cxx",
        "motif/sequence/qwen3_8/span.loom",
        "program/model/config.cxx",
    ],
    "head": [
        "program/model/head.cxx",
        "program/model/config.cxx",
        "motif/tensor/sampling.loom",
        "motif/tensor/random.loom",
    ],
    "pages": [
        "program/service/qwen_sparse/pages.cxx",
        "program/service/qwen_sparse/work.cxx",
        "motif/sequence/qwen3_8/span.loom",
        "program/model/config.cxx",
    ],
    "storage": [
        "program/service/qwen3_8/storage.cxx",
    ],
}

# (test file, library, target, device-backed[, config overrides])
TESTS = [
    ("linear_bf16_test.loom", "linear", "amdgpu:gfx11-generic", True),
    ("linear_fp8_test.loom", "linear", "amdgpu:gfx11-generic", True),
    ("linear_guard_test.loom", "linear", "amdgpu:gfx11-generic", True),
    ("fusion_test.loom", "fusion", "amdgpu:gfx11-generic", True),
    ("attention_test.loom", "attention", "amdgpu:gfx11-generic", True),
    ("attention_tiled_test.loom", "attention", "amdgpu:gfx11-generic", True),
    ("kv_block8_test.loom", "attention", "amdgpu:gfx11-generic", True, {"flash_next.pool_capacity": "256"}),
    ("gdn_test.loom", "gdn", "amdgpu:gfx11-generic", True),
    ("experts_test.loom", "experts", "amdgpu:gfx11-generic", True),
    ("experts_numeric_test.loom", "experts", "amdgpu:gfx11-generic", True),
    ("expert_cache_test.loom", "expert_cache", "amdgpu:gfx11-generic", True),
    ("routing_test.loom", "routing", "amdgpu:gfx11-generic", True),
    ("head_test.loom", "head", "amdgpu:gfx11-generic", True),
    ("pages_test.loom", "pages", "amdgpu:gfx11-generic", True),
    ("storage_test.loom", "storage", "vm:core", False),
]


def run(command, cwd, timeout=600):
    return subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--loom-bin-dir",
        default="/home/stella/workspace/venvs/hrx-serve/bin",
    )
    parser.add_argument("--device", default="amdgpu://1")
    parser.add_argument("--out", default="scratch/loom-test")
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()

    bin_dir = pathlib.Path(args.loom_bin_dir)
    loom_link = bin_dir / "loom-link"
    loom_test = bin_dir / "loom-test"
    if not loom_link.exists():
        resolved = shutil.which("loom-link")
        if resolved is None:
            raise SystemExit(f"missing tool: {loom_link}")
        loom_link = pathlib.Path(resolved)
    if not loom_test.exists():
        resolved = shutil.which("loom-test")
        if resolved is None:
            raise SystemExit(f"missing tool: {loom_test}")
        loom_test = pathlib.Path(resolved)
    loom_import_cxx = bin_dir / "loom-import-cxx"
    if not loom_import_cxx.exists():
        resolved = shutil.which("loom-import-cxx")
        if resolved is None:
            raise SystemExit(f"missing tool: {loom_import_cxx}")
        loom_import_cxx = pathlib.Path(resolved)

    out_dir = (ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    imported_dir = out_dir / "imported"
    imported_dir.mkdir(parents=True, exist_ok=True)

    def materialize_sources(sources):
        materialized = []
        for source in sources:
            path = ROOT / source
            if path.suffix != ".cxx":
                materialized.append(source)
                continue
            output = imported_dir / (path.stem + ".loom")
            command = [
                str(loom_import_cxx),
                str(path),
                f"--I={ROOT}",
                f"--I={ROOT / 'program' / 'model'}",
                f"--output={output}",
            ]
            result = run(command, cwd=ROOT)
            if result.returncode != 0:
                sys.stderr.write(result.stdout)
                sys.stderr.write(result.stderr)
                raise SystemExit(f"failed to import C++ source {source}")
            materialized.append(str(output))
        return materialized

    selected = set(args.only)
    libs = {}
    for name, sources in LIBRARIES.items():
        if selected:
            needed = {entry[1] for entry in TESTS if entry[0] in selected}
            if name not in needed:
                continue
        target = "vm:core" if name == "storage" else "amdgpu:gfx11-generic"
        output = out_dir / f"{name}.loombc"
        command = [
            str(loom_link),
            "--mode=merge",
            *materialize_sources(sources),
            "--to=bc",
            f"--target={target}",
            f"--output={output}",
        ]
        result = run(command, cwd=ROOT)
        if result.returncode != 0:
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            raise SystemExit(f"failed to link library {name}")
        libs[name] = output

    failed = 0
    for entry in TESTS:
        test, lib, target, device_backed = entry[:4]
        overrides = entry[4] if len(entry) > 4 else {}
        if selected and test not in selected:
            continue
        command = [
            str(loom_test),
            str(ROOT / "test" / "loom" / test),
            f"--target={target}",
            f"--library={libs[lib]}",
        ]
        if device_backed:
            command += [f"--device={args.device}"]
            for config in DEFAULT_CONFIGS:
                key = config.split("=", 1)[0]
                value = overrides.get(key, config.split("=", 1)[1])
                command.append(f"--config={key}={value}")
        time.sleep(args.delay)
        result = run(command, cwd=ROOT)
        try:
            payload = json.loads(result.stdout)
            cases = payload["sample_count"]
            failures = payload["failed_sample_count"]
        except (json.JSONDecodeError, KeyError):
            print(f"FAIL {test}: could not parse loom-test output")
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            failed += 1
            continue
        if result.returncode != 0 or failures != 0:
            print(f"FAIL {test}: {failures}/{cases} cases failed")
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            failed += 1
        else:
            print(f"PASS {test}: {cases} case(s)")

    if failed:
        raise SystemExit(f"{failed} test file(s) failed")
    print("all Loom unit checks passed")


if __name__ == "__main__":
    main()
