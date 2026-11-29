"""Package the six unmodified, prebuilt SGLang SM80 operators for the pinned pilot."""

import argparse
import base64
import csv
import hashlib
import io
import json
import zipfile
from importlib import metadata
from pathlib import Path

MODULES = (
    "activation_bf16_t_false",
    "clamp_position_int64_t",
    "fused_rope_true_128_false_bf16_t_bf16_t",
    "kvcache_1024_1024_64_false",
    "kvcache_1792_1792_64_false",
    "speculative_tree",
)
NAME = "ifc_sglang_sm80"
VERSION = "0.1"
TAG = "py3-none-linux_x86_64"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    versions = {
        name: metadata.version(name) for name in ("sglang", "torch", "apache-tvm-ffi")
    }
    assert versions["sglang"] == "0.5.23"
    dist = metadata.distribution("sglang")
    license_path = next(
        p for p in dist.files if str(p).endswith(".dist-info/licenses/LICENSE")
    )
    manifest = {"versions": versions, "modules": {}}
    files = {f"{NAME}/__init__.py": b""}
    for suffix in MODULES:
        name = "sgl_kernel_jit_" + suffix
        leaves = list((a.cache / "sm80" / name).glob("build-*/deps-*/" + name + ".so"))
        obj = max(leaves, key=lambda x: x.parent.stat().st_mtime_ns)
        blob = obj.read_bytes()
        files[f"{NAME}/{name}.so"] = blob
        manifest["modules"][name] = {
            "sha256": hashlib.sha256(blob).hexdigest(),
            "build": obj.parent.parent.name,
            "deps": obj.parent.name,
        }
    files[f"{NAME}/manifest.json"] = json.dumps(manifest, indent=2).encode()
    info = f"{NAME}-{VERSION}.dist-info"
    files[f"{info}/licenses/LICENSE"] = dist.locate_file(license_path).read_bytes()
    files[f"{info}/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {NAME}\nVersion: {VERSION}\n"
        "Summary: Six prebuilt SGLang operators for the Agent-IFC SM80 pilot\n"
        "License: Apache-2.0\nRequires-Dist: sglang==0.5.23\n"
    ).encode()
    files[f"{info}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: agent-ifc\nRoot-Is-Purelib: false\nTag: {TAG}\n".encode()
    )
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for path, data in files.items():
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(data).digest())
            .rstrip(b"=")
            .decode()
        )
        writer.writerow([path, "sha256=" + digest, len(data)])
    writer.writerow([info + "/RECORD", "", ""])
    files[info + "/RECORD"] = record.getvalue().encode()
    a.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        a.out / f"{NAME}-{VERSION}-{TAG}.whl", "w", zipfile.ZIP_DEFLATED
    ) as wheel:
        for path, data in files.items():
            wheel.writestr(path, data)


if __name__ == "__main__":
    main()
