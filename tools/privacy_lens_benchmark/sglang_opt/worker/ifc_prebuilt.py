"""Load the pinned SM80 runtime operators without consulting a developer's JIT cache."""

import hashlib
import json
from importlib import metadata
from pathlib import Path


def install_prebuilt():
    import ifc_sglang_sm80
    from sglang.kernels.jit.utils.compile import loader

    root = Path(ifc_sglang_sm80.__file__).parent
    manifest = json.loads((root / "manifest.json").read_text())
    for name, version in manifest["versions"].items():
        if metadata.version(name) != version:
            raise RuntimeError(f"Prebuilt wheel expects {name}=={version}")

    def lookup(*, spec, scope):
        if scope.parent.parent.name != "sm80":
            raise RuntimeError(f"Prebuilt wheel requires SM80, received {scope}")
        entry = manifest["modules"].get(spec.module_name)
        if not entry:
            raise RuntimeError(
                f"Operator missing from prebuilt wheel: {spec.module_name}"
            )
        binary = root / (spec.module_name + ".so")
        if hashlib.sha256(binary.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Prebuilt operator hash changed: {spec.module_name}")
        return binary

    loader._find_prebuilt = lookup
