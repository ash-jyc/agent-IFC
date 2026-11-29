# Only loaded on our dedicated offline worker PYTHONPATH.
import os

if os.environ.get("IFC_MODE") in ("optimized", "tree", "suffix"):
    try:
        from ifc_install import install

        install(os.environ["IFC_MODE"])
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(70)  # CPython otherwise ignores errors in sitecustomize
