"""Start the patched oMLX server for Inkling-2-Mini (256K context), ready for OpenCode.

    python serve.py              # default: q8 attention + drafter tune + depth-1 context copy
    python serve.py --fast       # also the NVFP4 expert kernel (~3 tok/s faster, cost 2/123 HumanEval)
    python serve.py --keep-cache # keep the prefix cache on disk after the model unloads
    python serve.py --max-tokens 65536 --port 8001 --dry-run

Layout it expects (all overridable with environment variables):
    .venv/bin/python        INKLING_PYTHON   python with oMLX installed (see scripts/setup.sh)
    models/<model dir>/     INKLING_MODELS   folder that contains Inkling-2-Mini-oQ4e-mtp
    home/                   INKLING_HOME     oMLX base path (settings + SSD prefix cache)
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Inkling-2-Mini-oQ4e-mtp"

# Model settings the patches were measured with. activation_fp16_enabled is required:
# the q8 attention path runs on fp16 activations and falls back to stock under bf16.
SETTINGS = {
    "max_context_window": 262144,
    "max_tokens": 32768,   # default output cap; a client's own max_tokens (OpenCode: limit.output) overrides it
    "mtp_enabled": True,
    "mtp_fixed_depth": 1,
    "activation_fp16_enabled": True,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8001)))
    ap.add_argument("--fast", action="store_true", help="add the NVFP4 expert kernel (opt-in)")
    ap.add_argument("--keep-cache", action="store_true",
                    help="keep the SSD prefix cache after the model unloads (default: delete it)")
    ap.add_argument("--max-tokens", type=int, default=SETTINGS["max_tokens"],
                    help="default output cap when the client sends none (default %(default)s)")
    ap.add_argument("--no-copy", action="store_true", help="turn the depth-1 context copy off")
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = ap.parse_args()

    python = Path(os.environ.get("INKLING_PYTHON", ROOT / ".venv" / "bin" / "python"))
    models = Path(os.environ.get("INKLING_MODELS", ROOT / "models"))
    home = Path(os.environ.get("INKLING_HOME", ROOT / "home"))

    if not (models / MODEL_ID / "mtp.safetensors").exists():
        sys.exit(f"model not found: {models / MODEL_ID} (run scripts/setup.sh, or set INKLING_MODELS)")
    if not python.exists():
        sys.exit(f"python not found: {python} (run scripts/setup.sh, or set INKLING_PYTHON)")

    settings = {**SETTINGS, "max_tokens": args.max_tokens}
    home.mkdir(parents=True, exist_ok=True)
    (home / "model_settings.json").write_text(
        json.dumps({"version": 3, "models": {MODEL_ID: settings}}, indent=2)
    )

    patch_dir = str(ROOT / "patches")
    patches = ["import install_q8; install_q8.install()", "import install_dspark; install_dspark.install()"]
    if args.fast:
        patches.append("import install_fx; install_fx.install()")
    if not args.keep_cache:
        patches.append("import install_wipe; install_wipe.install()")
    if not args.no_copy:
        patches.append("import install_copy; install_copy.install()")
    boot = (
        f"import sys; sys.path.insert(0, {patch_dir!r}); "
        + "; ".join(patches)
        + "; from omlx.cli import main; sys.argv = ['omlx'] + sys.argv[1:]; sys.exit(main())"
    )
    serve_args = ["serve", "--model-dir", str(models), "--port", str(args.port),
                  "--base-path", str(home), "--headless"]
    cmd = [str(python), "-c", boot] + serve_args
    print("model:", MODEL_ID, json.dumps(settings), flush=True)
    print("patches:", [p.split(";")[0].split()[1] for p in patches], "port:", args.port, flush=True)
    if args.dry_run:
        return
    # exec, so stopping this process stops the server (no orphan holding the port).
    os.execve(cmd[0], cmd, {**os.environ, "OMLX_BASE_PATH": str(home), "OMLX_WIPE_DIR": str(home / "cache")})


if __name__ == "__main__":
    main()
