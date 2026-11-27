"""Delete oMLX's SSD prefix cache whenever the model is unloaded (runtime patch; oMLX source untouched).

oMLX keeps KV blocks of long prompts on disk so a later turn does not re-prefill them. At 256K that
cache runs to tens of GB. This patch removes it when the model goes away:

  * after EnginePool._stop_and_unload_engine finishes (idle timeout, manual unload, settings reload)
  * at server exit (atexit)
  * at server start (leftovers from a crash or kill -9)

While the model is loaded the cache is kept, so turns inside one session stay fast. After an unload the
next long prompt is prefilled from scratch (~30 min at 256K on an M1 Max).

Env: OMLX_WIPE_DIR   cache directory to empty (serve.py sets it to <home>/cache); unset = patch off
     OMLX_WIPE_CACHE=0   turn the patch off
Safety: only a directory literally named "cache" is ever emptied, and the directory itself is kept.
"""

import asyncio
import atexit
import logging
import os
import shutil
from pathlib import Path

log = logging.getLogger("inkling.wipe")


def _target():
    raw = os.environ.get("OMLX_WIPE_DIR")
    if not raw or os.environ.get("OMLX_WIPE_CACHE", "1") == "0":
        return None
    p = Path(raw).expanduser().resolve()
    if p.name != "cache" or len(p.parts) < 4:
        log.warning("refusing to wipe %s (must be a directory named 'cache')", p)
        return None
    return p


def wipe(p):
    """Empty p, keep p. Returns bytes freed (best effort)."""
    freed = 0
    if not p.is_dir():
        return 0
    for child in p.iterdir():
        try:
            if child.is_symlink() or child.is_file():
                freed += child.lstat().st_size
                child.unlink()
            else:
                for f in child.rglob("*"):
                    try:
                        if f.is_file() and not f.is_symlink():
                            freed += f.stat().st_size
                    except OSError:
                        pass
                shutil.rmtree(child, ignore_errors=True)
        except OSError as e:
            log.warning("could not remove %s: %s", child, e)
    return freed


def install():
    p = _target()
    if p is None:
        return False
    from omlx import engine_pool as EP

    freed = wipe(p)
    if freed:
        print(f"[wipe] cleared {freed / 1e9:.1f} GB of leftover cache at start: {p}", flush=True)
    atexit.register(lambda: wipe(p))

    cls = EP.EnginePool
    orig = cls._stop_and_unload_engine

    async def _stop_and_unload_engine(self, model_id, *a, **k):
        entry = self._entries.get(model_id)
        had_engine = bool(entry and entry.engine is not None)
        await orig(self, model_id, *a, **k)
        if had_engine:
            freed = await asyncio.get_running_loop().run_in_executor(None, wipe, p)
            print(f"[wipe] model {model_id} unloaded: freed {freed / 1e9:.1f} GB of cache", flush=True)

    cls._stop_and_unload_engine = _stop_and_unload_engine
    print(f"[wipe] cache at {p} is deleted whenever the model unloads", flush=True)
    return True
