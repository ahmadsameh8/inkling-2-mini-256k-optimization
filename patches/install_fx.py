"""Route oMLX's NVFP4 routed-expert gather (decode rows and row-exact verify blocks alike) to fexperts.py.
Both paths change together, so verify rows keep the bits of the same row's decode. Env OMLX_FX_EXPERTS=0 disables."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def install():
    if os.environ.get("OMLX_FX_EXPERTS", "1") == "0":
        return False
    from omlx.patches.inkling2 import verify_experts as VE
    from fexperts import gather
    VE.gather = lambda proj, x, rhs, ppr, order: gather(proj, x, rhs, ppr, order)
    print("fexperts gather installed", flush=True)
    return True
