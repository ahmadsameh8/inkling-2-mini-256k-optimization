"""Inkling 2 global-layer attention over an 8-bit shadow of the KV cache (MMA kernel, mma3.py).

Every global visit's mlx-lm KVCache keeps its fp16 keys/values (prefill and the SSD prefix cache keep
using them) plus a shadow ``kv._q8`` holding the same rows in the q8 layout of mma3.py. Each attend
quantizes only the rows it appends (re-cutting the V key pair at an odd start). Rows past ``offset``
after a trim are stale but are rewritten before any query can see them. A cache whose rows did not
all pass through this attend (a fresh object, a restored state) gets its prefix quantized once.

Decode and verify forwards (1..8 query rows, batch 1, no left padding, >= MIN_KEYS keys) read the
shadow; prefill chunks keep oMLX's fp16 flash path. Env OMLX_Q8_ATTN=0 disables; OMLX_Q8_CHECK=1
checks the shadow against a fresh quantization on every update (slow, for tests).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

GROW = 8192       # shadow capacity step (rows); fewer full-buffer copies than KVCache's 256
# fp16 KV growth step of the patched global caches. mlx-lm grows a KVCache by 256 rows, reallocating
# and copying every 256K-row K/V buffer (16 x ~0.5 GB) every 256 tokens: a 0.3-1 s stall each time.
KV_STEP = int(os.environ.get("OMLX_KV_STEP", "8192"))
MIN_KEYS = 256
STATS = {"full_requant": 0, "updates": 0, "q8_calls": 0, "fp16_calls": 0}


def _quant_rows(mx, keys, values, lo, hi):
    """q8 of rows [lo, hi) (hi even, rows < capacity) in mma3 layouts."""
    from mma3 import interleave_v
    k, v = keys[..., lo:hi, :], values[..., lo:hi, :]
    if k.shape[2] < hi - lo:          # buffer ends at an odd row (e.g. a restored exact-length cache): pad
        z = mx.zeros((*k.shape[:2], hi - lo - k.shape[2], k.shape[3]), k.dtype)
        k, v = mx.concatenate([k, z], axis=2), mx.concatenate([v, z.astype(v.dtype)], axis=2)
    kq, ks, kb = mx.quantize(k, group_size=64, bits=8)
    vq, vs, vb = mx.quantize(v, group_size=64, bits=8)
    meta = mx.stack([ks, kb, vs, vb], axis=-1).reshape(*ks.shape[:-1], 8).astype(mx.float16)
    return kq, interleave_v(vq), meta


def _ensure_cap(mx, st, cap, b, h):
    have = 0 if st.get("k8") is None else st["k8"].shape[2]
    if have >= cap:
        return
    new = -(-cap // GROW) * GROW
    add = new - have
    parts = {"k8": mx.zeros((b, h, add, 32), mx.uint32), "v8i": mx.zeros((b, h, add // 2, 64), mx.uint32),
             "meta": mx.zeros((b, h, add, 8), mx.float16)}
    for n, z in parts.items():
        st[n] = z if st.get(n) is None else mx.concatenate([st[n], z], axis=2)


def update_shadow(mx, kv, prev, length):
    """After kv.update_and_fetch appended `length` rows at `prev`: bring kv._q8 to rows [0, offset)."""
    st = kv.__dict__.get("_q8")
    if st is None or st.get("owner") != id(kv):     # none yet, or a copy.copy'd cache sharing the dict
        st = kv._q8 = {"valid": 0, "owner": id(kv)}
    n = kv.offset
    b, h, cap = kv.keys.shape[0], kv.keys.shape[1], kv.keys.shape[2]
    lo = 0 if st["valid"] < prev else prev & ~1
    if lo == 0 and prev > 0:
        STATS["full_requant"] += 1
    hi = n + (n & 1)                # even (V key pairs); past the fp16 buffer end only for a padded odd row
    _ensure_cap(mx, st, hi, b, h)
    step = 16384                    # chunks keep a 256K requant's temporaries small
    for a in range(lo, hi, step):
        e = min(a + step, hi)
        k8, v8i, meta = _quant_rows(mx, kv.keys, kv.values, a, e)
        st["k8"][..., a:e, :] = k8
        st["meta"][..., a:e, :] = meta
        st["v8i"][..., a // 2:e // 2, :] = v8i
        if hi - lo > step:          # a full rebuild: finish each chunk so its fp32 temporaries are freed
            mx.eval(st["k8"], st["meta"], st["v8i"])
    st["valid"] = n
    STATS["updates"] += 1
    if os.environ.get("OMLX_Q8_CHECK") == "1":
        k8, v8i, meta = _quant_rows(mx, kv.keys, kv.values, 0, n - (n & 1))
        m = n - (n & 1)
        ok = (mx.array_equal(st["k8"][..., :m, :], k8) and mx.array_equal(st["meta"][..., :m, :], meta)
              and mx.array_equal(st["v8i"][..., :m // 2, :], v8i))
        assert bool(ok), "q8 shadow mismatch"
    return st


def install():
    if os.environ.get("OMLX_Q8_ATTN", "1") == "0":
        return False
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from omlx.patches.inkling2 import kernels as K
    from omlx.patches.inkling2 import model as M
    from mma3 import mma3_attention

    # Any assignment to kv.keys bumps a generation count. update_and_fetch's own growth is accepted
    # (attend sees it happen); any other assignment (a restored state, a filter) drops the shadow.
    def _get_keys(self):
        return self.__dict__.get("_keys_v")

    def _set_keys(self, val):
        self.__dict__["_keys_v"] = val
        self.__dict__["_kgen"] = self.__dict__.get("_kgen", 0) + 1

    KVCache.keys = property(_get_keys, _set_keys)
    orig_attend = M.Inkling2Attention.attend

    def attend(self, q, k, v, rel, sink, kv, state=None):
        if (kv is None or self.window or type(kv) is not KVCache or q.shape[0] != 1
                or getattr(kv, "left_padding", None) is not None or q.dtype != mx.float16
                or q.shape[-1] != 128 or q.shape[1] != 3 * k.shape[1]):
            return orig_attend(self, q, k, v, rel, sink, kv, state)
        prev, length = kv.offset, k.shape[2]
        if KV_STEP > 0 and kv.__dict__.get("step") != KV_STEP:
            kv.step = KV_STEP           # instance attribute; KVCache.update_and_fetch reads self.step
        st = kv.__dict__.get("_q8")
        if st is not None and st.get("owner") == id(kv) and st.get("gen") != kv.__dict__.get("_kgen"):
            STATS["invalidated"] = STATS.get("invalidated", 0) + 1
            st["valid"] = 0
        keys, values = kv.update_and_fetch(k, v)
        st = update_shadow(mx, kv, prev, length)
        st["gen"] = kv.__dict__.get("_kgen")
        if length <= 8 and kv.offset >= MIN_KEYS:
            STATS["q8_calls"] += 1
            if STATS["q8_calls"] % 4000 == 1:
                print(f"q8 attention stats: {STATS}", flush=True)
            return mma3_attention(q, st["k8"], st["v8i"], st["meta"], rel, sink, scale=self.scale, s=kv.offset)
        STATS["fp16_calls"] += 1
        # The fp16 path does not read the shadow, so nothing would evaluate its update: left lazy, it
        # keeps references to the old kv.keys/values buffers and every later KV write copies them.
        mx.async_eval(st["k8"], st["meta"], st["v8i"])
        return K.banded_sink_attention(q, keys, values, rel, sink, scale=self.scale, window=0, left_padding=None)

    M.Inkling2Attention.attend = attend
    print("q8 shadow KV attention installed", flush=True)
    return True
