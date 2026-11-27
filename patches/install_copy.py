"""Let oMLX's context-copy drafts fire with a depth-1 DSpark drafter.

Stock rule (omlx/patches/mlx_lm_mtp/batch_generator.py, _context_copy_drafts): with a block
drafter a copy is asked for min(room, block) tokens and only kept if it fills the block exactly
(or runs past it as a verbatim 15-token wide copy). With block = depth = 1, ContextCopy.propose
rejects any limit under 2, so copies never happen at depth 1.

This wrapper asks for up to OMLX_COPY_MAX tokens (default 7: an 8-row verify, the most our q8
attention kernel covers) and keeps any copy of at least the block length. A copy longer than the
block already has a path in the verify cycle (it is not clipped to the block, and the drafter
only extends its context), the one the 15-token wide copies use. Every draft is still verified
against the target's argmax, so greedy output is unchanged.

Env: OMLX_COPY_D1=0 disables; OMLX_COPY_MAX caps the copy length (2-15).
"""

import os

COPY_MAX = max(2, min(15, int(os.environ.get("OMLX_COPY_MAX", "7"))))
STATS = {"asked": 0, "copies": 0, "tokens": 0}


def install():
    if os.environ.get("OMLX_COPY_D1", "1") == "0":
        return False
    from omlx.patches.mlx_lm_mtp import batch_generator as B
    from omlx.patches.mlx_lm_mtp import context_copy as C

    def _context_copy_drafts(gen_batch, state, committed_ids, block=None):
        if state.context_copy is None:
            cap = B._max_verify_rows(gen_batch.model)
            state.context_copy = C.ContextCopy(
                wide_window=(cap > C.MAX_COPY if cap is not None else B._row_exact_verify(gen_batch.model)))
        copier = state.context_copy
        state.copy_untimed = copier.extend(gen_batch.tokens[0], committed_ids)
        room = gen_batch.max_tokens[0] - gen_batch._num_tokens[0] - len(committed_ids) - 1
        if block is None and B._dspark_host(gen_batch.model) is not None:
            block = state.depth
        if block is None:
            return copier.propose(min(room, COPY_MAX))
        lim = min(room, max(block, COPY_MAX))
        STATS["asked"] += 1
        copied = copier.propose(lim, wide_limit=lim)
        if len(copied) >= block:
            STATS["copies"] += 1
            STATS["tokens"] += len(copied)
            if STATS["copies"] % 500 == 1:
                print(f"copy-d1 stats: {STATS}", flush=True)
            return copied
        return []

    B._context_copy_drafts = _context_copy_drafts
    print(f"depth-1 context copy installed (max {COPY_MAX} tokens)", flush=True)
    return True
