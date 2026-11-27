"""Cheaper Inkling 2 DSpark drafter block (runtime patch; oMLX source untouched).

The bundled drafter (mtp.safetensors) loads in bf16 while the target, with activation_fp16_enabled,
hands it fp16 hidden rows: its projections then mix fp16 activations with bf16 scales and tap mixtures,
and the block cost 15.3 ms at depth 1 (draftbench.py). Two changes, both at load:

1. fp16 drafter (when the target is fp16): weights/scales/norms, the bound tap mixtures, the folded
   Markov head and the context dtype. The residual stream stays fp32 (DFlashDrafter's ``wide`` path).
   A non-finite value after the cast keeps the drafter in bf16.
2. LM head on the proposal rows only: the block computes logits for all block-1 mask positions, but a
   row never verifies more than ``drafter.depth`` drafts (``_commit_proposals``), so the head runs on
   the first ``depth`` rows.

Drafts only decide what the target verifies; the target's greedy output does not depend on them (the
verify is row-exact), so this changes speed and acceptance, never the generated text.
Env: OMLX_DSPARK_FP16=0 / OMLX_DSPARK_TRIM=0 turn either part off.
"""
import logging
import os

log = logging.getLogger("dspark_tune")


def _to_fp16(drafter):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from omlx.utils.model_loading import cast_bf16_params_to_fp16
    dm = drafter.model
    mk = dm.markov_head
    extra = {"fold_w": mk._fold_weight, "fold_b": mk._fold_bias, "mk_alpha": mk._alpha}
    extra.update({f"alpha{i}": layer.self_attn._alpha for i, layer in enumerate(dm.layers)})
    cast = {k: v.astype(mx.float16) for k, v in extra.items() if v is not None and v.dtype == mx.bfloat16}
    finite = [mx.all(mx.isfinite(v)) for v in cast.values()]
    finite += [mx.all(mx.isfinite(v.astype(mx.float16))) for _, v in tree_flatten(dm.parameters())
               if v.dtype == mx.bfloat16]
    if not all(bool(f) for f in finite):
        print("dspark tune: fp16 cast would overflow; drafter stays bf16", flush=True)
        return 0
    n = cast_bf16_params_to_fp16(dm)
    mk._fold_weight = cast.get("fold_w", mk._fold_weight)
    mk._fold_bias = cast.get("fold_b", mk._fold_bias)
    mk._alpha = cast.get("mk_alpha", mk._alpha)
    for i, layer in enumerate(dm.layers):
        layer.self_attn._alpha = cast.get(f"alpha{i}", layer.self_attn._alpha)
    dm.context_dtype = mx.float16
    if drafter.mask_embedding is not None:
        drafter.mask_embedding = dm.mask_embed
    mx.eval(dm.parameters(), mk._fold_weight, mk._fold_bias, mk._alpha,
            *[layer.self_attn._alpha for layer in dm.layers])
    return n


def tune(drafter):
    import mlx.core as mx
    dm = drafter.model
    target_dtype = dm._embed_fn(mx.array([[0]])).dtype
    msg = []
    if os.environ.get("OMLX_DSPARK_FP16", "1") != "0" and target_dtype == mx.float16:
        n = _to_fp16(drafter)
        if n:
            msg.append(f"fp16 ({n} tensors)")
    if os.environ.get("OMLX_DSPARK_TRIM", "1") != "0":
        head = dm._lm_head_fn
        dm._lm_head_fn = lambda hidden: head(hidden[:, : max(1, int(drafter.depth))])
        msg.append(f"LM head on {drafter.depth} proposal row(s)")
    print(f"dspark tune: target {target_dtype}; {', '.join(msg) or 'unchanged'}", flush=True)
    return drafter


def install():
    from omlx.patches.inkling2 import dspark as D
    if getattr(D, "_tuned", False):
        return True
    orig = D.wrap_inkling2_dspark

    def wrap(model, source_path, depth=None, fixed=False):
        return tune(orig(model, source_path, depth, fixed))

    D.wrap_inkling2_dspark = wrap
    D._tuned = True
    print("dspark tune installed", flush=True)
    return True
