> **Note:** this is the original lab report. File paths such as `bench/`, `scripts/serve_inkling_fast.sh` and `report/` refer to the author's private working directory and are not in this repo. The shipped equivalents are `patches/` and `serve.py` (`python serve.py` = the default config, `python serve.py --fast` = with fexperts).

# 256K decode on Inkling 2 Mini, M1 Max 64 GB: kernel work (night of 2026-11-26)

Follows `report/F_256k_findings.md`. Labels: **[measured]** = run here on an idle GPU; **[projection]** = arithmetic on measured parts.
All in-process numbers use FP16 activations (oMLX's `activation_fp16_enabled`), greedy, cache `bench/cache/tracemixed_256k`
(261,004 tokens: SiraCv sources + agent transcripts + a 6.6K-token new turn).

## What was built (all in `bench/kern/`, oMLX source untouched; installed as runtime patches)

| Piece | File | What it does | Lossless? |
|---|---|---|---|
| q8 MMA attention | `mma3.py` | Global-layer decode/verify attention over an 8-bit KV shadow. MMAs run on raw bytes (exact in fp16); per-group scale/bias applied after (`QK = ks*(Q.K8) + kb*sumQ`, `PV = (vs*p).V8 + sum(vb*p)`). V stored key-pair interleaved so the byte->half bit trick feeds MMA operands directly. All R*3 query vectors of a KV head share one KV read. | q8 KV (see quality gate) |
| q8 shadow cache | `install_q8.py` | Each global visit's mlx-lm `KVCache` keeps fp16 K/V (prefill, SSD prefix cache unchanged) plus a q8 shadow updated with only the appended rows; invalidated on any outside assignment to `keys`. | - |
| NVFP4 expert kernel | `fexperts.py`, `install_fx.py` | 16-byte weight loads, 8 lanes per row, arithmetic fp4 decode (2 codes per half2, exact), x reused across rows. Replaces oMLX's `verify_experts.gather` for decode and verify alike. | yes (fp32 accumulate; differs from MLX by summation order, ~1e-4 rel = fp16 output rounding) |
| fp16 lane attention | `lanedecode.py`, `install_lane.py` | Split-K decode attention, 16 lanes per key, uint4 loads: at bandwidth for fp16 KV. | yes |
| DSpark drafter tune | `install_dspark.py` | The bundled drafter loads in bf16 while the fp16 target feeds it fp16 rows (mixed-dtype projections); it is recast to fp16, and its LM head runs on the `depth` rows that can be proposed instead of all 7 mask rows. | output unchanged (drafts are verified; verify is row-exact) |
| fp16 KV growth step | `install_q8.py` (`OMLX_KV_STEP`) | Patched global caches grow by 8192 rows instead of mlx-lm's 256 (each growth reallocates and copies 16 x ~0.5 GB at 256K). | yes |
| ~~Command-buffer env~~ | - | `MLX_MAX_MB_PER_BUFFER=2048` saves ~2.5 ms/step in-process but inflates the prefill memory guard's per-token estimate and throttles 256K prefill (chunk 2048 -> 176), so it is **not** used. | - |

Row exactness (verify rows equal the one-row decode bits, so greedy MTP output = greedy MTP-off output):
`test_rowexact_q8.py` 0 differing rows at S = 5000 / 70001, R = 2, 3, 4, 8 [measured].

## Kernel results at 256K [measured]

Global attention, one visit (8 KV heads, 262,144 keys):

| Rows R | MLX sdpa / oMLX row-exact (fp16) | lane (fp16) | MMA q8 (`mma3`) |
|---|---|---|---|
| 1 | 5.79 ms | 3.69 | **2.70** |
| 2 | 8.55 | 4.98 | **2.72** |
| 4 | 17.94 | 8.84 | 4.83 |
| 8 | 34.04 | 16.98 | 6.77 |

q8 floor (bytes / 300 GB/s) is ~1.9 ms. The q8 kernel is bound by MMA work: M1 Max simdgroup MMA peaks at 6.3 TFLOPS
(`mmabench2.py`), and an 8-query-column tile is only 3/8 (R=1) or 6/8 (R=2) used, since GQA gives 3 query heads per KV head.

Routed experts, 48 visits, isolated (`fx_test.py`):

| R | oMLX `verify_experts` | `fexperts` |
|---|---|---|
| 1 | 8.88 ms (194 GB/s) | **6.59 ms (261 GB/s)** |
| 2 | 15.86 (149) | **10.74 (224)** |
| 4 | 28.35 (135) | **19.09 (204)** |

## Whole-model forward at 256K, in-process (`vc2.py`) [measured]

R=1 is a decode step; R>1 is the row-exact verify block MTP runs (R = 1 + drafts).

| Configuration | R=1 | R=2 | R=3 | R=4 |
|---|---|---|---|---|
| stock oMLX (fp16 activations) | 64.3 ms | 97.7 | 152.2 | 189.9 |
| + lane attention | 52.6 | 73.3 | 99.9 | 126.4 |
| + q8 MMA attention (instead of lane) | 45.2 | 56.2 | 84.5 | 95.5 |
| + fexperts | 42.8-47.5 | 51.6 | 77.4 | 86.6 |
| + command-buffer env (not used, see above) | 41.0 | 49.1 | | |

Without MTP that is 15.6 -> ~22-23 tok/s at 256K. The projection made here before the end-to-end runs (1.87 / 49.1 ms =
~38 tok/s with MTP) was wrong: it took the drafter as free (the server log's `mtp=` timer only covers sampling) and
used the command-buffer env. The end-to-end section measures what the server really does.

## End-to-end through the oMLX server [measured]

`bench/kern/serve_bench.sh`: oMLX server on port 8010 (the user's port-8000 server untouched), `tracemixed_256k`
(261,0xx-token prompt, warm from the SSD prefix cache, ~2.5 s TTFT), greedy, 1024 max tokens, fp16 activations,
MTP fixed depth 1 unless noted. tok/s is the server's own decode rate over the whole answer (mean, not peak);
ms/cycle and tok/cycle come from the server's MTP log line. Rows: `bench/results/night_e2e.jsonl`.

| Configuration | decode tok/s (trials) | ms / cycle | tok / cycle |
|---|---|---|---|
| stock oMLX, MTP off (F report, in-process) | 14.3 | - | - |
| stock oMLX, MTP depth 1 | 16.4, 16.1 | 119-120 | 1.73-1.76 |
| q8 attention + fexperts, MTP off | 22.8, 22.3 | (44-45 per token) | - |
| q8 attention + fexperts, MTP adaptive (max 3) | 24.1, 25.0, 24.8 | 87.5 | 2.05 |
| q8 attention + fexperts, MTP depth 1 | 27.4, 25.1, 25.0 (+9 diagnostic runs 23.7-28.9) | 68-72 | 1.69-1.79 |
| **+ DSpark drafter tune, MTP depth 1 (final)** | **32.5, 28.6, 28.8, 28.5, 30.6 (mean 29.8)** | **57-59** | 1.72-1.74 |
| + drafter tune, MTP fixed depth 2 | 27.1, 25.7 | 86.5 | 2.26-2.38 |
| + drafter tune, MTP adaptive (max 3) | 29.3, 28.8 | - | - |
| attribution: q8 attention + drafter tune (no fexperts) | 27.0, 26.6 | ~65 | - |
| attribution: fexperts + drafter tune (no q8) | 15.9, 15.8 | 108.6 | 1.73-1.75 |

Quarters (tok/s over each quarter of the answer) stay flat within ~±10% in every depth-1 run (final config: every
quarter 27.5-31.9): no decay over the answer. Depth 2 accepts more (2.3 tokens/cycle) but its R=3 verify pays the
attention cliff (a second 8-column MMA tile), so it loses today.

Needle retrieval through the full optimized server at 262,132 prompt tokens (two needles at 25% and 70% depth,
`bench/needle_server.py`): **2/2 found** (answer "SIRA-7468, SIRA-1791").

### Where the server's cycle went (diagnosis)

The first end-to-end run showed 70 ms per MTP cycle against 51.6 ms for the same R=2 verify forward in-process.
Findings, each measured:

- Not the forward: oMLX's own verify call (`_call_backbone_captured`, with the drafter's layer captures and
  `n_confirmed=1`), on the same cache, in the same request order (9-token suffix prefill, a decode step, then verifies),
  costs 51.6-51.8 ms in-process and **51.8 ms inside the server** (`install_prof.py`, verify evaluated on the spot).
- Not host overhead: the pure Python graph build is 3.6 ms; the forward is GPU-bound (`mx.async_eval` back-pressure).
  macOS `sample` of the server shows the generation thread waiting in `async_eval`. A 0.2 ms GIL switch interval,
  the wired limit, MLX's memory limit (65 GB, 30 GB active) and the KV donation path all change nothing.
- **The DSpark drafter block: 15.5-16 ms per cycle** in the server (synced `_predraft`), 15.2 ms in-process
  (`draftbench.py`). oMLX queues it right after the verify, so it ran on the GPU while the next verify was built and
  showed up inside the verify's time. Two causes: the drafter stays bf16 while the target hands it fp16 rows
  (mixed-dtype projections: layers 7 ms -> 3.9 ms in fp16), and its LM head (8-bit, 201K x 2304) runs on all
  7 mask rows although depth 1 uses one (5.6-7.1 ms -> 1.6 ms). Tuned block: **5.2 ms**.
- Minor: mlx-lm grows a KVCache by 256 rows; at 256K each growth reallocates 16 x ~0.5 GB (0.3-0.4 s stall every
  256 tokens, and the server's memory enforcer kept reclaiming a 16 GB buffer pool). Growth step 8192 removes it
  (in-process mean 57.7 -> 56.6 ms over 300 steps; the pool stays at one growth).

So a cycle at 256K is now ~51.7 ms verify + ~5.2 ms drafter + ~1 ms host = ~57-59 ms.
Verify split at R=2 (synced per layer): 8 global visits ~28 ms (q8 attention 8 x 2.7 ms), 40 sliding visits ~43 ms
synced / ~25 ms overlapped, of which routed experts ~9 ms; the rest is many small per-visit kernels
(norms, projections, sliding attention, attn-res mixing), latency- rather than bandwidth-bound.

## Quality gate [measured]

`bench/eval_quality.py`: 41 HumanEval problems (every 4th, low reasoning effort, 4096 max tokens) + 10 agentic
tool-call cases, greedy, through the server (MTP fixed 1, concurrency 1). Rows in `bench/results/quality.jsonl`.

| Configuration | coding | tool calls | coding failures (tokens used) |
|---|---|---|---|
| baseline: bf16 activations, MTP adaptive 3 (earlier run) | 40/41 | 5/10 | /32 (1663) |
| stock, fp16 activations | 40/41 | 5/10 | /116 (4096 = length limit) |
| + q8 attention | 39/41 | 6/10 | /32 (1424), /116 (4096) |
| + q8 attention + fexperts | 38/41 | 6/10 | /32 (1282), /40 (4096), /116 (4096) |
| + q8 attention + fexperts + drafter tune | 38/41 | 6/10 | identical to the row above, token for token |

Reading it:
- The drafter tune changes no output: same failures with the same token counts (the verify is row-exact, so the
  target's greedy text does not depend on the drafts).
- q8 KV and fexperts are not bit-identical to stock (q8 is a quantized KV; fexperts sums in a different order,
  ~1e-4 relative = fp16 output rounding), so greedy trajectories diverge. Every failure is one of three borderline
  problems: /32 also fails on the bf16 baseline, /116 fails on stock fp16, /40 and /116 run into the 4096-token limit.
  1-2 problems in 41 is inside the noise of this sample, so the other 123 HumanEval problems were run too:

| All 164 HumanEval problems | stock fp16 | full optimized |
|---|---|---|
| 41-problem set | 40/41 | 38/41 |
| other 123 | 122/123 | 120/123 |
| **total** | **162/164 (98.8%)** | **158/164 (96.3%)** |
| failures | /116 (4096), /145 (3139) | /10 (557), /32, /40 (4096), /91 (4096), /116 (4096), /145 (4096) |

The full config fails 4 problems stock passes and passes none that stock fails. Two of the four end at the
4096-token limit (the answer runs long rather than going wrong). 4-0 discordant pairs is suggestive, not
conclusive (sign test p ~ 0.12), so **the q8 KV + fexperts stack cannot be called lossless on this evidence: it
looks like up to ~2.5 points of HumanEval.** Per-patch attribution on the 123 problems is in the next table.

Per-patch attribution on the other 123 HumanEval problems (same settings; drafter tune in every row, which
changes no output):

| Configuration (other 123) | passed | failures (tokens used) | 256K speed |
|---|---|---|---|
| stock fp16 | 122/123 | /145 (3139) | 16.2 tok/s |
| q8 attention + drafter tune | **122/123** | /145 (4096) | 27.0, 26.6 tok/s |
| fexperts + drafter tune (no q8) | 120/123 | /134, /145, /147 (all 4096) | 15.9, 15.8 tok/s |
| q8 + fexperts + drafter tune (full) | 120/123 | /10, /91, /145 | ~30 tok/s |

**The loss comes from fexperts, not the q8 KV.** q8 + drafter tune fails only the problem stock fails, on all 164
it is 161/164 vs 162/164 (one extra failure, in the 41-set, /32, which also fails on the bf16 baseline). Every
config with fexperts loses 2 of these 123. fexperts is numerically close to stock (~1e-4 relative) but greedy
trajectories that diverge run longer here and hit the 4096 limit. So the recommended default is **q8 attention +
drafter tune, ~27 tok/s at 256K**; fexperts (~30 tok/s) is opt-in (`serve_inkling_fast.sh fast`).

## Verdict on 50 tok/s at 256K

**Not reached. Measured, stable: ~27 tok/s at 256K with the accuracy-matched default (q8 + drafter tune), ~30 tok/s with fexperts added (28.5-32.5, mean 29.8 flat over the answer), up from 16.2
(stock oMLX with MTP) and 14.3 (stock, MTP off).** That is 1.65x / 1.84x stock end to end, with long-context
retrieval intact (256K needles 2/2). Accuracy: default config HumanEval 161/164 vs 162/164 for stock (122/123 =
stock on the attribution set), tool calls 6/10 vs 5/10; with fexperts 158/164 (a likely small loss); the drafter
tune alone changes no output.

Why 50 is out of reach without giving up accuracy or training (arithmetic on measured parts):
- 50 tok/s at the measured 1.73 tokens per cycle needs a 34.6 ms cycle. Today's is ~57 ms: a 51.7 ms R=2 verify
  forward plus a 5.2 ms drafter block.
- Even a free drafter leaves 51.7 ms -> 33 tok/s. The verify forward's floors: 8 global visits of q8 attention at
  ~1.9 ms each by bandwidth alone (15 ms; 21.8 ms today), routed experts ~9-10 ms (fexperts already runs at
  ~224 GB/s), and ~19 ms of small per-visit kernels across 48 layer visits that are latency-bound. Reaching 34.6 ms
  would need all three near their floors at once.
- More tokens per cycle needs a better drafter (training, excluded) or deeper drafts. Depth 2 gives 2.3 tokens per
  cycle; even if the R=3 attention cliff were removed (cycle ~69 ms, projection), that is ~33 tok/s.
- Lossy routes exist (4-bit KV, fewer experts, REAP pruning, skipping loop passes) but each costs accuracy, and
  REAP / top-k reductions already measured worse here (F report).

Realistic further headroom, lossless, each still to be built: R=3 attention without the cliff + depth 2 (~+10%,
projection), drafter layer fusion (~1-2 ms), fusing per-visit small kernels (several ms, large effort).
So the practical ceiling of this path is roughly 33-36 tok/s at 256K, not 50.

## Using it

Your server (port 8000) and OpenCode config were not touched. To run the optimized server:

```bash
scripts/serve_inkling_fast.sh        # default, port 8001: q8 + drafter tune
scripts/serve_inkling_fast.sh fast   # + fexperts
```

or inside your own oMLX setup: `envs/omlx/bin/python -I scripts/omlx_fast.py serve --model-dir models_omlx --port 8000`
(fexperts is off there by default; `OMLX_FX_EXPERTS=1` turns it on).

with these model settings for Inkling-2-Mini-oQ4e-mtp: `activation_fp16_enabled: true` (required; on bf16 the q8
path falls back to stock), `mtp_enabled: true`, `mtp_fixed_depth: 1`. Each patch has an off switch
(`OMLX_Q8_ATTN=0`, `OMLX_FX_EXPERTS=0`, `OMLX_DSPARK_FP16=0`, `OMLX_DSPARK_TRIM=0`, `OMLX_KV_STEP=256`).
If you want the q8 path's quality exposure at zero, `OMLX_Q8_ATTN=0 OMLX_FX_EXPERTS=0` keeps only the drafter
tune, which does not change outputs (stock + drafter tune: ~108 ms cycles, ~16 tok/s, projection, not measured).

`sudo sysctl iogpu.wired_limit_mb` (not run, needs your password): not needed for these numbers. The server
already applies a 55.7 GB Metal wired limit by itself, and MLX active memory stayed ~30 GB at 256K (system peak
~53 GB). Only worth trying if you run other GPU-heavy apps alongside it; its effect here is unmeasured.

Reproduce: `bench/kern/serve_bench.sh <label> mtp-fixed1 3 --q8-attn --fx-experts --dspark-tune --extra
'{"activation_fp16_enabled": true}'` (port 8010, warm 256K trace), `bench/kern/draftbench.py` (drafter block),
`bench/kern/vdiag.py` / `install_prof.py` (verify vs drafter split), `bench/needle_server.py`.

## oMLX 0.8.4 check (2026-11-26, afternoon) [measured]

Upstream v0.8.4 (same day) adds Inkling kernels: a long-context full-attention decode/verify kernel (`fused.long_decode_attention`,
**bf16 activations only**), fp16/bf16 verify attention tuned on M1 Max, and NVFP4 verify experts with an M1/M2 byte-table path.
Installed side by side: `src/omlx084` (git worktree at v0.8.4), `envs/omlx084` (mlx 0.32.5), own home `omlx_home084`
(own SSD prefix cache, capped at 30 GB). Bench scripts take `OMLX_ENV` / `OMLX_HOME_DIR` (defaults unchanged).
Same method as above: port 8010, `tracemixed_256k` warm, greedy, 1024 tokens, MTP fixed depth 1. Logs: `bench/results/night084.log`, `ab084.log`.

| Configuration | decode tok/s (trials) | median |
|---|---|---|
| A: 0.8.4 stock, fp16 | 16.07, 16.08, 16.73 | 16.1 |
| B: 0.8.4 stock, bf16 (new long-context kernel active) | 18.95, 17.29, 16.93 | 17.3 |
| D: 0.8.4 + drafter tune, fp16 | 17.85, 15.54, 16.11 | 16.1 |
| C: 0.8.4 + q8 attention + drafter tune, fp16 | 29.52, 26.48, 28.84 | 28.8 |
| A/B back to back, 0.8.3 + q8 + drafter tune | 29.07, 27.45, 26.36, 25.93, 26.08 | 26.4 (mean 27.0) |
| A/B back to back, 0.8.4 + q8 + drafter tune | 26.14, 26.10, 25.67, 26.56, 26.09 | 26.1 (mean 26.1) |

MTP acceptance is unchanged (1.69-1.79 tok/cycle on both). **Verdict: 0.8.4 is not faster here.** Stock 0.8.4 matches stock
0.8.3 (~16 tok/s); its bf16 long-context kernel gives ~17 (bf16 has no native ALU on M1); with our patches the two versions
tie (~26-27; C's first 28.8 median was run-to-run noise, the 5+5 A/B shows no gain). Our q8 MMA attention is still the
whole speedup. Default stays on 0.8.3; no accuracy run was needed. Cold 256K prefill on 0.8.4: 21 min (fp16), 25 min (bf16).

## Context-copy drafts on real OpenCode turns (2026-11-26) [measured + projection]

**Finding: copy drafting is enabled for Inkling but never fires in our config.** `inkling2/dspark.py` sets
`drafter.context_copy = True`, but with a DSpark drafter a copy is asked for `min(room, block)` tokens with
`block = depth = 1`, and `ContextCopy.propose` returns nothing when the limit is under 2. No server log of ours has a
`copy=` stat. (At depth 2 a copy must be exactly 2 tokens unless it is a verbatim wide copy.)

**Replay** (`bench/copy_sim.py`): 137 OpenCode sessions from the local OpenCode DB (mostly GPT-5.x agents; task mix,
not model, drives copy share), Inkling's tokenizer, oMLX's ContextCopy rules re-implemented exactly, other cycles as
depth-1 MTP (73% accept). Aggregates only: `bench/results/copy_sim.json`.

| Output kind | tokens | share emitted by copy cycles | tokens per copy cycle |
|---|---|---|---|
| tool-call JSON | 708K | 52% | 6.0 |
| edits (edit/write/apply_patch) | 1.16M | 34% | 5.9 |
| text | 393K | 23% | 6.1 |
| reasoning | 339K | 9% | 5.1 |

Nearly every copy is a 7-token draft (8-row verify). **Verify cost at 256K, q8 attention, in-process (`vc2.py`):**
R=1 50.5, R=2 55.9, R=4 96.3, R=8 155.5, R=16 733 ms (the q8 kernel covers up to 8 rows; 16 falls back to fp16).

**Projection** (normal cycle 64.6 ms as measured in the server, copy cycle = verify(R) + 3.5 ms host, no drafter):

| 8-row verify cost | all output | edits | tool calls |
|---|---|---|---|
| 155.5 ms (today) | **29.5 tok/s** | 29.5 | 31.4 |
| 130 ms | 30.8 | 30.9 | 33.8 |
| 110 ms | 32.0 | 32.0 | 35.9 |
| 90 ms | 33.2 | 33.2 | 38.3 |

vs 26.8 today. Allowing 15-token wide copies only helps if the q8 kernel covers 16 rows (29.6 projected; 28.0 with
today's fp16 fallback). So: enabling copies at depth 1 is worth ~+10% (lossless, verified drafts), and every ms cut
from the 8-row verify adds to it. Caveats: non-copy cycles are assumed to keep 1.73 tok/cycle (copyable spans are also
the ones MTP accepts best, so the real gain may be a bit lower); the sessions are not Inkling's own outputs.

### Depth-1 copy patch, end to end (2026-11-26 evening) [measured]

`bench/kern/install_copy.py` (`serve.py --copy-d1`): asks the copier for up to 7 tokens (8-row verify, inside the q8
kernel's range) and keeps any copy at least the block length; copies longer than the block take oMLX's existing
wide-copy verify path. A/B on patched 0.8.3 (q8 + drafter tune), port 8010, `bench/kern/copy_ab.sh`, logs
`bench/results/copy_ab.log`, `server_copy-{base,d1}.log`, outputs `bench/results/greedy_copy/`.

**Greedy outputs are byte-identical** with and without the patch on all three prompts (content + tool calls, sha256),
so the same tokens were produced and wall time compares directly:

| Prompt (fixed tail, greedy, 1024 tokens) | base: s / tok per cycle | copy: s / tok per cycle | copies accepted | speedup |
|---|---|---|---|---|
| clickrw_16k (file rewrite) | 26.5 s / 1.71 | 17.2 s / 6.13 | 823/826 in 118 cycles | 1.54x |
| traceedit_256k | 44.9 s / 1.96 | 27.8 s / 4.85 | 740/755 in 108 | **1.61x** |
| tracemixed_256k | 43.5 s / 1.81 | 36.0 s / 2.29 | 277/310 in 45 | 1.21x |

Warm speed trials (random tail per trial, so outputs differ and few copies fired: 11-31 copy cycles per answer):
traceedit_256k 27.16 vs 26.03 median, tracemixed_256k 25.81 vs 25.45, within run-to-run noise (stdev 0.3-1.6).
Backbone time per cycle on those low-copy answers is the same as the base (68-71 vs 66-72 ms), so the copier adds no
measurable overhead when nothing repeats. Verdict: lossless, no cost when text does not repeat, 1.2-1.6x when it does.
Now on by default in `scripts/serve_inkling_fast.sh` (`OMLX_COPY_D1=0` turns it off). Next lever: the 8-row verify
(155.5 ms) and a 16-row q8 kernel, which would let the 15-token verbatim copies through.

## 128K with the current default, and the 8-row verify (2026-11-26 night) [measured]

**128K end to end** (`bench/kern/bench128.sh`, q8 + drafter tune + depth-1 copy, warm x3, 1024 tokens, greedy):
tracemixed_128k 32.58, 41.01, 38.65 (median **38.7 tok/s**); traceedit_128k 38.35, 34.17, 33.25 (median **34.2**).
Peak memory ~48 GB (vs ~60 at 256K). So 128K runs ~1.3-1.45x faster than 256K (26-27).

**Where an 8-row verify goes at 256K** (`bench/kern/rowsplit.py`, one fresh process per stubbed component, since the
verify block is `mx.compile`d and keeps its first trace): full R2 61.9 / R8 154.8 ms; experts ~22.8 / **~56.7**;
global attention (q8) ~27.3 / **~53**; sliding attention ~9.5 / ~9.1; the rest ~36 at R8.

- Row-exact qmv row sharing (`install_rowshare.py`, shares weight passes from 4 rows on): R8 155.5 -> 149.5 ms, R4
  96.3 -> 94.7; adds no row differences beyond stock in `test_rowshare.py`. Worth ~+0.2 tok/s overall: not shipped.
- Copy length (re-simulated with these costs): max 4 / 5 / 7 tokens -> 29.6 / 29.8 / 29.8 tok/s projected. 7 stays.
- Ceiling of further 8-row work: attention's MMA floor ~4.1 ms/visit (vs 6.6 now, -20 ms), an exact expert kernel at
  fexperts' bandwidth (-~14 ms). R8 ~120 ms would project ~31 tok/s overall at 256K (vs ~29.8): each is hours of
  Metal work for ~+0.5-1 tok/s, so it stops here.
