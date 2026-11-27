# Inkling-2-Mini at 256K on a MacBook, for OpenCode

Run **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (26.4B-parameter looped MoE, 3.4B active) locally on an Apple Silicon Mac with a 256K context window, and use it as the model behind [OpenCode](https://opencode.ai).

This repo does not contain model weights. It contains a launcher plus four runtime patches for [oMLX](https://github.com/jundot/omlx) that make long-context decoding about **1.7x faster** than stock oMLX on an M1 Max, without changing the model or retraining anything.

## Results

Measured on a MacBook Pro 14" with an **M1 Max (24-core GPU), 64 GB**, through the oMLX server. These are mean end-to-end decode rates for the whole answer (not peaks), greedy sampling, 1024 output tokens, with a warm prefix cache.

| Context | Stock oMLX (MTP on) | This repo (default) | This repo (`--fast`) |
|---|---|---|---|
| 256K | 16.2 tok/s | **~27 tok/s** | ~30 tok/s |
| 128K | not measured | **38.7 tok/s** (mixed turns), **34.2 tok/s** (edit turns) | not measured |

- Turns that re-emit text already in the context (file edits, tool-call JSON) run 1.2x to 1.6x faster thanks to the depth-1 context-copy patch. Output is byte-identical with and without it.
- Long-context retrieval still works: 2/2 needles found at 262,132 prompt tokens.
- Accuracy: HumanEval 161/164 against 162/164 for stock oMLX. `--fast` is opt-in because it lost 2 of 123 problems in the attribution run.
- Memory: about 48 GB peak at 128K, about 60 GB system peak at 256K.
- A cold 256K prefill takes about 30 minutes; after that the SSD prefix cache brings time-to-first-token to a few seconds.

I was aiming for 50 tok/s at 256K and did not reach it. The measured ceiling of this approach is roughly 33-36 tok/s. The full write-up, the failed ideas and the accuracy tables are in [`docs/benchmarks.md`](docs/benchmarks.md).

## What the patches do

All five are runtime monkey-patches in [`patches/`](patches/); oMLX's source is never modified.

| Patch | Effect |
|---|---|
| `install_q8.py` | 8-bit KV shadow plus a Metal MMA attention kernel for the 8 global-attention visits per token. This is the main speedup. |
| `install_dspark.py` | Runs the bundled DSpark drafter in fp16 and computes its LM head only on the rows that can be proposed. Changes speed, never output. |
| `install_copy.py` | Lets oMLX's context-copy drafts fire at MTP depth 1 (up to 7 tokens). Every draft is still verified. |
| `install_fx.py` | NVFP4 expert kernel. Off by default, enabled with `--fast`. |
| `install_wipe.py` | Deletes oMLX's SSD prefix cache whenever the model unloads, and at server start and exit. On by default, `--keep-cache` turns it off. |

## Requirements

- Apple Silicon Mac. Tested on M1 Max with 64 GB. 128K context needs roughly 48 GB free; 256K needs about 60 GB.
- Python 3.11 to 3.13, git, and about 20 GB of disk (16.8 GB of weights plus the environment).
- [OpenCode](https://opencode.ai) installed.

## Quick start

```bash
git clone <this repo> inkling-opencode
cd inkling-opencode
scripts/setup.sh              # venv + pinned oMLX 0.8.3 + model download (16.8 GB)
.venv/bin/python serve.py     # serves on http://127.0.0.1:8001
```

`serve.py` writes the model settings the patches were measured with (256K window, fp16 activations, MTP fixed depth 1, 16K max output) and starts oMLX with the patches installed. Leave it running in a terminal.

Check it is up:

```bash
curl http://127.0.0.1:8001/v1/models
```

## Load it into OpenCode

OpenCode talks to oMLX through its OpenAI-compatible endpoint. Add this provider to your OpenCode config. This repo ships it as [`opencode/opencode.json`](opencode/opencode.json).

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "inkling": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Inkling 2 Mini 256K (local, patched oMLX)",
      "options": {
        "baseURL": "http://127.0.0.1:8001/v1",
        "timeout": false,
        "chunkTimeout": 1800000
      },
      "models": {
        "Inkling-2-Mini-oQ4e-mtp": {
          "name": "Inkling 2 Mini oQ4e MTP (256K)",
          "reasoning": true,
          "tool_call": true,
          "limit": { "context": 262144, "output": 32768 }
        }
      }
    }
  },
  "model": "inkling/Inkling-2-Mini-oQ4e-mtp"
}
```

Pick one of these ways to use it:

1. **Globally.** Merge the `provider.inkling` block (and optionally the `model` line) into `~/.config/opencode/opencode.json`. Keep your other providers.
2. **Per project.** Copy the file to `opencode.json` in the project root.
3. **One-off.** `OPENCODE_CONFIG=/path/to/inkling-opencode/opencode/opencode.json opencode`

Then select the model inside OpenCode with `/models` (it appears as "Inkling 2 Mini oQ4e MTP (256K)"), or start it directly:

```bash
opencode run -m inkling/Inkling-2-Mini-oQ4e-mtp "Reply with exactly: pong"
```

Notes:

- `"timeout": false` and the large `chunkTimeout` are deliberate. A long prompt can spend minutes in prefill before the first token arrives, and OpenCode would otherwise give up.
- The model id must match the model directory name, `Inkling-2-Mini-oQ4e-mtp`.
- The server runs on **8001** so it does not collide with a regular oMLX app on 8000. Change it with `--port` and update `baseURL` to match.
- If you turned on an API key in oMLX, add `"apiKey": "<your key>"` under `options`. Never commit that key.

## Options

```bash
.venv/bin/python serve.py --fast       # + NVFP4 expert kernel (~+3 tok/s at 256K, small accuracy cost)
.venv/bin/python serve.py --no-copy    # turn the depth-1 context copy off
.venv/bin/python serve.py --port 8002
.venv/bin/python serve.py --dry-run    # print what it would run
```

Paths can be overridden with `INKLING_PYTHON`, `INKLING_MODELS` and `INKLING_HOME`. Each patch also has an environment switch: `OMLX_Q8_ATTN=0`, `OMLX_FX_EXPERTS=1`, `OMLX_DSPARK_FP16=0`, `OMLX_DSPARK_TRIM=0`, `OMLX_KV_STEP=256`, `OMLX_COPY_D1=0`.

### Disk cache

oMLX stores KV blocks of long prompts on disk (`home/cache`) so later turns skip re-prefill. At 256K that grows to tens of GB, so by default this repo **deletes the cache whenever the model unloads** (idle timeout, manual unload) and when the server starts or exits. While the model is loaded the cache is kept, so turns inside one session stay fast.

The cost: after an unload, the next long prompt is prefilled from scratch (about 30 minutes at 256K on an M1 Max). If you would rather keep the cache and pay with disk, run `python serve.py --keep-cache`. The patch only ever empties a directory named `cache`; the directory itself is kept.

### Output length

`--max-tokens` (default 32768) is only the server's default when a client sends no limit. OpenCode sends its own `limit.output` from the config above, which takes precedence, so raise both together if you want longer answers. The hard limit is that prompt plus output must fit in the 262,144-token window. At ~27 tok/s, 32K tokens of output is about 20 minutes.

### Tips

- Memory-hungry? Unload the model after idle time with oMLX's `idle_timeout_seconds` setting in `home/settings.json` (600 reloads in about 6-9 seconds).
- If you run other GPU-heavy apps at the same time, raising the Metal wired limit can help: `sudo sysctl iogpu.wired_limit_mb=60293`. This is optional and its effect on speed was not measured.

## Repository layout

```
serve.py            launcher (settings + patches + oMLX)
patches/            the runtime patches and the Metal kernels they use
opencode/           OpenCode provider config
scripts/setup.sh    environment + model download
docs/benchmarks.md  full measurements, failed ideas, accuracy tables
```

## Status and limits

- The launcher and the OpenCode config were tested end to end on the author's M1 Max (server started, model listed, `opencode run` answered).
- `scripts/setup.sh` was written from the author's working install but was not re-run from a clean machine. If a step fails, install oMLX at commit `e1c1b368cf6b281f93383748c55c600cbc665fd4` and download the model manually.
- The patches target oMLX 0.8.3 internals. oMLX 0.8.4 was tested and was not faster here, so the pin stays at 0.8.3. Other versions may break the patches.
- The q8 path needs fp16 activations. With bf16 it silently falls back to stock speed.
- Numbers are for an M1 Max. Other chips have different bandwidth and MMA throughput.

## Credits and license

- [oMLX](https://github.com/jundot/omlx) (Apache-2.0) is the server being patched.
- [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines (Apache-2.0), quantized to oQ4e with an MTP draft in [mlx-community/Inkling-2-Mini-oQ4e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp).
- This repo is released under the Apache License 2.0, see [LICENSE](LICENSE).
