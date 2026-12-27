# Sqush

<img alt="Sqush: Qwen4-35B-A3B at 262k context, 178 tok/s, 23.2 GB peak VRAM, image input" src="docs/img/hero.svg">

[![CI](https://github.com/davidemodolo/Sqush/actions/workflows/ci.yml/badge.svg)](https://github.com/davidemodolo/Sqush/actions/workflows/ci.yml)

Sqush runs Qwen4-35B-A3B, a 35B mixture-of-experts model, on a single 24 GB consumer GPU at its
full 262k context, with image input and MTP speculative decoding. It is a patched llama.cpp server
with an OpenAI-compatible API, set up for [opencode](https://opencode.ai) and usable from any
OpenAI client. Tested on an RTX 3090.

- **The full context in 24 GB**: the KV cache starts at f16 and is quantized to q8_0, then q4_0,
  as the chat grows ([dynamic KV cache quantization](#dynamic-kv-cache-quantization)).
- **Fast**: ~178 tok/s on short prompts, ~119 tok/s at 100k, with the model's own MTP head.
- **Images**: the vision projector is on by default.
- **One command to install**: model download, build for the local GPU, opencode registration.
- **~8 GB GPUs**: Qwen3.8-27B in 1-bit with a 96k context, see [1-bit mode](#1-bit-mode-qwen38-27b).

## Requirements

- Linux x86_64 with an NVIDIA GPU: 24 GB of VRAM, or ~8 GB for the 1-bit variant.
- 32 GB of RAM for Qwen4: its engram table (~11.5 GB) is read from RAM/SSD instead of VRAM.
- NVIDIA driver and CUDA toolkit (`nvcc`, e.g. `sudo apt install nvidia-cuda-toolkit`).
- `git`, `curl`, `python3`, and `jq` to register the models in opencode.
- ~33 GB of disk for Qwen4 (~6 GB for 1-bit) plus ~2 GB for the build. The prompt cache uses up
  to 16 GB of RAM (4 GB in 1-bit mode, see `CACHE_RAM`).

cmake and ninja are downloaded into `tools/` when not installed. `install.sh` also installs the
[llama.app](https://llama.app) CLI in `~/.local/bin`, used only to download the model. The Q8_0
vision projector comes from `ggml-org/Qwen4-35B-A3B-GGUF` (`MMPROJ_URL`).

## Setup

```bash
git clone https://github.com/davidemodolo/Sqush.git && cd Sqush
./install.sh
```

It asks for each setting with a suggestion detected from the machine (variant from the GPU memory,
model directory, port, opencode config) and saves the server settings in `config.env`. Set a
variable in the environment to skip its question, e.g. `VARIANT=1bit ./install.sh` for ~8 GB VRAM
laptops. Non-interactive runs take the suggestions. Re-run it anytime to update.

Upgrading: `git pull` and run `./install.sh` again. It rebuilds llama-server with the new patches
and leaves one opencode entry for the installed model, removing the old ones (`qwen3.8-27b`,
`qwen3.8-27b-vision`, `qwen4-35b-a3b-vision`). Model files no longer used can be deleted by hand
from `models/`.

### Setup with a coding agent

To let a coding agent (opencode, Claude Code, Codex, ...) do the setup, give it this prompt:

```text
Set up Sqush (https://github.com/davidemodolo/Sqush) on this machine: a patched llama.cpp
server that runs Qwen4-35B-A3B (or Qwen3.8-27B 1-bit on small GPUs) locally as an
OpenAI-compatible API.

1. Clone the repo (skip if already inside it) and read README.md before doing anything else.
2. Check the requirements: Linux x86_64, an NVIDIA GPU (nvidia-smi), the CUDA toolkit (nvcc),
   git, curl, python3, jq, ~35 GB of free disk, 32 GB of RAM for qwen4. List what is missing
   and ask me before installing anything with sudo or the package manager.
3. Pick the variant from the GPU memory: VARIANT=qwen4 with ~24 GB of VRAM, VARIANT=1bit with
   ~8-20 GB. Below that, stop and tell me.
4. Run ./install.sh non-interactively with the variant set in the environment, e.g.
   VARIANT=qwen4 ./install.sh < /dev/null. It downloads ~33 GB and builds llama.cpp, so it can
   take a while; if it fails, read the error, fix the cause and run it again.
5. Start ./serve.sh in the background, wait until GET http://127.0.0.1:<PORT>/v1/models answers
   (PORT is in config.env), then send one short chat completion and check the reply.
6. Report the variant, the port, the opencode model ids and how to start and stop the server.

Do not set up remote access (remote/) unless I ask, and do not change the files in patches/.
```

## Run

```bash
./serve.sh            # Qwen4-35B-A3B with image input and MTP (~23.2 GB VRAM peak; close other GPU apps)
./serve.sh --no-vision  # text only (~0.7 GB less VRAM)
./serve.sh --1bit     # Qwen3.8-27B 1-bit, laptop mode (the default after VARIANT=1bit ./install.sh)
./serve.sh --kv-static  # plain q4_0 KV cache instead of dynamic quantization (no MTP)
KV_TYPE=q8_0 CTX=131072 ./serve.sh --kv-static  # another static KV type
```

API: `http://127.0.0.1:8080/v1` by default.
In opencode the model is `sqush/qwen4-35b-a3b`, or `sqush/qwen3.8-27b-1bit` after a 1-bit install;
`opencode.json` is an example of the provider block `install.sh` writes. The server answers only to
the model it serves: a request for another model id gets a 400 error that names the served one, and
with `--no-vision` a request with an image gets an error.
All tuning knobs (context, ports, stages, cache sizes) are env vars listed at the top of `serve.sh`;
the environment overrides `config.env`.

## Dynamic KV cache quantization

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/stages-dark.svg">
  <img alt="KV cache stages in one chat: f16 up to ~70k tokens, q8_0 up to ~135k, q4_0 up to 262k; MTP on until ~135k" src="docs/img/stages-light.svg">
</picture>

The KV memory is sized for q4_0 at the full context. The cache starts at full precision and is
converted to a smaller type when it runs out of room:

| Stage | Holds up to (262k ctx) |
|-------|------------------------|
| f16   | ~74k tokens            |
| q8_0  | ~139k tokens           |
| q4_0  | 262k tokens            |

- Each conversion pauses generation once (~1 s with Qwen4 at 262k); it runs on the
  CPU, multi-threaded.
- When the cache empties out (new session, subagent) it goes back to f16. Tokens that were
  already converted keep the lower precision.
- Idle sessions are kept in a 16 GB RAM prompt cache (`CACHE_RAM`) together with their stage,
  so switching back to a session (e.g. main agent after a subagent) restores it in a second
  instead of reprocessing it.

## Qwen4-35B-A3B

`./serve.sh` runs `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` (two files, ~32 GB). If the files were
downloaded by hand anywhere under `models/`, it uses them as they are. The engram table
(`per_layer_token_embd`, ~11.5 GB) stays off the GPU and is read lazily
(`--lazy-mode on -ot per_layer_token_embd=CPU`), so the model fits in 24 GB at the full 262k
context with the dynamic KV quantization, vision and MTP. Peak VRAM is ~23.2 GB.

MTP (the model's multi-token prediction head, `SPEC_TYPE=draft-mtp`) drafts 2 tokens per step. It
runs in the f16 and q8_0 stages, up to ~135k tokens at 262k context. When the cache converts to
q4_0, the server frees the draft compute buffers and suspends MTP, so the q4_0 compute buffers fit;
MTP comes back when the cache returns to f16 (new session). The draft runs with a 32-token ubatch
(`SPEC_UBATCH`) to save ~370 MB, at the cost of ~15% prompt speed while MTP is on.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img alt="Generation speed: 178 vs 120 tok/s at 2k, 119 vs 68 at 100k, 47 vs 47 at 187k" src="docs/img/speed-light.svg">
</picture>

Measured on an RTX 3090, default server (vision + MTP), 600-token code answer:

| Prompt | KV stage | MTP | Prompt tok/s | Gen tok/s | Gen tok/s without MTP |
|--------|----------|-----|--------------|-----------|-----------------------|
| 2k     | f16      | on  | ~2500        | ~178      | ~120 |
| 100k   | q8_0     | on  | ~2850        | ~118      | ~68  |
| 187k   | q4_0     | suspended | ~2750  | ~47       | ~47  |
| 250k + image | q4_0 | suspended | -    | ~38       | -    |

The image at the start of the 250k prompt is recalled (`bench/vision_needle.py`).

- The indexer cache of the sparse attention layers (QSA, it picks the blocks each token attends
  to) stays at q4_0 for the whole session. Only the attention KV goes through the stages.
- Vision: the Q8_0 projector (0.6 GB), with images capped at 1024 tokens (`IMAGE_MAX_TOKENS`).
  An image takes ~0.3 s to encode. `--no-vision` leaves it out.

## 1-bit mode (Qwen3.8-27B)

`./serve.sh --1bit` (the default after `VARIANT=1bit ./install.sh`) runs
`unsloth/Qwen3.8-27B-GGUF:UD-IQ1_S` (one file, ~6 GB) for GPUs with ~8 GB of VRAM: 96k context
(`ONEBIT_CTX`), no MTP, no vision, same dynamic KV quantization.

Measured on an RTX 3090 (the server uses ~7.7 GB at rest, ~8.4 GB at peak):

| Prompt | Prompt tok/s | Gen tok/s | Recall of a key at the start |
|--------|--------------|-----------|------------------------------|
| 3.6k   | ~1100        | ~58       | yes |
| 86k (through both conversions) | ~840 | ~31 | yes |

## Patches

`build.sh` fetches llama.cpp `74e7f44` into `llama.cpp/`, applies every file in `patches/` and builds
`llama.cpp/build/bin/llama-server` for the local GPU.

| Patch | Change |
|-------|--------|
| `dynamic-kv-quant.patch` | the dynamic KV cache quantization above, the MTP suspension in its last stage (`--spec-suspend-last-stage`) and `--strict-model` (reject requests for another model id) |
| `grammar-repetition-limit.patch` | raises the grammar repetition limit from 2000 to 8192, so grammars with larger repetition counts are accepted |

To change them: edit the sources in `llama.cpp/`, then

```bash
git -C llama.cpp diff -- . ':(exclude)src/llama-grammar.cpp' > patches/dynamic-kv-quant.patch
git -C llama.cpp diff -- src/llama-grammar.cpp > patches/grammar-repetition-limit.patch
./build.sh
```

## Remote access

The setup above serves the model on this machine only. To run it as a headless server reachable
from other devices over Tailscale, see [remote/README.md](remote/README.md).

## Tests

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push and pull request,
without a GPU or the real models:

| Test | What it checks |
|------|----------------|
| `tests/test_serve.sh` | the llama-server command `serve.sh` builds for every mode (default, `--no-vision`, `--kv-static`, `--1bit` and its VRAM check), with fake models |
| `tests/test_install.sh` | `install.sh` non-interactive: `config.env` and the opencode entries, switching between variants |
| `tests/check_patches.sh` | the patches apply on the pinned llama.cpp; with `BUILD=1` a CPU-only build knows the patched options |
| `tests/tiny_server_test.sh` | a CPU llama-server with a 19 MB toy model goes through f16 → q8_0 → q4_0 → f16 and rejects other model ids |

On a machine with the GPU and the models, before a release:

```bash
tests/gpu_smoke.sh               # starts ./serve.sh on port 18080: model id, answer, image, wrong id
tests/gpu_smoke.sh --1bit        # same for the ~8 GB pipeline (also --no-vision, --kv-static)
LONG=1 tests/gpu_smoke.sh        # plus a ~200k-token prompt: KV stages, MTP suspension, recall
```

## Website

[davidemodolo.github.io/Sqush](https://davidemodolo.github.io/Sqush/) is the content of `site/`: plain
HTML, CSS and JavaScript, no build step. Open `site/index.html` to work on it; pushes to `main` publish it.

## Benchmarks

Run against a live server; the port comes from `config.env` (`BENCH_HOST` overrides the URL):

| Script | What it checks |
|--------|----------------|
| `bench/kv_stage_test.py` | prefill/decode speed over a long prompt |
| `bench/needle_test.py` | recall of a key at the start of a long prompt (`--reps 560` ≈ 200k tokens) |
| `bench/vision_needle.py` | recall of an image at the start of a long prompt (needs vision, Pillow) |
| `bench/subagent_test.py` | main agent → subagent → main agent: f16 restore + RAM prompt cache |
| `bench/kv_quality.py` | how far the predictions drift from an f16 KV cache (KL divergence), per server configuration |
| `bench/plots.py` | renders the README images in `docs/img/` from the numbers in the script (needs matplotlib and the Lato font) |
