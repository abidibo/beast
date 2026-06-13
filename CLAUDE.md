# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A from-scratch GGUF inference engine in C (no ggml, no BLAS; only libc + OpenMP + libcurl). Runs quantized llama/qwen2 models with AVX2/AVX-512-VNNI kernels, an optional CUDA backend, a `--chat` agent mode with a `web_search` tool (backed by SearXNG) and a `fetch_url` tool (downloads a page and extracts its article text), and an OpenAI/Anthropic-compatible API server (`--serve`). Not a git repository.

## Commands

```sh
make            # build ./beast (gcc, -O3 -march=native -fopenmp)
make test       # build + run kernel self-test (the only test suite)
make hello      # smoke test: greedy 32-token generation with the 0.5B model
make CUDA=1     # build with the CUDA backend (needs nvcc + GPU for -arch=native)
make clean
```

- There is one test binary (`run_tests` from `tests/test_kernels.c`); no finer-grained test selection exists. It validates, for every supported quant type, scalar fused dot vs dequantized reference and SIMD vs scalar, plus a `matmul()` smoke test.
- Quick manual runs: `./beast models/stories15M-q4_0.gguf -p "Once" -n 64` (fastest model), `./beast models/qwen2.5-0.5b-instruct-q4_k_m.gguf --chat`. `--info` dumps GGUF metadata.
- To test chat/tool-calling without a real SearXNG: `python3 tests/mock_searxng.py` (serves canned results on port 8899), then `./beast <model> --chat --searxng http://localhost:8899`.
- CUDA parity test (on a GPU machine): `./beast <model> --gpu-check` runs CPU and GPU forward side by side; expect full argmax agreement, max logit drift < 0.25. `--cpu` forces the CPU path in a CUDA build.
- **This dev machine has no NVIDIA GPU.** Compile-check CUDA code with the conda-installed nvcc: `make CUDA=1 NVCC=$HOME/.cache/cuda-tc/bin/nvcc CUDA_HOME=$HOME/.cache/cuda-tc NVCCFLAGS="-O3 -std=c++17 -arch=sm_86"` (links and runs here with CPU fallback; real GPU validation happens elsewhere).
- API server test: `./beast <model> --serve 8742 -t 0 &`, then curl `/v1/chat/completions` (OpenAI) or `/v1/messages` (Anthropic); both accept `"stream": true` (SSE).

## Architecture

All public interfaces live in the single header `src/beast.h`; each `.c` file is one module. Data flow:

1. `gguf.c` mmaps the file and exposes metadata KVs and a tensor table — tensor `data` pointers point into the mmap; **weights are never dequantized** (except small norm/bias vectors at load).
2. `model.c` binds tensors by name into `layer_weights`, allocates scratch + f32 KV cache, and runs the batched forward pass (RMSNorm, GQA attention, RoPE normal/NeoX, SwiGLU). `model_forward` dispatches to the CUDA backend when `m->gpu` is set, else `model_forward_cpu`; it takes up to `MAX_BATCH` (32) tokens; prefill micro-batches through `prefill()` in `main.c`.
3. `kernels.c` is the CPU hot path: activations get quantized once per matmul into int8 blocks (`acts` struct, lazily on first use — Q8B 32-elem blocks for `_0/_1` quants, Q8K 256-elem blocks with block sums for K-quants), then `matmul()` dispatches to fused int8 dot kernels. Every SIMD kernel has a scalar twin selected by `#ifdef` at compile time.
4. `cuda.cu` is the same design on the GPU: quantized weights uploaded as-is, on-GPU int8 activation quantization (SoA layout for alignment), `dp4a` block-dot device functions that mirror the scalar kernels one-to-one, plus fusions: RMSNorm+quant in one kernel, bias/residual in matmul epilogues, gate+up+SiLU in one kernel, attention as one flash-decoding (online softmax) kernel. K-quant blocks are processed in 64-element quarters so 4 lanes share a block (narrow rows would otherwise idle most of the warp). f32 KV cache in VRAM mirrors the CPU layout; only logits are copied back per step. Packed weight blocks are read via 16-bit loads (`ld32b2`) because block sizes (18/20/22/... bytes) leave ints misaligned.
5. `tokenizer.c` builds SPM or byte-level-BPE tokenizers from GGUF metadata. `chat.c` handles chat templates (ChatML/Llama-3, exported as `chat_fmt_msg`/`chat_fmt_open`/`chat_detect_template`), the agent loop, and Hermes `<tool_call>` JSON parsing; `server.c` implements the OpenAI/Anthropic HTTP API on raw sockets (single-threaded, serial requests, each request re-prefills from pos 0); `tools.c` is the libcurl client for both tools — the SearXNG `web_search` and `fetch_url` (a no-DOM, single-pass HTML-to-text extractor: an element stack drops boilerplate subtrees by tag and class/id blacklist, a content landmark `<article>`/`<main>` overrides inherited boilerplate, then per-block link-density filtering removes menus, with a plain tag-strip fallback when the smart pass yields too little); `json.c` is a minimal parser used by all three.

Quant block layouts live in `src/quants.h` (shared by `kernels.c`, `cuda.cu`, and the test, which still `#include`s `kernels.c` for the rest of its internals). If you add a quant type, update: the kernel + scalar twin in `kernels.c`, `ggml_type_supported`/`ggml_row_bytes`, `dequant_row`, `random_row` in the test, and in `cuda.cu` a `qtraits` entry, `bdot32`/`bdotk`, `dequant_block`, and the dispatch switches in `mmv`/`gateup`/`embed`.

## Gotchas

- Test tolerances are 1e-3/1e-4 because scalar/SIMD/reference sum floats in different orders — small mismatches are expected; don't tighten them.
- Threads default to **physical cores only**: SMT siblings contending for the vector units cost ~3x on the int8 kernels. Don't "fix" this to use all logical cores.
- The default system prompt in `src/chat.c` embeds two few-shot `<tool_call>` examples; they are what makes small Qwen models (0.5B/1.5B) call the tool reliably at temperature 0. Weakening that prompt regresses to refusals.
- The SearXNG instance must have `json` in `search.formats` (settings.yml), or every search returns an error page.
- BPE pretokenization is intentionally approximate (no full unicode-category regexes); edge-case token boundaries differing from HF tokenizers is a known, accepted limitation.
- Conversation history lives in the KV cache; chat turns never re-prefill the transcript. Logits are computed only for the last token of a batch. (The API server is the exception: stateless, re-prefills per request.)
- `-march=native` means the binary is build-machine specific; scalar fallbacks exist for everything. Same for `-arch=native` in the CUDA build.
- CPU and GPU activations quantize identically bit-for-bit (same amax/round-to-nearest-even); logit differences come only from float accumulation order, which is why `--gpu-check` can use a tight 0.25 absolute bound.
- CUDA kernels assume `head_dim <= 256` (checked at init, falls back to CPU) and 4 warps/block in `k_attn` (hardcoded merge step).
