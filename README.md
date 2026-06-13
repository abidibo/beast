# beast

A from-scratch inference engine for GGUF models in C — no ggml, no BLAS,
no dependencies beyond libc, OpenMP and libcurl. It runs quantized
Llama-family models at llama.cpp-class speeds on the CPU, has an optional
CUDA backend (`make CUDA=1`) that runs the whole forward pass on the GPU,
an agentic chat mode with a `web_search` tool backed by
[SearXNG](https://docs.searxng.org/), and an OpenAI/Anthropic-compatible
API server (`--serve`) so it can stand in for those APIs.

```
$ ./beast models/qwen2.5-1.5b-instruct-q4_k_m.gguf --chat

you> Who won the Nobel Prize in Physics in 2025?
[web_search: Nobel Prize in Physics 2025 winner]
The Nobel Prize in Physics 2025 was awarded to John Clarke, Michel H.
Devoret, and John M. Martinis for the discovery of macroscopic quantum
mechanical tunnelling and energy quantisation in an electric circuit.
```

## How it goes fast

The same techniques llama.cpp uses, reimplemented compactly:

- **Weights never get dequantized.** They stay in their GGUF block format,
  mmap'd and read in place.
- **Activations are quantized to int8 once per matmul group** (Q8 blocks
  with per-block scale and block sums), so the matmul inner loops are pure
  int8 dot products against the quantized weights — ~4x less memory traffic
  and far more work per instruction than dequantize-to-float.
- **AVX2 kernels** for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K built on
  `maddubs`/`madd`, switching to **AVX-512 VNNI** (`vpdpbusd`) where the CPU
  has it. F16 weights go through F16C. Every SIMD kernel has a scalar twin
  that doubles as its reference in the self-test (`make test`).
- **Batched prefill**: prompt tokens run through the network in
  micro-batches of 32 with the token loop *inside* the row loop, so each
  weight row loaded from RAM is reused 32 times. Prompts process several
  times faster than token-by-token decoding.
- **OpenMP across matmul rows and attention heads**, defaulting to physical
  cores only — SMT siblings fighting over the vector units costs ~3x on the
  int8 kernels.
- Logits are computed for the last token of a batch only; K/V projections
  write straight into the cache; conversation history lives in the KV cache
  so chat turns never re-prefill the transcript.

Measured on an i7-1185G7 (4 cores, AVX-512 VNNI):

| model | decode | prefill |
|---|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M | ~58 tok/s | ~95 tok/s |
| Qwen2.5-1.5B-Instruct Q4_K_M | ~24 tok/s | — |
| stories15M Q4_0 | ~180 tok/s | — |

## What it supports

- **Formats**: GGUF v2/v3, little-endian
- **Quantizations**: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K,
  Q6_K (i.e. all the common `q4_0`/`q8_0`/`*_K_M`/`*_K_S` files; IQ/i-quants
  are not supported)
- **Architectures**: `llama` (Llama 2/3, TinyLlama, SmolLM2, stories…) and
  `qwen2` (Qwen2/2.5) — RMSNorm, RoPE (normal and NeoX), GQA, SwiGLU,
  QKV bias, tied embeddings
- **Tokenizers**: SentencePiece and byte-level BPE, read from the GGUF
  metadata, with special-token aware encoding
- **Chat templates**: ChatML and Llama-3, detected from the GGUF; tool
  calling uses the Hermes `<tool_call>` JSON convention (what Qwen models
  are trained on)

## Build

```sh
make            # produces ./beast   (needs gcc, OpenMP, libcurl)
make test       # kernel self-test: scalar vs SIMD vs dequant reference
make CUDA=1     # adds the CUDA backend (needs nvcc + an NVIDIA GPU)
```

`-march=native` is on by default; the binary uses whatever SIMD the build
machine has (AVX2/FMA/F16C/AVX-512 VNNI), with scalar fallbacks elsewhere.
The CUDA build similarly uses `-arch=native`, so build on the machine with
the GPU. Set `CUDA_HOME` if the toolkit is not in `/usr/local/cuda`.

### CUDA backend

The GPU path mirrors the CPU design: weights stay in their GGUF block
format in VRAM (never dequantized), activations are quantized to int8 on
the GPU, and the matmuls run as `dp4a` integer dot products. RMSNorm and
activation quantization are fused into one kernel, bias/residual adds into
the matmul epilogues, the FFN gate/up matmuls + SiLU into one kernel, and
attention is a single flash-decoding kernel (online softmax, no score
buffer). Only the final logits cross PCIe each token.

A CUDA build uses the GPU automatically (falling back to CPU when there is
none); `--cpu` forces the CPU path. After building on a new machine run

```sh
./beast model.gguf --gpu-check
```

which feeds the same tokens through both backends and compares logits —
integer math is exact on both sides, so it should report argmax agreement
on every step and a max logit drift well under 0.25. Needs `head_dim <= 256`
(all supported models qualify); requires dp4a (sm_61+, Pascal or newer) for
full speed.

## Use

```sh
# grab a model
curl -LO https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf

./beast qwen2.5-1.5b-instruct-q4_k_m.gguf --info        # inspect
./beast qwen2.5-1.5b-instruct-q4_k_m.gguf -p "..." -n 256   # raw completion
./beast qwen2.5-1.5b-instruct-q4_k_m.gguf --chat        # chat + web search
./beast qwen2.5-1.5b-instruct-q4_k_m.gguf --serve 8080  # API server
```

Options: `-t` temperature (0 = greedy), `-k` top-k, `-P` top-p, `-m` min-p,
`-s` seed, `-c` context length, `-j` threads, `--system` system prompt,
`--searxng` SearXNG base URL.

Chat mode enables bracketed paste: you can paste multi-line text at the
`you>` prompt and the embedded newlines become part of the message — only
pressing Enter yourself submits it.

### API server

`--serve <port>` starts an HTTP server speaking both common LLM APIs, so
existing clients and SDKs work by changing only the base URL:

- **OpenAI**: `POST /v1/chat/completions` (plus `GET /v1/models`)
- **Anthropic**: `POST /v1/messages`

Both support SSE streaming (`"stream": true`), `temperature`/`top_p`
(`top_k` on the Anthropic route), `max_tokens`, and stop sequences —
streamed text is held back just enough that a partial stop marker is never
emitted. The `model` field and auth headers are accepted and ignored; usage
token counts are reported. Requests are served one at a time (one model,
one KV cache); each request re-prefills its prompt from scratch. Binds
`127.0.0.1` by default, `--host 0.0.0.0` exposes it.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")

from anthropic import Anthropic
client = Anthropic(base_url="http://localhost:8080", api_key="none")
```

### Web search

Chat mode exposes one tool, `web_search`, executed against a SearXNG
instance (`--searxng URL` or `$SEARXNG_URL`, default
`http://localhost:8888`). The instance must allow the JSON API — in
`searxng/settings.yml`:

```yaml
search:
  formats:
    - html
    - json
```

A quick local instance:

```sh
docker run -d -p 8888:8080 searxng/searxng
```

When the model emits `<tool_call>{"name":"web_search","arguments":{"query":
…}}</tool_call>`, beast runs the query, feeds the top results back as a
tool response, and the model answers from them (up to 3 searches per user
turn). Qwen2.5-Instruct (1.5B+, and usually 0.5B) calls the tool unprompted
for current-events questions; the built-in system prompt contains few-shot
examples that make this reliable even at temperature 0.

## Source layout

| file | what's in it |
|---|---|
| `src/gguf.c` | GGUF v2/v3 parser, metadata KV store, tensor table, mmap |
| `src/quants.h` | GGUF block layouts shared by CPU, CUDA and the test |
| `src/kernels.c` | f16 table, int8 activation quantization, scalar + AVX2/VNNI fused dot kernels, batched matmul |
| `src/cuda.cu` | CUDA backend: dp4a dot kernels, fused norm/quant/FFN, flash-decoding attention |
| `src/tokenizer.c` | SentencePiece + byte-level BPE, special-token handling |
| `src/model.c` | weight binding, batched forward pass, GQA attention, RoPE |
| `src/main.c` | CLI, sampler (temperature/top-k/top-p/min-p), timing, --gpu-check |
| `src/chat.c` | chat templates, agent loop, tool-call parsing |
| `src/server.c` | OpenAI + Anthropic compatible HTTP API, SSE streaming |
| `src/tools.c` | SearXNG client (libcurl) |
| `src/json.c` | minimal JSON parser |
| `tests/test_kernels.c` | kernel self-test over random quantized data |

## Known limitations

- BPE pretokenization approximates the model-specific regexes (word /
  digit / punctuation / whitespace runs instead of full unicode-category
  rules). Token boundaries can differ from HF tokenizers on edge cases;
  output quality is unaffected in practice.
- KV cache is f32 (simple, but 2x the memory of llama.cpp's f16 default);
  default runtime context is capped at 4096 — raise with `-c` up to the
  model's training context.
- No i-quants (IQ2/IQ3/…), no multimodal — by design.
- Single mmap'd file only (no split GGUFs).
- CUDA: full offload only (no CPU/GPU layer split), f32 KV cache on the
  GPU too, single GPU, no CUDA graphs yet. The API server does not expose
  tool calling — clients are expected to run their own tool loops.
