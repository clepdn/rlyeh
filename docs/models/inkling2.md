# Inkling 2 Mini

The `inkling2` runtime accepts the original-layout `Inkling-2-Mini-UD-Q4_K_M.gguf`
(`general.architecture=inkling2`). Pass the GGUF **file** to `--model`. The
mainline `inkling2_loop` export is a different checkpoint layout and is not
accepted. The runtime is text-only and runs on one SM75-or-newer CUDA GPU.

```sh
cmake -S . -B build-inkling2 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_INKLING2_CUDA=ON \
  -DSTRATA_INKLING2_CUDA_ARCHITECTURES=75
cmake --build build-inkling2 --parallel 4 --target strata-chat strata-server

M="$HOME/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf"
./build-inkling2/strata-chat --model "$M" --model-type inkling2 --devices 0 \
  --max-new 80 --reasoning-effort minimal \
  --prompt 'What is the capital of France? Answer in one sentence.'
./build-inkling2/strata-server --model "$M" --model-type inkling2 \
  --model-id inkling2 --devices 0 --host 127.0.0.1 --port 8080
```

The build needs a CUDA toolkit and compatible host compiler. The shared CUDA
backend is not needed. Both programs use the BPE tokenizer from the GGUF and
render the native chat template. The HTTP server exposes the same tokenizer
for `/v1/tokenize` and logprobs. Reasoning effort accepts `none`, `minimal`,
`low`, `medium`, `high`, `xhigh`, or `max`; omitted uses the checkpoint template's
default. Images are not supported by this runtime.

### OpenAI tool calling

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model":"inkling2", "max_tokens":72, "temperature":0, "reasoning_effort":"none",
    "messages":[{"role":"user","content":"What is the current temperature in Paris? Use get_weather."}],
    "tools":[{"type":"function","function":{"name":"get_weather",
      "description":"Get the current temperature in Celsius in a city.",
      "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
    "tool_choice":"auto"
  }'
```

The client can replay the returned assistant message and append a `tool`
message with the returned `tool_call_id` to get a final answer. Set
`"stream":true` for SSE tool deltas; by default, a turn can return multiple
calls. For named and required choices and malformed arguments, see
[server tool calling](../server.md#tool-calling).

## Placement and measurements

The embeddings, head and attention/loop weights are resident in VRAM in their
checkpoint formats. Expert matrices are copied once into mapped pinned RAM
(13.76 GiB); at inference the CUDA projections read selected rows directly over
PCIe, not from the checkpoint. There is no VRAM expert cache. Available host
RAM must be large enough to pin all expert matrices. The generic dry-run
placement planner does not plan this model; the runtime reports its allocations
at load. Requests start a fresh sequence; prefill runs in chunks (default 32,
controlled by `--prefill-page-tokens`), and the 48 visit-specific FP16 KV and
FP32 conv histories persist through decode. Context capacity is fixed at load.

On an RTX 2080 SUPER (8 GiB, SM75), context capacity 1088, 32-token prefill
chunks, warm weights/kernels: 1024-token prefill at **5.91 tok/s** and the next
32 one-token forwards at **5.67 tok/s**, with about **1.91 GiB** reserved for the
runtime and weights (excluding the CUDA context). These measurements use repeated
`code-prefix` tokens for prefill and greedy continuation for decode. Of device
stream time, attention was 3.1% prefill / 3.9% decode, MoE was 96.7% / 93.4%,
and other work was 0.3% / 2.7%. The projections alone, including their mapped
expert reads, accounted for 96.6% / 92.9% respectively. Host expert transfer and
compute overlap inside those projection kernels; no separately timed H2D copy
occurs in this path.

## Regression fixtures

Set `STRATA_INKLING2_GGUF` and `STRATA_INKLING2_ACTIVATIONS` to the checkpoint
and the pinned `rlyeh-ref/activations` tree and run CTest in the CUDA build.
The runtime test checks prefill and 31 additional logits rows under the fixed
reference history, not under an independently diverging greedy trajectory.
The reference CPU build rounds activations before quantized matmuls; SM75
keeps the FP32 activations. The SM75 test uses the following maximum absolute
logit error caps against those CPU goldens:

| Prompt | Prefill measured / cap | Decode measured / cap | Top-1 mismatch (step; CPU margin) |
| --- | ---: | ---: | --- |
| `one-token` | 0.262 / 0.30 | 1.296 / 1.45 | none |
| `short-fact` | 1.286 / 1.40 | 2.037 / 2.25 | 3; 0.00768 |
| `code-prefix` | 0.235 / 0.30 | 3.431 / 3.60 | 14; 0.04040 |

The test also checks residual-stream nodes before/after the loop transitions
and verifies that reset followed by partitioned prefill preserves the sequence.
A separate test compares all 48 residual streams plus the prefill and first
decode logits against the in-tree FP32 CPU reference with matching FP16 KV,
without llama.cpp's activation rounding.
