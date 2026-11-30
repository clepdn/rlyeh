# 4x RTX 2080 Ti 22 GB deployment (vast.ai)

One Inkling 2 Mini replica per GPU, one OpenAI-compatible endpoint in front.
The offer this was written for: 4x RTX 2080 Ti 22 GB (SM75, ~463 GB/s each),
PCIe 3.0 x16, Xeon E5-2673 v4 (AVX2, no AVX-512), 129 GB RAM, NVMe, ~300 Mbps
net, an nvidia/cuda devel container with no nix. Nothing here needs nix, python
packages, or anything outside apt and the CUDA toolkit the image ships.

The arithmetic that decides the shape: each replica holds the 1.24 GiB spine,
13.76 GiB of expert records and its KV. With `STRATA_INKLING2_VRAM_EXPERTS=auto`
(the default) the expert records live in VRAM on a 22 GB card, so a replica pins
only the 0.46 GiB embedding table and four replicas pin 1.9 GiB of host RAM
instead of 55 GiB.

## 0. Machine

```bash
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader
# 0, NVIDIA GeForce RTX 2080 Ti, 22528 MiB, 7.5     (x4)
```

If compute capability is below 7.5 the Inkling 2 kernels cannot run: the error at
load names SM75, and no flag makes it work.

## 1. Build

```bash
git clone <this repo> /workspace/rlyeh && cd /workspace/rlyeh
./deploy/vast/setup.sh            # apt deps, CUDA check, configure, build
```

What it configures, and why:

```
-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
-DSTRATA_ENABLE_CUDA=OFF              # the generic backend targets SM52 and is unused here
-DSTRATA_ENABLE_INKLING2_CUDA=ON      # the model we serve
-DSTRATA_INKLING2_CUDA_ARCHITECTURES=75
-DSTRATA_ENABLE_FLINT_CUDA=ON         # second model; drop to halve the build time
-DSTRATA_FLINT_CUDA_ARCHITECTURES=75
-DSTRATA_ENABLE_QWEN4EXP_CUDA=OFF
-DSTRATA_ENABLE_NCCL=OFF
```

`setup.sh --dry-run` prints every command without running it. Runtime libraries
are found through `LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib`, which
`env.sh` exports for every other script.

Optional, and cheap: the model-free suite, which needs no checkpoint.

```bash
cd /workspace/rlyeh && ctest --test-dir build -L '' --output-on-failure
```

## 2. Checkpoint

```bash
./deploy/vast/download-model.sh
```

Downloads

| file | source | size | sha256 |
| --- | --- | --- | --- |
| `Inkling-2-Mini-UD-Q4_K_M.gguf` | `unsloth/Inkling-2-Mini-GGUF`, `Old_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file` | 16.6 GB | `f90c5a4df44d335ac9f9eea2a15c31d6c5a377b1b3cd9ff7fc2cf123f3cdf7e1` |
| `mtp.safetensors` | `thinkingmachines/Inkling-2-Mini` | 0.6 GB | not pinned |

The hash is checked after the download and a mismatch stops the script: a
truncated GGUF loads and then answers different tokens, which is expensive to
notice on a rented box. The speculative head (`mtp.safetensors`) is downloaded
for the branches that use it; the main branch's runtime does not read it.

## 3. Serve

```bash
./deploy/vast/launch.sh          # 4 replicas on :8080-:8083, router on :8020
./deploy/vast/smoke.sh           # one request per replica + one through the router
./deploy/vast/bench.py           # prefill 1k/10k/32k, decode, 4-client aggregate
./deploy/vast/launch.sh stop
```

`launch.sh` starts each replica as

```
CUDA_VISIBLE_DEVICES=i STRATA_INKLING2_VRAM_EXPERTS=auto STRATA_INKLING2_CPU_THREADS=0 \
  strata-server --model <gguf> --model-type inkling2 --model-id inkling2-mini \
                --host 127.0.0.1 --port 8080+i --context-size 32768 --batch-slots 4
```

and waits for `/v1/health` on each one before starting the router. Every replica
uses the same `--model-id`, because the router forwards request bodies verbatim
and the server rejects a request whose `model` is not its own id.

Overrides (all from `env.sh`, export before calling):

| variable | default | meaning |
| --- | --- | --- |
| `REPLICAS` | `4` | one replica per GPU |
| `BASE_PORT` | `8080` | replica `i` listens on `BASE_PORT+i` |
| `ROUTER_PORT` | `8020` | the single OpenAI endpoint |
| `CONTEXT` | `32768` | `--context-size` per replica |
| `BATCH_SLOTS` | `4` | concurrent requests per replica |
| `MODEL_ID` | `inkling2-mini` | the `model` field clients send |
| `STRATA_INKLING2_VRAM_EXPERTS` | `auto` | `on`/`off` to force expert placement |
| `STRATA_INKLING2_CPU_THREADS` | `0` | CPU workers are pointless when every record is in VRAM |
| `REPLICA_ENV` | empty | extra `NAME=value` pairs for every replica, e.g. `STRATA_INKLING2_KV4=1` |

Point any OpenAI client at the router:

```bash
curl http://127.0.0.1:8020/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling2-mini","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Send `X-Strata-Conversation: <anything stable>` to pin a conversation to a
replica. Without it the router hashes the first system and user message, which
is stable for a chat client that replays its history; prefix reuse and
prompt-boundary snapshots only pay off when the same conversation keeps hitting
the same replica.

## 4. Measuring

`bench.py` reports, per replica, one prefill row per prompt length and one decode
row, then the aggregate of one concurrent client per replica through the router.
Every prompt carries a random nonce, because a repeated prompt would measure the
snapshot-reuse path rather than prefill.

```bash
./deploy/vast/bench.py --tokens 1024,10240,32768 --decode 128 --json bench.json
```

Rough expectations, from the 2080 SUPER measurements in
[the model notes](../../docs/models/inkling2.md) and the bandwidth ratio
(616 -> 463 GB/s): decode is bandwidth bound, so a replica should land near
0.75x of those numbers, and four replicas should aggregate close to 4x one
replica because there is no cross-GPU traffic. Whatever the box prints is the
number to report; nothing here predicts it exactly.

## Notes and failure modes

- Load takes a while on this box: 16.6 GB from NVMe plus 13.76 GiB of expert
  uploads over PCIe (~9.5 GB/s), and four replicas start at once. Expect a few
  minutes; `launch.sh` waits up to 15 minutes and then prints the replica's log.
- If a replica exits during load, its log names the reason. The two common ones
  are a hash-mismatched GGUF and `STRATA_INKLING2_VRAM_EXPERTS=on` on a card
  that cannot hold every record.
- `STRATA_INKLING2_SNAPSHOT_GIB` (default 2 GiB) and `--batch-slots` share the
  host RAM: 4 slots x 4 replicas x snapshots is 32 GiB of the 129 GB box, which
  is fine, but it is the number to lower first if memory gets tight.
- Do not raise `STRATA_INKLING2_CPU_THREADS` in all-VRAM mode. The runtime turns
  the workers off there (the record addresses are device pointers); the knob does
  nothing.
