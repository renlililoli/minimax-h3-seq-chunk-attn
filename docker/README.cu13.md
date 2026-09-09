# CUDA 13 / SageAttention3 NVFP4 experiment

This is the extreme-throughput experimental image. On compatible RTX 50-series
(SM120) workloads, SeqAttn `auto` selects SageAttention3 NVFP4. Only SageAttention3
is used for this low-precision attention path.

## Files and dependency order

- `Dockerfile.cu13`: current experiment.
- `Dockerfile.cu128`: archived CUDA 12.8 recipe; not used for new experiments.

The build order is CUDA/PyTorch → pinned ComfyUI/Manager → Sage3/CUTLASS → core
source snapshot → node code/configuration. Dependency ARGs are placed immediately
before the layers they control. Pip uses BuildKit cache mounts. Editing core or
node code does not rebuild Sage3 or reinstall PyTorch; editing the Sage3 patch
correctly invalidates its compiled wheel.
Compilation uses `MAX_JOBS=$(nproc)` and passes that CPU budget to NVCC's
`--threads` and `--split-compile`. This removes fixed 8-job/4-thread caps;
single-architecture device optimization uses split compilation. Individual
C++ front-end phases can still be serial.

Pins: PyTorch `2.10.0+cu130`, ComfyUI `0.30.0`, comfy-kitchen `0.2.26`, SageAttention
commit `d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5`, and CUTLASS 4.2.1 commit
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`. The NGC base is pinned by digest.

The experimental core is installed from the named `seqattn_core` build context.
This does not change the published consumer dependency pin or vendor a second
core implementation into this repository. Its minimal `.dockerignore` excludes
benchmark results, weights, caches and Git metadata.
The expected source revision is
`2e8138e47c67794177d644f5d70b61f03a733812`; the Docker label records the
declared revision for experiment attribution.

## Build and verify

Run from the repository root, with the experimental core checkout available at
`extern/seqattn`:

```bash
docker build --file docker/Dockerfile.cu13 \
  --build-context seqattn_core=extern/seqattn \
  --target runtime \
  --tag minimax-h3-seqattn:cu13-nvfp4-experiment .

docker run --rm --gpus device=0 --entrypoint python \
  minimax-h3-seqattn:cu13-nvfp4-experiment \
  /opt/seqattn/bin/verify_cuda_backend.py
```

The verification checks the actual optimized INT8 linear backend and runs an
attention operation through the installed core. It fails if SM120 `auto` does
not select `sage3` or if output is nonfinite. It does not require a source mount.

Compose supplies the named build context automatically. Set `IMAGE_NAME` in your
local `docker/.env` to the experimental tag, then build through the existing
Compose file. `SEQATTN_AUTO_NVFP4=1` is built into this image. Explicit backend
arguments/environment/TOML retain their existing precedence; `backend="triton"`
selects the BF16/FP16 path. `sage3` and its alias `nvfp4` request NVFP4 explicitly.

The automatic NVFP4 path supports FP16/BF16 input, equal Q/KV head counts, head
dimensions 64/128, and noncausal contiguous/projected streaming attention.
Unsupported auto geometry or causal execution falls back to Triton. Explicit
unsupported Sage3 requests fail. Sol continues to use its own Triton implementation.

For H3 configured with Sol, policy-selected fully dense steps and layers use
Sage3 NVFP4. A separate Triton runtime handles the sparse routed Sol blocks,
preserving the original route and centroid approximation. Both workspaces are
included in the H3 budget.

## Correct partition merging

The pinned upstream Sage3 allocates and returns an LSE tensor but does not write
normal rows. `sage3/patch.py` enables natural-log LSE writes and exports
`seqattn_lse_abi() == 1`; the core refuses an unpatched binary. It also removes
hardcoded GPU SM counts and permits architecture-explicit GPU-free Docker builds.

The core caches Q quantization per Q super-block, clones K before smoothing, and
restores the removed K-mean score bias before FP32 LSE-weighted merging. Padding
is masked with the actual K length. Caller Q/K/V storage is not mutated. The
workspace budget includes a conservative reservation for Sage3's quantization,
layout, padding, correction and partial-output tensors.

## Recorded result on RTX 5090

All comparisons below ran in the CUDA 13 environment. The attention baseline uses
the existing tuned Triton launch profile, not the portable profile.

| Measurement | BF16 Triton | Sage3 NVFP4 |
|---|---:|---:|
| KV update, Q3840/K4096/H56/D128 | 2.052 ms | 1.145 ms |
| Full 65536-token materialized H3 block | 1.220 s | 0.846 s |

The KV update includes K/V preprocessing, LSE correction and FP32 merge; Q
quantization is cached once per query. The full-block run includes all preparation
and callbacks, with two warmups and three measured repeats. The update test uses
five warmups and twenty measured repeats. NVFP4 is about 1.44x faster for the full
block in this configuration.

The full-block output differs from BF16: NRMSE **18.69%**, cosine **0.98288**.
This is deliberately approximate acceleration, not a lossless quality claim.
Analytic LSE tests, exact FP32 partition-merge tests, input immutability, tails,
packed boundaries and both H3 runner modes are checked separately. Single-partition
output matches the Sage3 API exactly.

The CUDA 13 INT8 backend's earlier numerical differences were accepted by the
user for this experimental version. Historical test failures remain evidence;
they are not rewritten as numerical equivalence. No CUDA 12.8 measurements are
used to select this attention backend.

Recalibrate estimator profiles for this implementation. The previous BF16/eager
profiles do not account for Sage3 query preparation or its private workspace.
The accumulated output and LSE remain FP32; lowering storage/state precision is
not required to use NVFP4 matrix instructions.
