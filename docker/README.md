# RTX 50-Series ComfyUI Image

The CUDA 13 experimental image builds on the pinned ComfyUI stack and enables
SageAttention3 NVFP4 on compatible RTX 50-series workloads. See
[CUDA 13 experimental notes](README.cu13.md) for precision and validation details:

- NVIDIA PyTorch `26.01-py3`, pinned by immutable multi-architecture digest
- ComfyUI `0.30.0`, commit `9a9fdb10ed144ce760d9682cb247526ea23cc525`
- PyTorch `2.10.0+cu130`
- CUDA runtime reported by PyTorch: `13.0`
- `comfy-aimdo` `0.4.11`
- ComfyUI-Manager commit `d47c9346190397e1c316bc5a82155faaf9f5d700`
- Experimental core: the local `extern/seqattn` named build context.
- The published consumer dependency remains `0.4.0a1` at
  `d8c51ef1e347d76f237478949679a976d8179bde`; this is retained by `Dockerfile.cu128`.

The default base is
`nvcr.io/nvidia/pytorch@sha256:38ed2ecb2c16d10677006d73fb0a150855d6ec81db8fc66e800b5ae92741007e`,
the public `26.01-py3` image pinned by digest rather than by a floating tag.
The Dockerfile replaces its preview Torch build with the validated stable
CUDA 13.0 wheels, checks out the exact ComfyUI and Manager commits, and checks
the resulting versions before installing this node.

## Build

Copy the environment template and edit the absolute host paths, GPU, and port:

```bash
cp docker/.env.example docker/.env
id -u
id -g
```

Set `HOST_UID` and `HOST_GID` in `docker/.env` to the two values printed above.
The container runs as that user so writable bind mounts also work on NFS homes
with root squashing. Create the writable directories before the first start;
Docker should not create them as root on the user's behalf:

```bash
mkdir -p /path/to/ComfyUI/input /path/to/ComfyUI/output /path/to/ComfyUI/user
```

Runtime environment variables are kept in `docker/.env`; structured SeqAttn
settings are kept in `docker/seqattn.toml`. Build-time version and commit pins
remain in the Dockerfile because changing them creates a different supported
software image rather than a runtime configuration.

The core build context is installed after the fixed framework and Sage3 layers,
before node source is copied. Changing core source preserves the GPU dependency
cache; changing node source preserves the core layer. The repository `.dockerignore` also excludes
local worktrees, generated output, agent state, and deployment secrets.

Build through Compose from the repository root:

```bash
docker compose --env-file docker/.env --file docker/compose.yaml build
```

The equivalent direct build is:

```bash
docker build \
  --file docker/Dockerfile.cu13 \
  --build-context seqattn_core=extern/seqattn \
  --target runtime \
  --tag minimax-h3-seqattn:cu13-nvfp4-experiment \
  .
```

The default `FROM` reference can be pulled anonymously from NVIDIA NGC. To use
a mirrored copy of the same NGC image, override the reference while retaining
the build-time version checks:

```bash
docker build \
  --file docker/Dockerfile.cu13 \
  --build-context seqattn_core=extern/seqattn \
  --target runtime \
  --build-arg PYTORCH_BASE_IMAGE=registry.example/nvidia-pytorch@sha256:... \
  --tag minimax-h3-seqattn:cu13-nvfp4-experiment \
  .
```

Public pull access does not replace the NVIDIA container license terms. Review
the NVIDIA Software License Agreement and NVIDIA AI Product-Specific Terms
listed in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) before
redistributing the built image.

Model weights are intentionally not copied into the image.

## Configuration Boundaries

`docker/.env` contains the deployment-level settings:

- image name and pinned public NVIDIA PyTorch base reference;
- GPU selection, host UID/GID, host port, and bind-mount paths;
- `SEQATTN_CONFIG_FILE`, selecting the host TOML mounted into the container;
- ComfyUI DynamicVRAM, NVML pressure, async offload, reserve, and headroom;
- CUDA module loading, PyTorch allocator, libc allocator, cache, and NVTX
  switches.

`docker/seqattn.toml` contains the structured runtime settings:

```toml
[attention]
backend = "auto"

[minimax_h3]
execution_mode = "materialized" # or "recompute"
attention_mode = "dense" # or "sol_streaming"
projection_tile_tokens = 4096
ffn_tile_tokens = 4096
sol_tau = 1.0
sol_first_dense_step_fraction = 0.2
sol_first_dense_layers = 2

[minimax_h3_qwen]
qkv_tile_tokens = 4096
mlp_tile_tokens = 4096

[minimax_h3_vae]
tile_size = 192
workspace_mib = 512
```

Use `SEQATTN_CONFIG_FILE=./seqattn-sol.toml` to launch the bundled Sol
deployment profile. It keeps materialized H3 execution; for a four-step
workflow, the default warmup keeps the first sampler step and the first two
layers dense, while leaving Qwen dense and materialized for the full encode.

Connecting a Qwen, DiT, or video VAE patch node selects streaming for that
stage; wiring around it keeps the native implementation. The Qwen and DiT
nodes each expose their own Q/KV chunks, while the MiniMax-H3 execution mode,
attention mode, projection/FFN tiles, Sol policy, and VAE settings come from
this TOML file. Sol is an approximate MiniMax-H3 DiT algorithm and dense
attention remains the default. Qwen remains dense and materialized-only. The
shipped Qwen values currently reuse the RTX 5090 DiT values and are not
presented as an independently calibrated Qwen optimum.

The empty `COMFYUI_RESERVE_VRAM_GIB` and `COMFYUI_VRAM_HEADROOM_GIB` values are
intentional. They leave whole-process memory policy to the pinned ComfyUI
runtime. Set them only when the deployment must reserve memory for another
process.

## Verify RTX 50-Series Access

```bash
docker run --rm \
  --gpus device=0 \
  --ipc=host \
  minimax-h3-seqattn:cu13-nvfp4-experiment \
  python -c 'import torch; print(torch.cuda.get_device_name()); print(torch.cuda.get_device_capability())'
```

An RTX 5090 reports compute capability `(12, 0)`.

## Run Repository Checks

Build the separate `checks` target. It extends the exact runtime image with
pinned Ruff, pytest, and build packages. The production image does not add the
lint tool.

```bash
docker build \
  --file docker/Dockerfile.cu13 \
  --build-context seqattn_core=extern/seqattn \
  --target checks \
  --tag minimax-h3-seqattn:checks \
  .
```

Run all static checks, tests, whitespace checks, and package builds against the
current worktree mounted read-only:

```bash
docker run --rm \
  --gpus device=0 \
  --ipc=host \
  --volume "$PWD:/workspace:ro" \
  minimax-h3-seqattn:checks
```

The script disables Ruff and pytest repository caches and writes package
artifacts only to a temporary directory inside the disposable container.

## Run ComfyUI

With Compose:

```bash
docker compose --env-file docker/.env --file docker/compose.yaml up --build
```

The `--build` flag makes a source checkout pick up local node changes instead
of silently reusing an older image with the same tag.

Or directly:

```bash
docker run --rm \
  --gpus device=0 \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --publish 8188:8188 \
  --volume /path/to/models:/opt/ComfyUI/models \
  --volume /path/to/input:/opt/ComfyUI/input \
  --volume /path/to/output:/opt/ComfyUI/output \
  --volume /path/to/user:/opt/ComfyUI/user \
  minimax-h3-seqattn:cu13-nvfp4-experiment
```

Open `http://localhost:8188`. Starting through the image's default `main.py`
command preserves ComfyUI's required AIMDO-before-PyTorch initialization order.

On multi-socket hosts, add `--cpuset-cpus` and `--cpuset-mems` for the CPU and
memory node local to the selected GPU. Keep the model mount read-only if the
workflow does not download or modify weights.

The previous CUDA 12.8 recipe is retained as `Dockerfile.cu128`. New experiments use `Dockerfile.cu13`; see [the CUDA 13 notes](README.cu13.md).
