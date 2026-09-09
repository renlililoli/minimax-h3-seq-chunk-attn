"""Apply the pinned Sage3 integration fixes; fail if the upstream source changes."""

import sys
from pathlib import Path

root = Path(sys.argv[1])


def replace(path, old, new):
    file = root / path
    text = file.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected pinned Sage3 source in {path}")
    file.write_text(text.replace(old, new))


replace(
    "setup.py",
    "    cc_major, cc_minor = torch.cuda.get_device_capability()",
    """    arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    if arch:
        cc_major, cc_minor = map(int, arch.split(".", 1))
    else:
        cc_major, cc_minor = torch.cuda.get_device_capability()""",
)
# Upstream allocates/returns an LSE tensor but never writes normal rows to it.
# row_sum stores sum(exp(score - row_max)) * (448 * 6), so remove that
# internal probability scaling when recovering natural-log LSE.
replace(
    "sageattn3/blackwell/kernel_ws.h",
    "            barrier_o.wait();\n            collective_epilogue.mma_store",
    """            // SeqAttn: expose valid natural-log LSE for partition merging.
            Tensor coords = cute::make_identity_tensor(select<0, 2>(TileShape_MNK{}));
            auto mma_thread = tiled_mma_pv.get_thread_slice(threadIdx.x - NumCopyThreads);
            Tensor coord_frag = mma_thread.partition_C(coords);
            Tensor coord_rows = make_tensor(coord_frag.data(), flash::convert_to_reduction_layout(coord_frag.layout()));
            auto lse_shape = select<0, 2, 3>(epilogue_params.shape_O);
            Tensor lse = make_tensor(make_gmem_ptr(epilogue_params.ptr_LSE), lse_shape, epilogue_params.stride_LSE);
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size(softmax_fused.row_sum); ++mi) {
                auto coord = coord_rows(mi, 0);
                int row = m_block * kBlockM + get<0>(coord);
                if (get<1>(coord) == 0 && row < get<0>(lse_shape)) {
                    float sum = softmax_fused.row_sum(mi);
                    lse(row, bidh, bidb) = sum > 0.f
                        ? (softmax_fused.row_max(mi) * mainloop_params.softmax_scale_log2
                           + log2f(sum) + softmax_fused.fp8_scalexfp4_scale_log2) * 0.6931471805599453f
                        : -INFINITY;
                }
            }
            barrier_o.wait();
            collective_epilogue.mma_store""",
)
replace(
    "sageattn3/blackwell/api.cu",
    "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {",
    """PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("seqattn_lse_abi", []() { return 1; });""",
)
replace(
    "sageattn3/api.py",
    "def preprocess_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, per_block_mean: bool = True):",
    "def preprocess_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, per_block_mean: bool = True, return_k_mean: bool = False):",
)
replace(
    "sageattn3/api.py",
    "    k -= k.mean(dim=-2, keepdim=True)",
    "    k_mean = k.mean(dim=-2, keepdim=True)\n    k -= k_mean",
)
replace(
    "sageattn3/api.py",
    "    return q, k, v, delta_s",
    "    return (q, k, v, delta_s, k_mean) if return_k_mean else (q, k, v, delta_s)",
)
# Upstream hardcodes the 5090-era persistent grid; query the actual GPU so
# other RTX 50 models use their own SM count.
replace(
    "sageattn3/blackwell/launch.h",
    "Scheduler::get_grid_dim(scheduler_args, 170)",
    "Scheduler::get_grid_dim(scheduler_args, at::cuda::getCurrentDeviceProperties()->multiProcessorCount)",
)
replace(
    "sageattn3/blackwell/api.cu",
    "torch::full({1}, 132, opts.dtype(torch::kInt32))",
    "torch::full({1}, dprops->multiProcessorCount, opts.dtype(torch::kInt32))",
)

# Use the builder's available CPU budget for file-level and device-optimizer
# parallelism. --threads alone is ignored for this single-architecture build.
replace(
    "setup.py",
    '    return nvcc_extra_args + ["--threads", "4"]',
    '    return nvcc_extra_args + ["--threads", os.environ.get("MAX_JOBS", "0"), "--split-compile", os.environ.get("MAX_JOBS", "0")]',
)
