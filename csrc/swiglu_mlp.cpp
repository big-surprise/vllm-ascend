// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#ifdef VLLM_ASCEND_ENABLE_SWIGLU_MLP

#include <ATen/ATen.h>
#include <acl/acl_base.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cstdint>

extern "C" void launch_fused_mlp(
    void* x, void* gate, void* down, void* hidden, void* y,
    uint32_t m, uint32_t k, uint32_t n, uint32_t out, uint32_t cores,
    uint32_t tile_m, uint32_t gate_tile, uint32_t down_tile,
    uint32_t l1_k, uint32_t l0_k, uint32_t stages,
    uint32_t down_m, uint32_t down_l1, uint32_t down_l0, uint32_t down_stages, void* stream);

namespace {

at::Tensor fused_swiglu_mlp(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& down,
                          int64_t out_features, int64_t cube_cores)
{
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(0) < 64 && x.is_contiguous(),
                "fused_swiglu_mlp expects contiguous [M,K] with 1 <= M < 64");
    TORCH_CHECK(at_npu::native::get_npu_format(x) == ACL_FORMAT_ND,
                "fused_swiglu_mlp expects ND input storage");
    TORCH_CHECK(gate.dim() == 3 && down.dim() == 3 && gate.size(2) == x.size(1),
                "Invalid packed gate/up or down shape");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16 &&
                down.scalar_type() == at::kBFloat16 && x.device() == gate.device() &&
                x.device() == down.device(), "Expected BF16 tensors on the same NPU");
    TORCH_CHECK(at_npu::native::get_npu_format(gate) == ACL_FORMAT_FRACTAL_NZ &&
                at_npu::native::get_npu_format(down) == ACL_FORMAT_FRACTAL_NZ,
                "Packed gate/up and down weights must use FRACTAL_NZ");
    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = down.size(2);
    const int64_t gate_tile = gate.size(1);
    const int64_t down_tile = down.size(1);
    const int64_t padded_out = down.size(0) * down_tile;
    TORCH_CHECK(k > 0 && k % 16 == 0 && n > 0 && n % 16 == 0 &&
                gate_tile > 0 && gate_tile <= 288 && gate_tile % 32 == 0 &&
                down_tile > 0 && down_tile <= 256 && down_tile % 16 == 0 &&
                gate.size(0) == (2 * n + gate_tile - 1) / gate_tile &&
                out_features > 0 && out_features <= padded_out &&
                cube_cores > 0 && cube_cores <= 32 &&
                std::max({k, n, padded_out}) <= INT32_MAX,
                "Packed SwiGLU MLP dimensions or Cube count are unsupported");

    const int64_t tile_m = (m + 15) / 16 * 16;
    const int64_t cores = std::min(cube_cores, std::max(gate.size(0), down.size(0)));
    auto hidden = at::empty({m, n}, x.options());
    auto out = at::empty({m, padded_out}, x.options());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device()).stream(false);
    at_npu::native::OpCommand::RunOpApi("fused_swiglu_mlp", [=]() -> int {
        launch_fused_mlp(x.data_ptr(), gate.data_ptr(), down.data_ptr(), hidden.data_ptr(), out.data_ptr(),
                         m, k, n, padded_out, cores, tile_m, gate_tile, down_tile,
                         m <= 16 ? 144 : 128, m <= 16 ? 48 : 32, m <= 16 ? 4 : 2,
                         tile_m, 128, 64, 4, stream);
        return 0;
    });
    return out.narrow(1, 0, out_features).contiguous();
}

at::Tensor fused_swiglu_mlp_meta(const at::Tensor& x, const at::Tensor&, const at::Tensor&,
                               int64_t out_features, int64_t)
{
    return at::empty_symint({x.sym_size(0), c10::SymInt(out_features)}, x.options());
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.def("fused_swiglu_mlp(Tensor x, Tensor gate, Tensor down, int out_features, int cube_cores) -> Tensor");
    m.impl("fused_swiglu_mlp", c10::DispatchKey::PrivateUse1, TORCH_FN(fused_swiglu_mlp));
    m.impl("fused_swiglu_mlp", c10::DispatchKey::Meta, TORCH_FN(fused_swiglu_mlp_meta));
}

#endif
