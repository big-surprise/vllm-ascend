// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <ATen/ATen.h>
#include <acl/acl_base.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include "aclnn_torch_adapter/op_api_common.h"

#include <algorithm>
#include <cstdint>

namespace {

bool has_fused_swiglu_mlp()
{
    static const bool available = GetOpApiFuncAddr("aclnnFusedSwigluMlp") != nullptr &&
                                  GetOpApiFuncAddr("aclnnFusedSwigluMlpGetWorkspaceSize") != nullptr;
    return available;
}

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

    auto hidden = at::empty({m, n}, x.options());
    auto out = at::empty({m, padded_out}, x.options());
    EXEC_NPU_CMD(aclnnFusedSwigluMlp, x, gate, down, cube_cores, hidden, out);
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
    m.def("has_fused_swiglu_mlp() -> bool");
    m.impl("has_fused_swiglu_mlp", c10::DispatchKey::CompositeExplicitAutograd, &has_fused_swiglu_mlp);
    m.def("fused_swiglu_mlp(Tensor x, Tensor gate, Tensor down, int out_features, int cube_cores) -> Tensor");
    m.impl("fused_swiglu_mlp", c10::DispatchKey::PrivateUse1, TORCH_FN(fused_swiglu_mlp));
    m.impl("fused_swiglu_mlp", c10::DispatchKey::Meta, TORCH_FN(fused_swiglu_mlp_meta));
}
