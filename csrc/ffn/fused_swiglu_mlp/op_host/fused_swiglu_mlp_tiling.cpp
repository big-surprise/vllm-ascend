// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include <algorithm>
#include <cstdint>

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedSwigluMlpTilingData)
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, k);
TILING_DATA_FIELD_DEF(uint32_t, n);
TILING_DATA_FIELD_DEF(uint32_t, out);
TILING_DATA_FIELD_DEF(uint32_t, gate_tile);
TILING_DATA_FIELD_DEF(uint32_t, down_tile);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedSwigluMlp, FusedSwigluMlpTilingData)

static ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* gateShape = context->GetInputShape(1);
    const auto* downShape = context->GetInputShape(2);
    const auto* attrs = context->GetAttrs();
    const auto* cubeCores = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    if (xShape == nullptr || gateShape == nullptr || downShape == nullptr || cubeCores == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& x = xShape->GetOriginShape();
    const auto& gate = gateShape->GetOriginShape();
    const auto& down = downShape->GetOriginShape();
    if (x.GetDimNum() != 2 || gate.GetDimNum() != 3 || down.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }

    const int64_t m = x.GetDim(0);
    const int64_t k = x.GetDim(1);
    const int64_t n = down.GetDim(2);
    const int64_t gateTile = gate.GetDim(1);
    const int64_t downTile = down.GetDim(1);
    const int64_t downTiles = down.GetDim(0);
    if (m < 1 || m >= 64 || k < 1 || k > INT32_MAX || k % 16 != 0 ||
        n < 1 || n > INT32_MAX || n % 16 != 0 || gate.GetDim(2) != k ||
        gateTile < 1 || gateTile > 288 || gateTile % 32 != 0 ||
        downTile < 1 || downTile > 256 || downTile % 16 != 0 ||
        gate.GetDim(0) != (2 * n + gateTile - 1) / gateTile ||
        downTiles < 1 || downTiles > INT32_MAX / downTile || *cubeCores < 1 || *cubeCores > 32) {
        return ge::GRAPH_FAILED;
    }

    FusedSwigluMlpTilingData data;
    data.set_m(m);
    data.set_k(k);
    data.set_n(n);
    data.set_out(downTiles * downTile);
    data.set_gate_tile(gateTile);
    data.set_down_tile(downTile);
    auto* raw = context->GetRawTilingData();
    if (raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t tileCount = std::max(gate.GetDim(0), downTiles);
    const int64_t blocks = std::min({tileCount, *cubeCores, static_cast<int64_t>(platform.GetCoreNumAic())});
    if (blocks == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blocks);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedSwigluMlp).Tiling(Tiling);

} // namespace optiling
