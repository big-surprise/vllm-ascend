// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "kernel_operator.h"
#include "arch35/stage/mega_moe_gmm_bf16.h"
#include "arch35_92/common/mega_moe_copy.h"

#if defined(MEGA_MOE_ARCH35_DEVICE)
__simd_vf__ inline void RunSwiGLU(__ubuf__ bfloat16_t* local, uint32_t width)
{
    using namespace AscendC;
    using namespace MegaMoeImpl::Activation;
    Reg::RegTensor<uint32_t> pair;
    Reg::RegTensor<uint32_t> gateBits;
    Reg::RegTensor<uint32_t> upBits;
    Reg::RegTensor<uint32_t> upper;
    Reg::RegTensor<float> gate;
    Reg::RegTensor<float> up;
    Reg::RegTensor<float> neg;
    Reg::RegTensor<float> exponent;
    Reg::RegTensor<float> denominator;
    Reg::RegTensor<float> activated;
    Reg::RegTensor<float> result;
    Reg::RegTensor<bfloat16_t> packed;
    Reg::Duplicate(upper, 0xffff0000U);
    for (uint32_t vector = 0; vector * 64U < width; ++vector) {
        uint32_t count = width - vector * 64U;
        auto mask = Reg::UpdateMask<float>(count);
        Reg::LoadAlign(pair, reinterpret_cast<__ubuf__ uint32_t*>(local + vector * 128U));
        Reg::ShiftLefts(gateBits, pair, static_cast<int16_t>(16), mask);
        Reg::And(upBits, pair, upper, mask);
        gate = (Reg::RegTensor<float>&)gateBits;
        up = (Reg::RegTensor<float>&)upBits;
        Reg::Muls(neg, gate, -1.0F, mask);
        Reg::Exp(exponent, neg, mask);
        Reg::Adds(denominator, exponent, 1.0F, mask);
        Reg::Div(activated, gate, denominator, mask);
        Reg::Mul(result, activated, up, mask);
        Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(packed, result, mask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(local + vector * 64U, packed, mask);
    }
}
#endif

__aicore__ inline void RunGate(GM_ADDR x, GM_ADDR w, GM_ADDR h, uint32_t m, uint32_t k, uint32_t n, uint32_t tileM, uint32_t tileN, uint32_t l1K, uint32_t l0K, uint32_t stages)
{
#if defined(MEGA_MOE_ARCH35_DEVICE)
    using namespace MegaMoeImpl;
    using namespace Bf16Gmm;
    const uint32_t halfTile = tileN / 2;
    const uint32_t outputStride = n;
    const uint32_t columns = (n + halfTile - 1) / halfTile;
    const uint32_t tiles = ((m + tileM - 1) / tileM) * columns;
    const uint32_t core = MegaMoeHardwarePolicy::GetAicBlockIdx();
    const uint32_t cores = MegaMoeHardwarePolicy::GetBlockNum();
    uint16_t slot = 0;
    int32_t submitted = 0;
    Gmm1UbActivationSync sync(submitted, slot);
    if constexpr (g_coreType == AscendC::AIC) {
        typename Kernel<true>::Block block;
        typename Kernel<true>::Block::Params params{};
        params.mL1 = tileM;
        params.nL1 = tileN;
        params.kL1 = l1K;
        params.mL0 = tileM;
        params.nL0 = tileN;
        params.kL0 = l0K;
        params.l1Stages = stages;
        params.l0cStages = 1;
        block.Init(params);
        auto a = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
            reinterpret_cast<__gm__ bfloat16_t*>(x)), Bf16Gmm::MakeLayout{}(m, k));
        auto c = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(0U),
            Bf16Gmm::MakeLayout{}(tileM * 2, tileN));
        for (uint32_t tile = core; tile < tiles; tile += cores) {
            const uint32_t row = tile / columns * tileM;
            const uint32_t col = tile % columns * tileN;
            const uint32_t rows = m - row < tileM ? m - row : tileM;
            sync.WaitForActivation();
            auto output = c.slice(asc::te::make_coord(slot * tileM, 0U),
                                  asc::te::make_shape(rows, tileN));
            auto tileA = a.slice(asc::te::make_coord(row, 0U), asc::te::make_shape(rows, k));
            auto tileB = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
                reinterpret_cast<__gm__ bfloat16_t*>(w) + static_cast<uint64_t>(col) * k),
                Kernel<true>::MakeLayoutB{}(k, tileN));
            auto bias = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
                static_cast<__gm__ float*>(nullptr)), Bf16Gmm::MakeLayout{}(1U, tileN));
            Gmm1OutputView<decltype(output)> view{output};
            typename Kernel<true>::Block::TupleShape shape{rows, tileN, k, 0U};
            block(tileA, tileB, bias, view, shape);
            sync.NotifyActivation();
        }
        Gmm1UbActivationSync::EndSync(submitted < 2 ? submitted : 2, slot);
    } else if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
        for (uint32_t tile = core; tile < tiles; tile += cores) {
            const uint32_t row = tile / columns * tileM;
            const uint32_t col = tile % columns * tileN;
            sync.WaitForGmm1();
            const uint32_t rows = m - row < tileM ? m - row : tileM;
            const uint32_t width = n - col / 2 < halfTile ? n - col / 2 : halfTile;
            auto* local = reinterpret_cast<__ubuf__ bfloat16_t*>(slot * tileM * tileN * sizeof(bfloat16_t));
            for (uint32_t r = 0; r < rows; ++r) {
                RunSwiGLU(local + r * tileN, width);
            }
            PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID0>();
            CopyUbToGm(h + (static_cast<uint64_t>(row) * outputStride + col / 2) * sizeof(bfloat16_t), local,
                CopyRows{static_cast<uint16_t>(rows), width * 2U, outputStride * 2UL, tileN * 2U});
            PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID0>();
            PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID0>();
            sync.NotifyGmm1();
        }
    }
#endif
}

struct FusedSwigluMlpTilingData {
    uint32_t m, k, n, out, gate_tile, down_tile;
};

extern "C" __global__ __aicore__ void fused_swiglu_mlp(
    GM_ADDR x, GM_ADDR gate, GM_ADDR down, GM_ADDR hidden, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FusedSwigluMlpTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedSwigluMlpTilingData, data, tiling);
    (void)workspace;
#if defined(MEGA_MOE_ARCH35_DEVICE)
    const uint32_t m = data.m;
    const uint32_t k = data.k;
    const uint32_t n = data.n;
    const uint32_t out = data.out;
    const uint32_t gateTileN = data.gate_tile;
    const uint32_t downTileN = data.down_tile;
    const uint32_t tileM = (m + 15U) / 16U * 16U;
    const uint32_t downM = tileM;
    const uint32_t l1K = m <= 16U ? 144U : 128U;
    const uint32_t l0K = m <= 16U ? 48U : 32U;
    const uint32_t stages = m <= 16U ? 4U : 2U;
    RunGate(x, gate, hidden, m, k, n, tileM, gateTileN, l1K, l0K, stages);

    // All hidden columns must be visible before any Cube consumes them.
    AscendC::SyncAll<false>();
    if constexpr (g_coreType == AscendC::AIC) {
        using namespace MegaMoeImpl;
        using namespace Bf16Gmm;
        Kernel<true>::Block block;
        Kernel<true>::Block::Params params{};
        params.mL1 = params.mL0 = downM;
        params.nL1 = params.nL0 = downTileN;
        params.kL1 = 128U;
        params.kL0 = 64U;
        params.l1Stages = 4U;
        block.Init(params);
        const uint32_t columns = out / downTileN;
        const uint32_t tiles = ((m + downM - 1) / downM) * columns;
        const uint32_t core = MegaMoeHardwarePolicy::GetAicBlockIdx();
        const uint32_t cores = MegaMoeHardwarePolicy::GetBlockNum();
        auto a = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
            reinterpret_cast<__gm__ bfloat16_t*>(hidden)), Bf16Gmm::MakeLayout{}(m, n));
        auto c = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
            reinterpret_cast<__gm__ bfloat16_t*>(y)), Bf16Gmm::MakeLayout{}(m, out));
        auto bias = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
            static_cast<__gm__ float*>(nullptr)), Bf16Gmm::MakeLayout{}(1U, downTileN));
        for (uint32_t tile = core; tile < tiles; tile += cores) {
            const uint32_t row = tile / columns * downM;
            const uint32_t column = tile % columns * downTileN;
            const uint32_t rows = AscendC::Std::min(m - row, downM);
            auto tileA = a.slice(asc::te::make_coord(row, 0U), asc::te::make_shape(rows, n));
            auto tileB = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
                reinterpret_cast<__gm__ bfloat16_t*>(down) + static_cast<uint64_t>(column) * n),
                Kernel<true>::MakeLayoutB{}(n, downTileN));
            auto output = c.slice(asc::te::make_coord(row, column),
                asc::te::make_shape(rows, downTileN));
            Gmm1OutputView<decltype(output)> view{output};
            Kernel<true>::Block::TupleShape shape{rows, downTileN, n, 0U};
            block(tileA, tileB, bias, view, shape);
        }
    }
#endif
}

#include "lib/matmul_intf.h"
