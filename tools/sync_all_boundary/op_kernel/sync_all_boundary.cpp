#include "kernel_operator.h"
#include "sync_all_boundary_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void sync_all_boundary(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(SyncAllBoundaryTilingData);
    GET_TILING_DATA(tilingData, tiling);
    (void)x;
    (void)y;
    (void)workspace;
    (void)tilingData;
    // All AIC and AIV participants reach this barrier.
    SyncAll<false>();
}
