// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "register/op_impl_registry.h"

namespace {

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* down = context->GetInputShape(2);
    if (x == nullptr || down == nullptr || x->GetDimNum() != 2 || down->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }

    auto* hidden = context->GetOutputShape(0);
    auto* y = context->GetOutputShape(1);
    const int64_t tiles = down->GetDim(0);
    const int64_t tileWidth = down->GetDim(1);
    hidden->SetDimNum(2);
    hidden->SetDim(0, x->GetDim(0));
    hidden->SetDim(1, down->GetDim(2));
    y->SetDimNum(2);
    y->SetDim(0, x->GetDim(0));
    y->SetDim(1, tiles > 0 && tileWidth > 0 ? tiles * tileWidth : -1);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedSwigluMlp).InferShape(InferShape);

} // namespace
