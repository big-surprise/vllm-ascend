// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "register/op_def_registry.h"

namespace ops {

class FusedSwigluMlp : public OpDef {
public:
    explicit FusedSwigluMlp(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->Input("gate").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_FRACTAL_NZ}).IgnoreContiguous();
        this->Input("down").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .FormatList({ge::FORMAT_FRACTAL_NZ}).IgnoreContiguous();
        this->Attr("cubeCores").AttrType(REQUIRED).Int();
        this->Output("hidden").ParamType(REQUIRED).DataType({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_BF16}).FormatList({ge::FORMAT_ND});

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("coreType.value", "AiCore");
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(FusedSwigluMlp);

} // namespace ops
