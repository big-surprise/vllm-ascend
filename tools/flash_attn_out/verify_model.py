"""Full 27B model A/B, comparing every direct FlashAttn output and sampled logprobs."""

import argparse
import json
from pathlib import Path

import torch
from vllm import LLM, SamplingParams


def set_attention_path(model, direct):
    from vllm_ascend.attention.flash_attn_v1 import AscendFlashAttnImpl
    from vllm_ascend.ops.flash_attn import get_flash_attn_out_op

    count = 0
    for module in model.modules():
        impl = getattr(module, "impl", None)
        if not isinstance(impl, AscendFlashAttnImpl):
            continue
        count += 1
        impl._flash_out_checks = 0
        native = get_flash_attn_out_op()
        assert native is not None

        def checked(*args, impl=impl, native=native, **kwargs):
            output = kwargs.pop("output")
            expected = impl._flash_attn_op(*args, **kwargs)[0]
            native(*args, output=output, **kwargs)
            a, b = output.cpu().contiguous(), expected.cpu().contiguous()
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (a.float() - b.float()).abs().max().item()
            impl._flash_out_checks += 1

        impl._flash_attn_out_op = checked if direct else None
    assert count > 0, "FlashAttn backend was not selected"
    return count


def checked_calls(model):
    return sum(getattr(getattr(m, "impl", None), "_flash_out_checks", 0) for m in model.modules())


def serialize(outputs):
    result = []
    for item in outputs:
        sample = item.outputs[0]
        result.append(
            {
                "tokens": sample.token_ids,
                "text": sample.text,
                "logprobs": [{str(k): v.logprob for k, v in probs.items()} for probs in sample.logprobs],
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    llm = LLM(
        model="/mnt/weight/Qwen3.5-27B",
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        gpu_memory_utilization=0.75,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        trust_remote_code=True,
        seed=31203,
        limit_mm_per_prompt={"image": 0, "video": 0},
        mamba_ssm_cache_dtype="float32",
        additional_config={
            "enable_flash_attn": True,
            "enable_cpu_binding": False,
            "enable_flashcomm1": False,
            "weight_nz_mode": 0,
            "ascend_fusion_config": {"fusion_ops_gdn_gate_norm": True, "fusion_ops_mega_gdn_decode": True},
            "weight_prefetch_config": {
                "enabled": True,
                "sync_before_matmul": False,
                "prefetch_ratio": {"attn": {"qkv": 1.0, "o": 1.0}, "mlp": {"gate_up": 1.0, "down": 1.0}},
            },
        },
    )
    prompts = ["\u60a8\u597d\uff0c\u8bf7\u4ecb\u7ecd\u5317\u4eac", "Compute 17 * 23 and explain briefly."]
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for p in prompts
    ]
    params = SamplingParams(temperature=0, max_tokens=24, logprobs=5, seed=31203)
    layers = llm.apply_model(lambda model: set_attention_path(model, False))
    reference = serialize(llm.generate(prompts, params, use_tqdm=False))
    llm.apply_model(lambda model: set_attention_path(model, True))
    actual = serialize(llm.generate(prompts, params, use_tqdm=False))
    assert reference == actual, {"reference": reference, "actual": actual}
    checks = llm.apply_model(checked_calls)
    assert sum(checks) > 0
    result = {
        "model": "Qwen3.5-27B",
        "tensor_parallel_size": 1,
        "eager": True,
        "sync_all": False,
        "layers": layers,
        "bitwise_attention_checks": checks,
        "tokens_and_top5_logprobs_identical": True,
        "outputs": actual,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
