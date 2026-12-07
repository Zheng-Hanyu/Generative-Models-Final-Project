import torch
import triton
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
from act_quant import quantize


def main():
    torch.manual_seed(19)
    from vllm import _custom_ops as ops
    w = torch.randn((256, 17408), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    ws = torch.rand((2, 136), device="cuda")
    for n in (1, 9, 32, 129, 192, 216):
        gate = torch.randn(n, 34816, device="cuda", dtype=torch.bfloat16)
        gate[0, :128] = 0
        def baseline():
            activated = torch.empty_like(gate[:, :gate.size(1)//2], memory_format=torch.contiguous_format)
            torch.ops._C.silu_and_mul(activated, gate)
            return per_token_group_quant_fp8(activated, group_size=128,
                                              column_major_scales=True, use_ue8m0=False)
        ref, ref_scale = baseline()
        q, scale = quantize(gate)
        assert scale.stride() == ref_scale.stride()
        output = ops.cutlass_scaled_mm(q, w.T, scale, ws.T, torch.bfloat16)
        expected = ops.cutlass_scaled_mm(ref, w.T, ref_scale, ws.T, torch.bfloat16)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(scale, ref_scale, rtol=.008, atol=1e-10)
        mismatch = (q.view(torch.uint8) != ref.view(torch.uint8)).float().mean().item()
        error = (q.float() * scale.repeat_interleave(128, 1)
                 - ref.float() * ref_scale.repeat_interleave(128, 1)).abs()
        print(f"rows={n} byte_mismatch={mismatch:.6g} max_abs={error.max().item():.5g}", flush=True)
        assert mismatch < .001 and error.max().item() < .2
        print(f"rows={n} different_fp8={mismatch:.6g} max_abs={error.max().item():.5g} "
              f"separate_us={1000*triton.testing.do_bench(baseline):.2f} "
              f"fused_us={1000*triton.testing.do_bench(lambda: quantize(gate)):.2f}")


if __name__ == "__main__":
    main()
