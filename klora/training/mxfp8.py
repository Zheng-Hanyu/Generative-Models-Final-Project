"""MXFP8 E4M3 block-32 quantize/dequantize matching vLLM's portable reference."""
import torch

BLOCK_SIZE = 32
FP8_DTYPE = torch.float8_e4m3fn


def mxfp8_qdq(weight: torch.Tensor) -> torch.Tensor:
    """Return BF16/FP32 QDQ values using one UE8M0 scale per row of 32 values."""
    if weight.shape[-1] % BLOCK_SIZE:
        raise ValueError(f"Last dimension must be divisible by {BLOCK_SIZE}: {weight.shape}")
    original_shape = weight.shape
    with torch.no_grad():
        values = weight.detach().to(torch.float32)
        blocks = values.reshape(*original_shape[:-1], original_shape[-1] // BLOCK_SIZE, BLOCK_SIZE)
        amax = blocks.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
        scale = (torch.ceil(torch.log2(amax / torch.finfo(FP8_DTYPE).max)) + 127.0).clamp(0, 254)
        descale = torch.exp2(scale - 127.0).unsqueeze(-1)
        quantized = (blocks / descale).to(FP8_DTYPE)
        return (quantized.to(torch.float32) * descale).reshape(original_shape).to(weight.dtype)


def mxfp8_qdq_ste(weight: torch.Tensor) -> torch.Tensor:
    """Use MXFP8 QDQ in the forward pass and the identity gradient in backward."""
    return weight + (mxfp8_qdq(weight) - weight).detach()
