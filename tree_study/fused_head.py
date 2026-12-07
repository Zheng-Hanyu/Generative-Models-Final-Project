"""BF16 TP1 vocabulary projection and greedy reduction without dense logits."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, Maxima, Indices, Rows: tl.constexpr, Vocab: tl.constexpr,
             Hidden: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    tile = tl.program_id(0)
    rows = tl.program_id(1)*M + tl.arange(0,M)
    vocab = tile*N + tl.arange(0,N)
    k = tl.arange(0,K)
    acc = tl.full((M,N), 0, tl.float32)
    for block in range(tl.cdiv(Hidden,K)):
        col = block*K + k
        x = tl.load(X + rows[:,None]*Hidden + col[None,:],
                    (rows[:,None]<Rows) & (col[None,:]<Hidden), 0)
        w = tl.load(W + vocab[:,None]*Hidden + col[None,:],
                    (vocab[:,None]<Vocab) & (col[None,:]<Hidden), 0)
        acc = tl.dot(x, tl.trans(w), acc)
    logits = tl.where(vocab[None,:]<Vocab, acc.to(tl.bfloat16).to(tl.float32), -float("inf"))
    dst = rows*tl.cdiv(Vocab,N) + tile
    tl.store(Maxima+dst, tl.max(logits,1), rows<Rows)
    tl.store(Indices+dst, tile*N+tl.argmax(logits,1,tie_break_left=True), rows<Rows)


@triton.jit
def _reduce(Maxima, Indices, Out, Tiles: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    ix = tl.arange(0,B)
    val = tl.load(Maxima+row*Tiles+ix, ix<Tiles, -float("inf"))
    best = tl.argmax(val,0,tie_break_left=True)
    tl.store(Out+row, tl.load(Indices+row*Tiles+best))


def argmax(x, weight):
    rows, hidden = x.shape
    vocab = weight.shape[0]
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or not weight.is_contiguous():
        raise ValueError("Fused head requires a contiguous BF16 target vocabulary")
    tiles = triton.cdiv(vocab,128)
    maxima = torch.empty((rows,tiles),device=x.device,dtype=torch.bfloat16)
    ids = torch.empty_like(maxima,dtype=torch.int32)
    out = torch.empty(rows,device=x.device,dtype=torch.int64)
    _project[(tiles,triton.cdiv(rows,32))](x.contiguous(),weight,maxima,ids,rows,vocab,hidden,
                                          32,128,64,num_warps=4,num_stages=3)
    _reduce[(rows,)](maxima,ids,out,tiles,triton.next_power_of_2(tiles))
    return out
