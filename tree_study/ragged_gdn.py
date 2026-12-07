"""Keep vLLM projections packed, pad only the GDN mixer and scatter its results."""
import torch
import torch.nn.functional as F


class PackedRaggedWY:
    def __init__(self, verifier, offsets):
        from packed import PackedVerifier
        self.requests = verifier.requests
        self.offsets = offsets
        self.ancestors = verifier.batch_ancestors
        windows = torch.cat([child.window for _, child in self.requests])
        total = windows.shape[0]
        qk = torch.empty((total, 4096), device=windows.device, dtype=torch.float32)
        gates = qk.new_empty((total, 2, 48))
        self.buffers = None, None, windows, None, qk, gates
        self.mixer = PackedVerifier()
        self.mixer.n = max(child.n for _, child in self.requests)
        self.mixer.split_wy = True

    def run(self, layer, qkv, b, a, out, meta):
        slots = meta.spec_state_indices_tensor, meta.num_accepted_tokens
        self.mixer.gdn(layer, qkv, b, a, out, slots, self.buffers,
                       self.requests, self.ancestors, self.offsets)


class RaggedGDN:
    def __init__(self, verifier):
        children = verifier.requests
        self.width = max(child.n for _, child in children)
        self.path_width = max(child.max_path for _, child in children)
        device = children[0][1].depth.device
        packed = []
        dense = []
        self.requests = []
        depth, owners, window, paths = [], [], [], []
        for row, (span, child) in enumerate(children):
            real = torch.arange(child.n, device=device)
            local = F.pad(real, (0, self.width - child.n))
            packed.append(local + span.start)
            dense.append(real + row*self.width)
            self.requests.append((slice(row*self.width, row*self.width+child.n), child))
            depth.append(child.depth[local])
            owners.append(F.pad(child.bits, (0,0,0,self.width-child.n)))
            window.append(child.window[local])
            paths.append(F.pad(child.paths[local], (0,self.path_width-child.max_path)))
        self.to_dense = torch.cat(packed)
        self.to_packed = torch.cat(dense)
        n = len(children) * self.width
        qk = torch.empty((n,4096),device=device,dtype=torch.float32)
        gates = torch.empty((n,2,48),device=device,dtype=torch.float32)
        self.buffers = (torch.stack(depth), torch.stack(owners), torch.stack(window),
                        torch.stack(paths), qk, gates)
        # The mixer inherits the target's state-slot and cache-stride ABI.
        from packed import PackedVerifier
        self.mixer = PackedVerifier()
        self.mixer.n = self.width
        self.mixer.max_path = self.path_width

    def run(self, layer, qkv, b, a, out, meta):
        idx = self.to_dense
        padded = out.new_empty((idx.numel(), *out.shape[1:]))
        self.mixer.gdn(layer, qkv.index_select(0,idx), b.index_select(0,idx), a.index_select(0,idx),
                       padded, (meta.spec_state_indices_tensor, meta.num_accepted_tokens),
                       self.buffers, self.requests)
        torch.index_select(padded, 0, self.to_packed, out=out)
