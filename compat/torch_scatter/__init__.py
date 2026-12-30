import torch


def scatter_mean(src, index, dim=0, dim_size=None):
    if dim != 0:
        raise NotImplementedError("only dim=0 is used by SLGNN")
    if dim_size is None:
        dim_size = int(index.max()) + 1
    out = torch.zeros((dim_size,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    out = out.index_add(0, index, src)
    count = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
    count = count.index_add(0, index, torch.ones_like(index, dtype=src.dtype))
    count = count.clamp(min=1).view((-1,) + (1,) * (src.dim() - 1))
    return out / count
