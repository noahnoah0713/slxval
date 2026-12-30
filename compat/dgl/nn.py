import torch
import torch.nn as nn


CHUNK = 16384


class UMulESum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fs, a, src, dst, n):
        out = torch.zeros((n,) + tuple(fs.shape[1:]), dtype=fs.dtype, device=fs.device)
        for i in range(0, len(src), CHUNK):
            s, d = src[i:i + CHUNK], dst[i:i + CHUNK]
            out.index_add_(0, d, fs[s] * a[i:i + CHUNK])
        ctx.save_for_backward(fs, a, src, dst)
        return out

    @staticmethod
    def backward(ctx, grad):
        fs, a, src, dst = ctx.saved_tensors
        gfs = torch.zeros_like(fs)
        ga = torch.empty_like(a)
        for i in range(0, len(src), CHUNK):
            s, d = src[i:i + CHUNK], dst[i:i + CHUNK]
            g = grad[d]
            gfs.index_add_(0, s, g * a[i:i + CHUNK])
            ga[i:i + CHUNK] = (g * fs[s]).sum(dim=-1, keepdim=True)
        return gfs, ga, None, None, None


def edge_softmax(dst, e, num_nodes):
    shape = (num_nodes,) + tuple(e.shape[1:])
    idx = dst.view(-1, *([1] * (e.dim() - 1))).expand_as(e)
    emax = torch.full(shape, float("-inf"), dtype=e.dtype, device=e.device)
    emax = emax.scatter_reduce(0, idx, e, reduce="amax", include_self=True)
    ex = torch.exp(e - emax[dst])
    den = torch.zeros(shape, dtype=e.dtype, device=e.device).index_add(0, dst, ex)
    return ex / den[dst]


class GATConv(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads, feat_drop=0.0, attn_drop=0.0,
                 negative_slope=0.2, residual=False, activation=None,
                 allow_zero_in_degree=False, bias=True):
        super(GATConv, self).__init__()
        self._num_heads = num_heads
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._allow_zero_in_degree = allow_zero_in_degree
        self.fc = nn.Linear(in_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.attn_r = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.has_linear_res = False
        self.has_explicit_bias = False
        if residual:
            if in_feats != out_feats * num_heads:
                self.res_fc = nn.Linear(in_feats, num_heads * out_feats, bias=bias)
                self.has_linear_res = True
            else:
                self.res_fc = nn.Identity()
        else:
            self.register_buffer("res_fc", None)
        if bias and not self.has_linear_res:
            self.bias = nn.Parameter(torch.FloatTensor(size=(num_heads * out_feats,)))
            self.has_explicit_bias = True
        else:
            self.register_buffer("bias", None)
        self.reset_parameters()
        self.activation = activation

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        if self.has_explicit_bias:
            nn.init.constant_(self.bias, 0)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)
            if self.res_fc.bias is not None:
                nn.init.constant_(self.res_fc.bias, 0)

    def forward(self, graph, feat):
        if not self._allow_zero_in_degree and bool((graph.in_degrees() == 0).any()):
            raise RuntimeError("There are 0-in-degree nodes in the graph")
        n = graph.num_nodes()
        h = self.feat_drop(feat)
        fs = self.fc(h).view(-1, self._num_heads, self._out_feats)
        el = (fs * self.attn_l).sum(dim=-1).unsqueeze(-1)
        er = (fs * self.attn_r).sum(dim=-1).unsqueeze(-1)
        e = self.leaky_relu(el[graph.src] + er[graph.dst])
        a = self.attn_drop(edge_softmax(graph.dst, e, n))
        rst = UMulESum.apply(fs, a, graph.src, graph.dst, n)
        if self.res_fc is not None:
            rst = rst + self.res_fc(h).view(h.shape[0], -1, self._out_feats)
        if self.has_explicit_bias:
            rst = rst + self.bias.view(1, -1, self._out_feats)
        if self.activation:
            rst = self.activation(rst)
        return rst
