import torch
import torch.nn as nn

CHUNK = 65536


class RelMulScatterMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, tail, etype, head, n):
        out = torch.zeros((n, x.shape[1]), dtype=x.dtype, device=x.device)
        for i in range(0, len(tail), CHUNK):
            out.index_add_(0, head[i:i + CHUNK],
                           x[tail[i:i + CHUNK]] * w[etype[i:i + CHUNK]])
        count = torch.zeros(n, dtype=x.dtype, device=x.device)
        count.index_add_(0, head, torch.ones_like(head, dtype=x.dtype))
        count = count.clamp(min=1).unsqueeze(1)
        ctx.save_for_backward(x, w, tail, etype, head, count)
        return out / count

    @staticmethod
    def backward(ctx, grad):
        x, w, tail, etype, head, count = ctx.saved_tensors
        g_all = grad / count
        gx = torch.zeros_like(x)
        gw = torch.zeros_like(w)
        for i in range(0, len(tail), CHUNK):
            t, e = tail[i:i + CHUNK], etype[i:i + CHUNK]
            g = g_all[head[i:i + CHUNK]]
            gx.index_add_(0, t, g * w[e])
            gw.index_add_(0, e, g * x[t])
        return gx, gw, None, None, None, None


def aggregator_forward(self, GATConv, sl_graph, entity_emb, gene_sl_emb, latent_emb,
                       edge_index, edge_type, interact_mat, weight, disen_weight_att):
    n_entities = entity_emb.shape[0]
    channel = entity_emb.shape[1]
    n_genes = self.n_genes
    n_factors = self.n_factors
    head, tail = edge_index
    entity_agg = RelMulScatterMean.apply(entity_emb, weight, tail, edge_type, head, n_entities)
    latent_emb = torch.mm(nn.Softmax(dim=-1)(disen_weight_att), weight)
    score_ = torch.mm(gene_sl_emb, latent_emb.t())
    score = nn.Softmax(dim=1)(score_).unsqueeze(-1)
    gene_list = [i for i in range(self.n_genes)]
    reidx_dict = dict([(key, self.reindex_dict[key]) for key in gene_list])
    reidx = torch.tensor(list(reidx_dict.values()))
    gene_agg = torch.sparse.mm(interact_mat, entity_emb[reidx])
    output_sl = []
    input_emb = entity_agg[reidx]
    for i in range(self.n_factors):
        output_emb = GATConv[i](sl_graph, input_emb)
        output_emb_i = output_emb * latent_emb[i]
        output_sl.append(output_emb_i)
    output_sl = torch.stack(output_sl)
    output_sl = output_sl.permute(1, 0, 2)
    disen_weight = torch.mm(nn.Softmax(dim=-1)(disen_weight_att),
                            weight).expand(n_genes, n_factors, channel)
    gene_return = gene_agg + (output_sl * score).sum(dim=1)
    return entity_agg, gene_return, output_sl


def check(module, seed=0):
    torch.manual_seed(seed)
    n, c, r, e = 500, 8, 5, 4000
    x = torch.randn(n, c, dtype=torch.float64, requires_grad=True)
    w = torch.randn(r, c, dtype=torch.float64, requires_grad=True)
    head = torch.randint(0, n, (e,))
    tail = torch.randint(0, n, (e,))
    et = torch.randint(0, r, (e,))
    ref = module.scatter_mean(src=x[tail] * w[et], index=head, dim_size=n, dim=0)
    gr = torch.randn(n, c, dtype=torch.float64)
    g1 = torch.autograd.grad((ref * gr).sum(), [x, w])
    out = RelMulScatterMean.apply(x, w, tail, et, head, n)
    g2 = torch.autograd.grad((out * gr).sum(), [x, w])
    return max(float((ref - out).abs().max()), float((g1[0] - g2[0]).abs().max()),
               float((g1[1] - g2[1]).abs().max()))


def pair_batches(num_node, batch_size):
    import numpy as np
    rows, cols = np.triu_indices(num_node, k=1)
    step = batch_size * 10
    return rows, cols, step, (len(rows) + step - 1) // step


@torch.no_grad()
def resumable_scores(model, batch_size, num_node, part_dir, per_part=25, report=100):
    import os
    import time
    import numpy as np
    import scipy.sparse as sp
    os.makedirs(part_dir, exist_ok=True)
    rows, cols, step, n_batch = pair_batches(num_node, batch_size)
    n_part = (n_batch + per_part - 1) // per_part
    device = next(model.parameters()).device
    t0 = time.time()
    done = 0
    for p in range(n_part):
        path = os.path.join(part_dir, "part_%05d.npy" % p)
        if os.path.exists(path):
            continue
        chunk = []
        for b in range(p * per_part, min((p + 1) * per_part, n_batch)):
            s = slice(b * step, (b + 1) * step)
            a = torch.from_numpy(rows[s].astype(np.int64)).to(device)
            c = torch.from_numpy(cols[s].astype(np.int64)).to(device)
            out = model(a, c)[4]
            chunk.append(out.cpu().numpy())
            done += 1
            if report and done % report == 0:
                print("  scored %d batches this run (%d total), %.0f s"
                      % (done, n_batch, time.time() - t0), flush=True)
        np.save(path + ".tmp.npy", np.concatenate(chunk))
        os.replace(path + ".tmp.npy", path)
    flat = np.concatenate([np.load(os.path.join(part_dir, "part_%05d.npy" % p))
                           for p in range(n_part)])
    mat = sp.csr_matrix((flat[:len(rows)], (rows, cols)), shape=(num_node, num_node))
    return mat + mat.T


def final_test_wrapper(original, part_dir, model_path):
    import numpy as np

    def wrapper(model, batch_size, num_node):
        torch.save(model, model_path)
        print("model saved to %s" % model_path, flush=True)
        state = (model.training, model.node_dropout, model.mess_dropout)
        model.eval()
        model.node_dropout = False
        model.mess_dropout = False
        small = 300
        ref = original(model, batch_size, small)
        ref = np.asarray(ref.todense())
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            mine = np.asarray(resumable_scores(model, batch_size, small, tmp, report=0).todense())
        diff = float(np.max(np.abs(ref - mine)))
        print("resumable SLGNN scoring check on %d nodes (dropout off): max |diff| = %.3g"
              % (small, diff), flush=True)
        model.train(state[0])
        model.node_dropout, model.mess_dropout = state[1], state[2]
        if diff > 1e-5:
            raise SystemExit("resumable SLGNN scoring disagrees with final_test")
        return resumable_scores(model, batch_size, num_node, part_dir)

    return wrapper
