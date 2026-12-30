import io, sys
p = sys.argv[1]
s = io.open(p, encoding="utf-8").read()
helper = '''

def lowmem_eval_all_data(original, get_feed_dict):
    """Same pairs, order, batch size and padding as eval_all_data, without
    materialising every pair at once.  Checked against the original on a
    small node count before the full run."""

    def scores_dense(sess, model, batch_size, num_node, report=0):
        rows, cols = np.triu_indices(num_node, k=1)
        rows, cols = rows.astype(np.int32), cols.astype(np.int32)
        total = len(rows)
        padded = total + (batch_size - total % batch_size) % batch_size
        out = np.zeros((num_node, num_node), dtype=np.float32)
        zeros = np.zeros(batch_size)
        t0 = time.time()
        for b, start in enumerate(range(0, padded, batch_size)):
            idx = np.arange(start, start + batch_size)
            src = np.where(idx < total, idx, idx - total)
            data = np.c_[rows[src], cols[src], zeros]
            s = model.cal_scores(sess, get_feed_dict(model, data, 0, batch_size))
            keep = idx < total
            out[rows[idx[keep]], cols[idx[keep]]] = s[keep]
            if report and (b + 1) % report == 0:
                print("  scored %d/%d batches, %.0f s" % (
                    b + 1, padded // batch_size, time.time() - t0), flush=True)
        return out + out.T

    def wrapper(sess, model, batch_size, num_node):
        small = 300
        ref = original(sess, model, batch_size, small)
        ref = np.asarray(ref.todense() if hasattr(ref, "todense") else ref)
        mine = scores_dense(sess, model, batch_size, small)
        diff = float(np.max(np.abs(ref - mine)))
        print("low-memory scoring check on %d nodes: max |diff| = %.3g"
              % (small, diff), flush=True)
        if diff > 1e-6:
            raise SystemExit("low-memory scoring disagrees with eval_all_data")
        return scores_dense(sess, model, batch_size, num_node, report=2000)

    return wrapper
'''
if "def lowmem_eval_all_data" not in s:
    anchor = "def pairs(arr):"
    s = s.replace(anchor, helper.lstrip("\n") + "\n\n" + anchor, 1)
old = '''    module.cal_metrics = capture'''
new = '''    module.cal_metrics = capture
    if hasattr(module, "eval_all_data"):
        module.eval_all_data = lowmem_eval_all_data(module.eval_all_data,
                                                    module.get_feed_dict)'''
if "lowmem_eval_all_data(module.eval_all_data" not in s:
    assert s.count(old) == 1
    s = s.replace(old, new)
io.open(p, "w", encoding="utf-8").write(s)
print("patched", p)
