import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--num-node", type=int, default=9845)
    args = p.parse_args(argv)

    src = os.path.join(args.work, "SL_benchmark", "src")
    out = os.path.join(args.work, "out")
    sys.path.insert(0, os.path.join(HERE, "compat"))
    sys.path.insert(0, src)
    os.chdir(src)
    import torch
    import models.slgnn as slgnn_model
    import utils.slgnn_utils as slgnn_utils
    import slgnn_lowmem
    slgnn_model.device = "cpu"
    slgnn_utils.device = "cpu"
    slgnn_model.Aggregator.forward = slgnn_lowmem.aggregator_forward

    model = torch.load(os.path.join(out, "slgnn_model.pt"), weights_only=False,
                       map_location="cpu")
    model.device = torch.device("cpu")
    print("model loaded; training mode %s, node dropout %s, message dropout %s"
          % (model.training, model.node_dropout, model.mess_dropout), flush=True)
    t = time.time()
    mat = slgnn_lowmem.resumable_scores(model, args.batch_size, args.num_node,
                                        os.path.join(out, "slgnn_parts"))
    score = np.asarray(mat.todense(), dtype=np.float32)
    score[range(args.num_node), range(args.num_node)] = 0
    np.save(os.path.join(out, "scores_slgnn.npy"), score)
    print("scores_slgnn.npy written in %.0f s" % (time.time() - t), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
