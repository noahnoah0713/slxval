import torch

__version__ = "compat"


class Graph(object):
    def __init__(self, src, dst, num_nodes):
        self.src = src
        self.dst = dst
        self.num_nodes_ = num_nodes

    def num_nodes(self):
        return self.num_nodes_

    def in_degrees(self):
        return torch.bincount(self.dst, minlength=self.num_nodes_)

    def to(self, device):
        return Graph(self.src.to(device), self.dst.to(device), self.num_nodes_)


def graph(data, num_nodes=None):
    src, dst = (torch.as_tensor(x).long() for x in data)
    if num_nodes is None:
        num_nodes = int(max(src.max(), dst.max())) + 1
    return Graph(src, dst, num_nodes)
