"""
One training step for RULNet with the LSTM split across threads.

PyTorch's CPU LSTM gains almost nothing from extra threads. Here the convolution
and batch norm still see the whole batch, then the LSTM and output layers run on
chunks in parallel and their gradients are added. For a sum-of-squares loss this
gives the same gradient as the ordinary step (tests/v3/test_training.py).
"""
from concurrent.futures import ThreadPoolExecutor

import torch

WORKERS = 6


def parallel_reconstruction_step(net, x, pool, workers=WORKERS):
    """Set the gradients of the autoencoder's mean squared error, computed in chunks."""
    parameters = list(net.parameters())

    def chunk(part):
        loss = ((net(part) - part) ** 2).sum() / x.numel()
        return loss.item(), torch.autograd.grad(loss, parameters)

    results = list(pool.map(chunk, x.chunk(workers)))
    for i, p in enumerate(parameters):
        p.grad = sum(grads[i] for _, grads in results)
    return sum(loss for loss, _ in results)


class ParallelStep:
    def __init__(self, net, workers=WORKERS):
        torch.set_num_threads(1)
        self.net = net
        self.tail = list(net.bilstm.parameters()) + list(net.fc.parameters())
        self.workers = workers
        self.pool = ThreadPoolExecutor(workers)

    def _chunk(self, args):
        x, y, total = args
        out, _ = self.net.bilstm(x)
        loss = ((self.net.fc(out[:, -1]).squeeze(1) - y) ** 2).sum() / total
        return loss.item(), torch.autograd.grad(loss, [x, *self.tail])

    def backward(self, x, y):
        """Set every gradient for the mean squared error of this batch. Returns the loss."""
        features = self.net.cnn(x.permute(0, 2, 1)).permute(0, 2, 1)
        chunks = [c.requires_grad_() for c in features.detach().chunk(self.workers)]
        results = list(self.pool.map(self._chunk, zip(chunks, y.chunk(self.workers), [len(y)] * len(chunks))))
        features.backward(torch.cat([grads[0] for _, grads in results]))
        for i, p in enumerate(self.tail, start=1):
            p.grad = sum(grads[i] for _, grads in results)
        return sum(loss for loss, _ in results)
