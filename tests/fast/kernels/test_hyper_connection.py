"""The fused hyper-connection's hand-written backward against autograd on CPU; torch stands in for the Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from miles.kernels.hyper_connection import hc

N, C, RANK, T, EPS = 4, 8, 6, 5, 1e-6


class _Kernel:
    """``kernel[grid](*tensors, T, N=, C=, BLOCK_C=)`` over a torch function that fills the output tensors."""

    def __init__(self, fill):
        self.fill = fill

    def __getitem__(self, grid):
        return lambda *args, N, C, BLOCK_C: self.fill(*args[:-1])


def _streams(x):
    return x.view(T, N, C)


def _rmsnorm_fwd(x, weight, n, eps):
    rstd = _streams(x.float()).square().mean(-1).add(eps).rsqrt()
    return (_streams(x.float()) * rstd.unsqueeze(-1)).view(T, -1) * (1 + weight.float()), rstd


def _rmsnorm_bwd(x, weight, rstd, dnormed, dx):
    g, x3, r = _streams(dnormed * (1 + weight.float())), _streams(x.float()), rstd.unsqueeze(-1)
    dx.copy_((r * g - x3 * r**3 * (g * x3).mean(-1, keepdim=True)).view(T, -1))


def _mean_fwd(gate, normed, out):
    out.copy_(_streams(gate * normed).mean(1))


def _mean_bwd(dmixed, gate, normed, dgate, dnormed):
    d = (dmixed / N).repeat(1, N)
    dgate.copy_(d * normed)
    dnormed.copy_(d * gate)


@pytest.fixture(autouse=True)
def torch_kernels(monkeypatch):
    monkeypatch.setattr(hc, "grouped_rmsnorm_fwd", _rmsnorm_fwd)
    monkeypatch.setattr(hc, "grouped_rmsnorm_bwd_kernel", _Kernel(_rmsnorm_bwd))
    monkeypatch.setattr(hc, "_gate_mul_mean_fwd_kernel", _Kernel(_mean_fwd))
    monkeypatch.setattr(hc, "_gate_mul_mean_bwd_kernel", _Kernel(_mean_bwd))


def _inputs(*, weights_train: bool):
    torch.manual_seed(0)
    x = torch.randn(T, N * C, requires_grad=True)
    shapes = ((N * C,), (RANK, N * C), (N * C, RANK), (N, N * C))
    return x, [(0.5 * torch.randn(shape)).requires_grad_(weights_train) for shape in shapes]


def _backward(function, *, weights_train: bool = True):
    x, weights = _inputs(weights_train=weights_train)
    mixed, h_post = function(x, *weights, N, EPS)
    (mixed.sin().sum() + h_post.cos().sum()).backward()
    return mixed, h_post, x.grad, [w.grad for w in weights]


def _reference(x, weight, w_down, w_up, w_inject, n, eps):
    normed, _ = _rmsnorm_fwd(x, weight, n, eps)
    gate = torch.sigmoid(F.linear(F.silu(F.linear(normed, w_down) / n), w_up))
    return _streams(gate * normed).mean(1), 2 * torch.sigmoid(F.linear(normed, w_inject) / n)


def test_the_backward_matches_autograd():
    mixed, h_post, dx, dweights = _backward(hc.hc_mix_inject)
    ref_mixed, ref_h_post, ref_dx, ref_dweights = _backward(_reference)
    for ours, reference in zip(
        [mixed, h_post, dx, *dweights], [ref_mixed, ref_h_post, ref_dx, *ref_dweights], strict=True
    ):
        torch.testing.assert_close(ours, reference, rtol=1e-4, atol=1e-6)


def test_frozen_weights_get_no_gradient_and_leave_the_input_gradient_unchanged():
    trained, frozen = _backward(hc.hc_mix_inject), _backward(hc.hc_mix_inject, weights_train=False)
    for a, b in zip(trained[:3], frozen[:3], strict=True):
        assert torch.equal(a, b)
    assert all(grad is not None for grad in trained[3]) and frozen[3] == [None] * 4


def test_one_trained_weight_gets_its_own_gradient():
    everything = _backward(hc.hc_mix_inject)[3]
    for i in range(4):
        x, weights = _inputs(weights_train=False)
        weights[i].requires_grad_(True)
        mixed, h_post = hc.hc_mix_inject(x, *weights, N, EPS)
        (mixed.sin().sum() + h_post.cos().sum()).backward()
        assert torch.equal(weights[i].grad, everything[i])


@pytest.fixture
def tf32_off():
    """The process-wide switch, off for the test (monkeypatch cannot undo it: torch refuses the delattr)."""
    matmul = torch.backends.cuda.matmul
    previous, matmul.allow_tf32 = matmul.allow_tf32, False
    yield matmul
    matmul.allow_tf32 = previous


def test_tf32_covers_every_gate_product_and_no_weight_gradient(monkeypatch, tf32_off):
    """CPU has no TF32: record the switch at each product, and that the caller's setting comes back."""
    matmul, seen, linear = tf32_off, [], F.linear
    monkeypatch.setattr(hc.F, "linear", lambda *args: seen.append(matmul.allow_tf32) or linear(*args))
    reference, seen[:] = _backward(hc.hc_mix_inject), []
    ours = _backward(lambda *args: hc.hc_mix_inject(*args, tf32=True))
    # forward: down, up, inject; backward: the same three again, then up, down, inject transposed
    assert seen == [True] * 9 and matmul.allow_tf32 is False
    assert all(torch.equal(a, b) for a, b in zip(ours[:3], reference[:3], strict=True))
    seen.clear()
    _backward(hc.hc_mix_inject)
    assert seen == [False] * 9


def test_a_failing_tf32_product_restores_the_switch(tf32_off):
    with pytest.raises(RuntimeError):
        hc._linear(torch.ones(2, 3), torch.ones(2, 4), tf32=True)
    assert tf32_off.allow_tf32 is False
