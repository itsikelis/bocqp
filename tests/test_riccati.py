import numpy as np
import pytest
import torch

import diffsqp
from diffsqp import _diffsqp
from problems import random_problem
from reference import kkt_reference

DTYPES = [torch.float64, torch.float32]
HAS_CUDA = diffsqp.has_cuda and torch.cuda.is_available()
# (B, H, nx, nu, nc); nc == 0 -> typical Riccati kernel, nc >= 1 -> equality-constrained kernel
CASES = [
    (1, 1, 2, 1, 0), (3, 5, 3, 2, 0), (4, 10, 4, 3, 0), (2, 7, 5, 4, 0),
    (3, 5, 3, 2, 1), (4, 10, 4, 3, 2), (2, 8, 5, 5, 3), (1, 4, 2, 3, 2),
]


def solve(prob, **kw):
    """Dispatch to the kernel matching the problem (constrained iff it has C/D/d)."""
    return (diffsqp.riccati_solve_eq if "C" in prob else diffsqp.riccati_solve)(**prob, **kw)


def assert_close(a, b, dtype, what):
    if b.numel() == 0:
        assert a.numel() == 0
        return
    scale = max(1.0, b.abs().max().item())
    atol = 1e-8 if dtype == torch.float64 else 1e-2
    err = (a.cpu().double() - b).abs().max().item()
    assert err <= atol * scale, f"{what}: max err {err:.3e} (scale {scale:.2e})"


@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: "B%d_H%d_nx%d_nu%d_nc%d" % c)
@pytest.mark.parametrize("gamma", [0.0, 0.3])
def test_matches_kkt_reference(case, dtype, gamma, device):
    Bsz, H, nx, nu, nc = case
    prob = random_problem(Bsz, H, nx, nu, nc, dtype=dtype, device=device, seed=sum(case))
    out = solve(prob, gamma=gamma)
    ref = kkt_reference(prob, gamma=gamma)  # sees exactly the (rounded) inputs the solver saw
    keys = ("dx", "du", "mu") + (("nu",) if nc else ())
    for k in keys:
        assert_close(out[k], ref[k], dtype, k)


def test_output_keys():
    p = random_problem(1, 3, 3, 2, 0)
    assert set(diffsqp.riccati_solve(**p)) == {"dx", "du", "Ku", "ku", "P", "p", "mu"}
    p = random_problem(1, 3, 3, 3, 1)
    assert set(diffsqp.riccati_solve_eq(**p)) == {"dx", "du", "Ku", "ku", "P", "p", "mu", "Knu", "knu", "nu"}


@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize("nc", [0, 2])
def test_feasibility(nc, dtype, device):
    Bsz, H, nx, nu = 3, 12, 4, 3
    prob = random_problem(Bsz, H, nx, nu, nc, dtype=dtype, device=device, seed=11)
    o = solve(prob)
    dyn = o["dx"][:, 1:] - (prob["A"] @ o["dx"][:, :-1, :, None]).squeeze(-1) \
        - (prob["B"] @ o["du"][..., None]).squeeze(-1) - prob["b"]
    assert dyn.abs().max() < (1e-9 if dtype == torch.float64 else 1e-3)
    assert o["dx"][:, 0].abs().max() == 0
    if nc:
        res = (prob["C"] @ o["dx"][:, :-1, :, None]).squeeze(-1) \
            + (prob["D"] @ o["du"][..., None]).squeeze(-1) + prob["d"]
        # R_ext has a -eps*I block, so the residual is exactly eps * nu.
        bound = 2e-8 * o["nu"].abs().max() + (1e-9 if dtype == torch.float64 else 1e-3)
        assert res.abs().max() < bound


def test_policy_reproduces_trajectory(device):
    # du_k = Ku_k dx_k + ku_k and mu_k = P_k dx_k + p_k for both kernels.
    for nc in (0, 2):
        prob = random_problem(2, 6, 4, 3, nc, device=device, seed=21)
        o = solve(prob)
        du = (o["Ku"] @ o["dx"][:, :-1, :, None]).squeeze(-1) + o["ku"]
        torch.testing.assert_close(du, o["du"], rtol=1e-10, atol=1e-10)
        mu = (o["P"] @ o["dx"][..., None]).squeeze(-1) + o["p"]
        torch.testing.assert_close(mu, o["mu"], rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA")
@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize("nc", [0, 2])
def test_cpu_cuda_parity(nc, dtype):
    prob = random_problem(5, 9, 6, 4, nc, dtype=dtype, seed=5)
    cpu = solve(prob)
    gpu = solve({k: v.cuda() for k, v in prob.items()})
    assert cpu.keys() == gpu.keys()
    for k in cpu:
        scale = max(1.0, cpu[k].abs().max().item()) if cpu[k].numel() else 1.0
        atol = (1e-9 if dtype == torch.float64 else 1e-3) * scale
        torch.testing.assert_close(gpu[k].cpu(), cpu[k], rtol=0, atol=atol)


@pytest.mark.parametrize("nc", [0, 2])
def test_batch_independence(nc, device):
    prob = random_problem(4, 6, 4, 3, nc, device=device, seed=3)
    full = solve(prob)
    i = 2
    single = solve({k: v[i : i + 1] for k, v in prob.items()})
    for k in full:
        torch.testing.assert_close(single[k][0], full[k][i], rtol=1e-12, atol=1e-12)


def test_vacuous_constraint_equals_unconstrained_kernel():
    # Typical Riccati (Cholesky) vs. the constrained kernel with C=D=d=0 (-eps*nu = 0).
    prob = random_problem(2, 6, 3, 3, 0, seed=8)
    a = diffsqp.riccati_solve(**prob)
    z = lambda *s: torch.zeros(*s, dtype=torch.float64)
    b = diffsqp.riccati_solve_eq(**prob, C=z(2, 6, 1, 3), D=z(2, 6, 1, 3), d=z(2, 6, 1))
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=1e-6, atol=1e-6)
    assert b["nu"].abs().max() == 0


def test_dlpack_numpy_interop():
    B, H, nx, nu, nc = 2, 5, 3, 3, 1
    shapes = dict(dx=(B, H + 1, nx), du=(B, H, nu), Ku=(B, H, nu, nx), ku=(B, H, nu),
                  P=(B, H + 1, nx, nx), p=(B, H + 1, nx), mu=(B, H + 1, nx))
    eq_shapes = dict(shapes, Knu=(B, H, nc, nx), knu=(B, H, nc), nu=(B, H, nc))

    prob = random_problem(B, H, nx, nu, 0, seed=2)
    ref = diffsqp.riccati_solve(**prob)
    outs = {k: np.empty(s) for k, s in shapes.items()}
    _diffsqp.riccati({k: v.numpy() for k, v in prob.items()}, outs, 0.0)
    for k in outs:
        np.testing.assert_allclose(outs[k], ref[k].numpy(), rtol=1e-12, atol=1e-12)

    prob = random_problem(B, H, nx, nu, nc, seed=2)
    ref = diffsqp.riccati_solve_eq(**prob)
    outs = {k: np.empty(s) for k, s in eq_shapes.items()}
    _diffsqp.riccati_eq({k: v.numpy() for k, v in prob.items()}, outs, 0.0, 1e-8)
    for k in outs:
        np.testing.assert_allclose(outs[k], ref[k].numpy(), rtol=1e-12, atol=1e-12)


def test_input_validation():
    prob = random_problem(2, 5, 3, 2, 0, seed=1)
    outs = {k: torch.empty_like(v) for k, v in diffsqp.riccati_solve(**prob).items()}

    with pytest.raises((TypeError, ValueError)):                      # wrong dtype
        _diffsqp.riccati(dict(prob, A=prob["A"].float()), outs)
    with pytest.raises(TypeError):                                    # non-contiguous
        _diffsqp.riccati(dict(prob, Q=prob["Q"].transpose(-1, -2)), outs)
    with pytest.raises(ValueError):                                   # wrong shape (needs H+1)
        _diffsqp.riccati(dict(prob, q=torch.empty(2, 5, 3, dtype=torch.float64)), outs)
    with pytest.raises(KeyError):                                     # missing input
        _diffsqp.riccati({k: v for k, v in prob.items() if k != "S"}, outs)

    # constrained kernel: nc must satisfy 1 <= nc <= nu
    cprob = random_problem(2, 5, 3, 3, 2, seed=1)
    couts = {k: torch.empty_like(v) for k, v in diffsqp.riccati_solve_eq(**cprob).items()}
    empty = lambda *s: torch.empty(*s, dtype=torch.float64)
    with pytest.raises(ValueError):
        _diffsqp.riccati_eq(dict(prob, C=empty(2, 5, 0, 3), D=empty(2, 5, 0, 2), d=empty(2, 5, 0)),
                            dict(outs, Knu=empty(2, 5, 0, 3), knu=empty(2, 5, 0), nu=empty(2, 5, 0)))
    with pytest.raises(ValueError):
        _diffsqp.riccati_eq(dict(cprob, C=empty(2, 5, 4, 3), D=empty(2, 5, 4, 3), d=empty(2, 5, 4)), couts)
