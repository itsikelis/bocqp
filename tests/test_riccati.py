import numpy as np
import pytest
import torch

import diffsqp
from diffsqp import _diffsqp

import problems
import reference

DTYPES = [torch.float64, torch.float32]
HAS_CUDA = diffsqp.has_cuda and torch.cuda.is_available()
# (n_batch, horizon, n_x, n_u, n_h); n_h == 0 -> typical Riccati kernel, n_h >= 1 -> equality-constrained kernel
CASES = [
    (1, 2, 2, 1, 0),
    (3, 6, 3, 2, 0),
    (4, 11, 4, 3, 0),
    (2, 8, 5, 4, 0),
    (3, 6, 3, 2, 1),
    (4, 11, 4, 3, 2),
    (2, 9, 5, 5, 3),
    (1, 5, 2, 3, 2),
]


def assert_close(a, b, dtype, what):
    if b.numel() == 0:
        assert a.numel() == 0
        return
    scale = max(1.0, b.abs().max().item())
    atol = 1e-8 if dtype == torch.float64 else 1e-2
    err = (a.cpu().double() - b).abs().max().item()
    assert err <= atol * scale, f"{what}: max err {err:.3e} (scale {scale:.2e})"


@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: "nb{}_hor{}_nx{}_nu{}_nh{}".format(*c)
)
@pytest.mark.parametrize("gamma", [0.0, 0.3])
def test_matches_kkt_reference(case, dtype, gamma, device):
    n_batch, horizon, n_x, n_u, n_h = case
    prob = problems.random_problem(
        n_batch,
        horizon,
        n_x,
        n_u,
        n_h,
        dtype=dtype,
        device=device,
        seed=sum(case),
    )
    eps = 1e-3 if dtype == torch.float32 else 1e-8
    out = diffsqp.riccati_solve(**prob, gamma=gamma, eps=eps)
    ref = reference.kkt_reference(
        prob, gamma=gamma, eps=eps
    )  # sees exactly the (rounded) inputs the solver saw
    keys = ("dx", "du", "mu") + (("nu",) if n_h else ())
    for k in keys:
        assert_close(out[k], ref[k], dtype, k)


@pytest.mark.parametrize("n_h", [0, 4])
def test_long_horizon_stays_accurate(n_h, device):
    # With equality rows the recursion amplifies the antisymmetric roundoff
    # of P by ~1e14 over 30 stages: without symmetrizing P, P_0 turns
    # indefinite and dx is off by O(1).
    prob = problems.random_problem(4, 30, 12, 8, n_h, device=device, seed=1)
    out = diffsqp.riccati_solve(**prob)
    ref = reference.kkt_reference(prob)
    for k in ("dx", "du", "mu") + (("nu",) if n_h else ()):
        assert_close(out[k], ref[k], torch.float64, k)
    P = out["P"].cpu()
    assert torch.equal(P, P.mT)
    assert torch.linalg.eigvalsh(P).min() > 0


def test_output_keys():
    p = problems.random_problem(1, 4, 3, 2, 0)
    assert set(diffsqp.riccati_solve(**p)) == {
        "dx",
        "du",
        "Ku",
        "ku",
        "P",
        "p",
        "mu",
    }
    p = problems.random_problem(1, 4, 3, 3, 1)
    assert set(diffsqp.riccati_solve(**p)) == {
        "dx",
        "du",
        "Ku",
        "ku",
        "P",
        "p",
        "mu",
        "Knu",
        "knu",
        "nu",
    }


@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize("n_h", [0, 2])
def test_feasibility(n_h, dtype, device):
    n_batch, horizon, n_x, n_u = 3, 13, 4, 3
    prob = problems.random_problem(
        n_batch, horizon, n_x, n_u, n_h, dtype=dtype, device=device, seed=11
    )
    o = diffsqp.riccati_solve(**prob)
    dyn = (
        o["dx"][:, 1:]
        - (prob["A"] @ o["dx"][:, :-1, :, None]).squeeze(-1)
        - (prob["B"] @ o["du"][..., None]).squeeze(-1)
        - prob["b"]
    )
    assert dyn.abs().max() < (1e-9 if dtype == torch.float64 else 1e-3)
    assert o["dx"][:, 0].abs().max() == 0
    if n_h:
        res = (
            (prob["C"] @ o["dx"][:, :-1, :, None]).squeeze(-1)
            + (prob["D"] @ o["du"][..., None]).squeeze(-1)
            + prob["d"]
        )
        # R_ext has a -eps*I block, so the residual is exactly eps * nu.
        bound = 2e-8 * o["nu"].abs().max() + (
            1e-9 if dtype == torch.float64 else 1e-3
        )
        assert res.abs().max() < bound


def test_policy_reproduces_trajectory(device):
    # du_k = Ku_k dx_k + ku_k and mu_k = P_k dx_k + p_k for both kernels.
    for n_h in (0, 2):
        prob = problems.random_problem(2, 7, 4, 3, n_h, device=device, seed=21)
        o = diffsqp.riccati_solve(**prob)
        du = (o["Ku"] @ o["dx"][:, :-1, :, None]).squeeze(-1) + o["ku"]
        torch.testing.assert_close(du, o["du"], rtol=1e-10, atol=1e-10)
        mu = (o["P"] @ o["dx"][..., None]).squeeze(-1) + o["p"]
        torch.testing.assert_close(mu, o["mu"], rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA")
@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize("n_h", [0, 2])
def test_cpu_cuda_parity(n_h, dtype):
    prob = problems.random_problem(5, 10, 6, 4, n_h, dtype=dtype, seed=5)
    cpu = diffsqp.riccati_solve(**prob)
    gpu = diffsqp.riccati_solve(**{k: v.cuda() for k, v in prob.items()})
    assert cpu.keys() == gpu.keys()
    for k in cpu:
        scale = max(1.0, cpu[k].abs().max().item()) if cpu[k].numel() else 1.0
        atol = (1e-9 if dtype == torch.float64 else 1e-3) * scale
        torch.testing.assert_close(gpu[k].cpu(), cpu[k], rtol=0, atol=atol)


@pytest.mark.parametrize("n_h", [0, 2])
def test_batch_independence(n_h, device):
    prob = problems.random_problem(4, 7, 4, 3, n_h, device=device, seed=3)
    full = diffsqp.riccati_solve(**prob)
    i = 2
    single = diffsqp.riccati_solve(**{k: v[i : i + 1] for k, v in prob.items()})
    for k in full:
        torch.testing.assert_close(
            single[k][0], full[k][i], rtol=1e-12, atol=1e-12
        )


def test_vacuous_constraint_equals_unconstrained_kernel():
    # Typical Riccati (Cholesky) vs. the constrained kernel with C=D=d=0 (-eps*nu = 0).
    prob = problems.random_problem(2, 7, 3, 3, 0, seed=8)
    a = diffsqp.riccati_solve(**prob)

    def z(*s):
        return torch.zeros(*s, dtype=torch.float64)

    b = diffsqp.riccati_solve(
        **prob, C=z(2, 6, 1, 3), D=z(2, 6, 1, 3), d=z(2, 6, 1)
    )
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=1e-6, atol=1e-6)
    assert b["nu"].abs().max() == 0


def test_partial_equality_inputs_rejected():
    prob = problems.random_problem(2, 6, 3, 3, 1, seed=1)
    with pytest.raises(ValueError):
        diffsqp.riccati_solve(**{k: v for k, v in prob.items() if k != "d"})


def test_dlpack_numpy_interop():
    n_batch, horizon, n_x, n_u, n_h = 2, 6, 3, 3, 1
    shapes = dict(
        dx=(n_batch, horizon, n_x),
        du=(n_batch, horizon - 1, n_u),
        Ku=(n_batch, horizon - 1, n_u, n_x),
        ku=(n_batch, horizon - 1, n_u),
        P=(n_batch, horizon, n_x, n_x),
        p=(n_batch, horizon, n_x),
        mu=(n_batch, horizon, n_x),
    )
    eq_shapes = dict(
        shapes,
        Knu=(n_batch, horizon - 1, n_h, n_x),
        knu=(n_batch, horizon - 1, n_h),
        nu=(n_batch, horizon - 1, n_h),
    )

    prob = problems.random_problem(n_batch, horizon, n_x, n_u, 0, seed=2)
    ref = diffsqp.riccati_solve(**prob)
    outs = {k: np.empty(s) for k, s in shapes.items()}
    _diffsqp.riccati({k: v.numpy() for k, v in prob.items()}, outs, 0.0)
    for k in outs:
        np.testing.assert_allclose(
            outs[k], ref[k].numpy(), rtol=1e-12, atol=1e-12
        )

    prob = problems.random_problem(n_batch, horizon, n_x, n_u, n_h, seed=2)
    ref = diffsqp.riccati_solve(**prob)
    outs = {k: np.empty(s) for k, s in eq_shapes.items()}
    _diffsqp.riccati({k: v.numpy() for k, v in prob.items()}, outs, 0.0, 1e-8)
    for k in outs:
        np.testing.assert_allclose(
            outs[k], ref[k].numpy(), rtol=1e-12, atol=1e-12
        )


def test_input_validation():
    prob = problems.random_problem(2, 6, 3, 2, 0, seed=1)
    outs = {
        k: torch.empty_like(v) for k, v in diffsqp.riccati_solve(**prob).items()
    }

    with pytest.raises((TypeError, ValueError)):  # wrong dtype
        _diffsqp.riccati(dict(prob, A=prob["A"].float()), outs)
    with pytest.raises(TypeError):  # non-contiguous
        _diffsqp.riccati(dict(prob, Q=prob["Q"].transpose(-1, -2)), outs)
    with pytest.raises(
        ValueError
    ):  # wrong shape (needs horizon = A.shape[1] + 1)
        _diffsqp.riccati(
            dict(prob, q=torch.empty(2, 5, 3, dtype=torch.float64)), outs
        )
    with pytest.raises(KeyError):  # missing input
        _diffsqp.riccati({k: v for k, v in prob.items() if k != "S"}, outs)

    # constrained kernel: n_h must satisfy 1 <= n_h <= n_u
    cprob = problems.random_problem(2, 6, 3, 3, 2, seed=1)
    couts = {
        k: torch.empty_like(v)
        for k, v in diffsqp.riccati_solve(**cprob).items()
    }

    def empty(*s):
        return torch.empty(*s, dtype=torch.float64)

    with pytest.raises(ValueError):
        _diffsqp.riccati(
            dict(
                prob, C=empty(2, 5, 0, 3), D=empty(2, 5, 0, 2), d=empty(2, 5, 0)
            ),
            dict(
                outs,
                Knu=empty(2, 5, 0, 3),
                knu=empty(2, 5, 0),
                nu=empty(2, 5, 0),
            ),
        )
    with pytest.raises(ValueError):
        _diffsqp.riccati(
            dict(
                cprob,
                C=empty(2, 5, 4, 3),
                D=empty(2, 5, 4, 3),
                d=empty(2, 5, 4),
            ),
            couts,
        )
