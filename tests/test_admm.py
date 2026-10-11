import dataclasses

import pytest
import torch

import diffsqp

import problems
import reference

DTYPES = [torch.float64, torch.float32]
HAS_CUDA = diffsqp.has_cuda and torch.cuda.is_available()
STRATEGIES = ["fixed", "residual_balancing", "osqp"]
# (n_batch, horizon, n_x, n_u, n_h, n_c); n_h >= 1 -> equality-constrained inner recursion
CASES = [
    (3, 6, 3, 2, 0, 2),
    (2, 9, 4, 3, 0, 3),
    (3, 7, 4, 3, 1, 2),
    (2, 5, 2, 3, 2, 4),
]
TIGHT = dict(eps_abs=1e-10, eps_rel=1e-10, max_iter=20000)


def setup(case, kind="box", dtype=torch.float64, device="cpu", seed=None):
    n_batch, horizon, n_x, n_u, n_h, n_c = case
    seed = sum(case) if seed is None else seed
    prob = problems.random_problem(
        n_batch, horizon, n_x, n_u, n_h, dtype=dtype, device=device, seed=seed
    )
    return prob, problems.random_constraints(prob, n_c, kind, seed=seed + 1)


def mv(A, x):
    return (A @ x[..., None]).squeeze(-1)


def scaled_err(a, b):
    b = b.cpu().double()
    return (a.cpu().double() - b).abs().max().item() / max(
        1.0, b.abs().max().item()
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: "nb{}_hor{}_nx{}_nu{}_nh{}_nc{}".format(*c)
)
@pytest.mark.parametrize("lqr_mode", ["full", "cached"])
def test_iterates_match_reference(case, dtype, lqr_mode, device):
    # Fixed rho, no early stop: k iterations must reproduce the dense reference iterate-by-iterate.
    prob, cons = setup(case, dtype=dtype, device=device)
    s = diffsqp.AdmmSettings(
        rho_strategy="fixed",
        eps_abs=0.0,
        eps_rel=0.0,
        max_iter=15,
        rho0=0.5,
        lqr_mode=lqr_mode,
    )
    out = diffsqp.admm_solve(**prob, **cons, settings=s)
    ref = reference.admm_reference(prob, cons, s, 15)
    assert (out["iters"] == 15).all() and (
        out["status"] == diffsqp.QpStatus.MAX_ITER
    ).all()
    tol = 1e-8 if dtype == torch.float64 else 1e-2
    for k in ("dx", "du", "ineq_mult"):
        assert scaled_err(out[k], ref[k]) < tol, k
    assert scaled_err(out["state"]["z"], ref["z"]) < tol


@pytest.mark.parametrize("strategy", ["residual_balancing", "osqp"])
@pytest.mark.parametrize("n_h", [0, 1])
def test_cached_equals_full(strategy, n_h, device):
    case = (3, 8, 4, 3, n_h, 3)
    prob, cons = setup(case, device=device)
    # Stop well before convergence: once the residuals are at roundoff level, the discrete rho
    # decisions of the two modes may legitimately differ.
    base = diffsqp.AdmmSettings(
        rho_strategy=strategy,
        eps_abs=0.0,
        eps_rel=0.0,
        max_iter=60,
        rho_update_every=10,
    )
    full = diffsqp.admm_solve(
        **prob, **cons, settings=dataclasses.replace(base, lqr_mode="full")
    )
    cached = diffsqp.admm_solve(
        **prob, **cons, settings=dataclasses.replace(base, lqr_mode="cached")
    )
    assert (full["state"]["rho_bar"] != base.rho0).any(), (
        "rho never changed; test is vacuous"
    )
    for k in ("dx", "du", "mu", "ineq_mult") + (("nu",) if n_h else ()):
        assert scaled_err(cached[k], full[k]) < 1e-9, k
    torch.testing.assert_close(
        cached["state"]["rho_bar"], full["state"]["rho_bar"], rtol=1e-8, atol=0
    )


def kkt_residuals(prob, cons, out):
    """Feasibility / stationarity of the original QP at the ADMM solution (float64 tensors)."""
    P = {k: v.cpu().double() for k, v in prob.items()}
    M, N, n, lb, ub = (
        cons[k].cpu().double() for k in ("M", "N", "n", "lb", "ub")
    )
    dx, du, mu, xi = (
        out[k].cpu().double() for k in ("dx", "du", "mu", "ineq_mult")
    )
    v = mv(M, dx) + n
    v[:, :-1] += mv(N, du)
    viol = torch.maximum(lb - v, v - ub).clamp(min=0).max().item()
    dyn = (
        (dx[:, 1:] - mv(P["A"], dx[:, :-1]) - mv(P["B"], du) - P["b"])
        .abs()
        .max()
        .item()
    )
    # stationarity in dx_k (k >= 1) and du_k with mu_k = multiplier of dx_k's dynamics row
    Mt, Nt = M.transpose(-1, -2), N.transpose(-1, -2)
    gx = mv(P["Q"], dx) + P["q"] - mu + mv(Mt, xi)
    gx[:, :-1] += mv(P["S"].transpose(-1, -2), du) + mv(
        P["A"].transpose(-1, -2), mu[:, 1:]
    )
    gu = (
        mv(P["R"], du)
        + P["r"]
        + mv(P["S"], dx[:, :-1])
        + mv(P["B"].transpose(-1, -2), mu[:, 1:])
        + mv(Nt, xi[:, :-1])
    )
    if "C" in P:
        nu = out["nu"].cpu().double()
        gx[:, :-1] += mv(P["C"].transpose(-1, -2), nu)
        gu += mv(P["D"].transpose(-1, -2), nu)
    stat = max(gx[:, 1:].abs().max().item(), gu.abs().max().item())
    return viol, dyn, stat, v


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: "nb{}_hor{}_nx{}_nu{}_nh{}_nc{}".format(*c)
)
def test_converged_kkt(case, strategy, device):
    prob, cons = setup(case, device=device)
    out = diffsqp.admm_solve(
        **prob,
        **cons,
        settings=diffsqp.AdmmSettings(rho_strategy=strategy, **TIGHT),
    )
    assert (out["status"] == diffsqp.QpStatus.SOLVED).all(), out["status"]
    viol, dyn, stat, v = kkt_residuals(prob, cons, out)
    assert viol < 1e-7 and dyn < 1e-9 and stat < 1e-6, (viol, dyn, stat)

    xi, act = out["ineq_mult"].cpu(), out["active"].cpu()
    lb, ub = cons["lb"].cpu(), cons["ub"].cpu()
    assert (act != 0).any(), "no active rows; test is vacuous"
    assert (xi[act == 1] > 0).all() and (xi[act == -1] < 0).all()
    assert xi[act == 0].abs().max() < 1e-6
    assert (v[act == 1] - ub[act == 1]).abs().max() < 1e-7
    assert (v[act == -1] - lb[act == -1]).abs().max() < 1e-7


@pytest.mark.parametrize("n_h", [0, 1])
def test_inactive_bounds_equal_unconstrained(n_h, device):
    prob, cons = setup((3, 8, 4, 3, n_h, 3), kind="inactive", device=device)
    out = diffsqp.admm_solve(
        **prob, **cons, settings=diffsqp.AdmmSettings(**TIGHT)
    )
    ref = (diffsqp.riccati_solve_eq if n_h else diffsqp.riccati_solve)(**prob)
    assert (out["status"] == diffsqp.QpStatus.SOLVED).all()
    assert (out["active"] == 0).all() and (out["ineq_mult"] == 0).all()
    for k in ("dx", "du", "mu"):
        assert scaled_err(out[k], ref[k]) < 1e-6, k


def test_equality_rows_equal_riccati_eq(device):
    # All non-terminal rows lb == ub -> same as the equality recursion with C=M, D=N, d=n-lb.
    # The reference uses a tiny eps: its -eps*I block leaves a residual eps*nu (|nu| ~ 1e3 here).
    prob, cons = setup((3, 8, 4, 3, 0, 2), kind="eq", device=device)
    out = diffsqp.admm_solve(
        **prob, **cons, settings=diffsqp.AdmmSettings(**TIGHT)
    )
    C, d = (
        cons["M"][:, :-1].contiguous(),
        (cons["n"] - cons["lb"])[:, :-1].contiguous(),
    )
    ref = diffsqp.riccati_solve_eq(**prob, C=C, D=cons["N"], d=d, eps=1e-12)
    assert (out["status"] == diffsqp.QpStatus.SOLVED).all()
    for k in ("dx", "du"):
        assert scaled_err(out[k], ref[k]) < 1e-6, k
    # nu multiplies C dx + D du + d; ineq_mult multiplies the same rows
    assert scaled_err(out["ineq_mult"][:, :-1], ref["nu"]) < 1e-5


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA")
@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize("n_h", [0, 1])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_cpu_cuda_parity(strategy, n_h, dtype):
    prob, cons = setup((5, 10, 5, 3, n_h, 3), dtype=dtype, seed=5)
    s = diffsqp.AdmmSettings(
        rho_strategy=strategy,
        eps_abs=0.0,
        eps_rel=0.0,
        max_iter=100,
        rho_update_every=10,
    )
    cpu = diffsqp.admm_solve(**prob, **cons, settings=s)
    gpu = diffsqp.admm_solve(
        **{k: v.cuda() for k, v in prob.items()},
        **{k: v.cuda() for k, v in cons.items()},
        settings=s,
    )
    tol = 1e-8 if dtype == torch.float64 else 1e-2
    for k in ("dx", "du", "mu", "ineq_mult", "r_prim", "r_dual"):
        assert scaled_err(gpu[k], cpu[k]) < tol, k
    assert (gpu["iters"].cpu() == cpu["iters"]).all()


@pytest.mark.parametrize("n_h", [0, 1])
def test_batch_independence(n_h, device):
    prob, cons = setup((4, 7, 4, 3, n_h, 3), device=device, seed=3)
    full = diffsqp.admm_solve(**prob, **cons)
    assert len(set(full["iters"].tolist())) > 1, (
        "items should stop at different iterations"
    )
    i = 2
    one = diffsqp.admm_solve(
        **{k: v[i : i + 1] for k, v in prob.items()},
        **{k: v[i : i + 1] for k, v in cons.items()},
    )
    for k in ("dx", "du", "mu", "ineq_mult", "active", "iters", "status"):
        torch.testing.assert_close(
            one[k][0], full[k][i], rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_warm_start(strategy, device):
    prob, cons = setup((3, 8, 4, 3, 0, 3), device=device)
    s = diffsqp.AdmmSettings(
        rho_strategy=strategy, eps_abs=1e-8, eps_rel=1e-8, max_iter=20000
    )
    cold = diffsqp.admm_solve(**prob, **cons, settings=s)
    ws = {k: cold[k] for k in ("dx", "du", "mu", "ineq_mult")}
    ws["state"] = cold["state"]
    warm = diffsqp.admm_solve(**prob, **cons, settings=s, warm_start=ws)
    assert (warm["status"] == diffsqp.QpStatus.SOLVED).all()
    assert (warm["iters"] <= s.check_every).all(), warm["iters"]
    assert (cold["iters"] > s.check_every).all()


def test_max_iter_status():
    prob, cons = setup((2, 6, 3, 2, 0, 2))
    out = diffsqp.admm_solve(
        **prob,
        **cons,
        settings=diffsqp.AdmmSettings(max_iter=7, eps_abs=0.0, eps_rel=0.0),
    )
    assert (out["status"] == diffsqp.QpStatus.MAX_ITER).all() and (
        out["iters"] == 7
    ).all()
    assert (
        torch.isfinite(out["r_prim"]).all()
        and torch.isfinite(out["r_dual"]).all()
    )


def test_no_constraint_rows():
    prob, cons = setup((2, 6, 3, 2, 0, 0))
    out = diffsqp.admm_solve(
        **prob, **cons, settings=diffsqp.AdmmSettings(**TIGHT)
    )
    ref = diffsqp.riccati_solve(**prob)
    assert (out["status"] == diffsqp.QpStatus.SOLVED).all()
    assert scaled_err(out["dx"], ref["dx"]) < 1e-6


def test_output_keys_and_alias():
    prob, cons = setup((2, 6, 3, 2, 0, 2))
    a = diffsqp.admm_solve(**prob, **cons)
    b = diffsqp.qp_solve(**prob, **cons, method="admm")
    keys = {
        "dx",
        "du",
        "mu",
        "ineq_mult",
        "active",
        "iters",
        "status",
        "r_prim",
        "r_dual",
        "state",
    }
    assert set(a) == keys
    assert set(a["state"]) == {"z", "rho", "rho_bar"}
    assert a["active"].dtype == torch.int8 and a["iters"].dtype == torch.int32
    for k in keys - {"state"}:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    prob, cons = setup((2, 6, 3, 3, 1, 2))
    assert "nu" in diffsqp.admm_solve(**prob, **cons)


def test_input_validation():
    prob, cons = setup((2, 6, 3, 2, 0, 2))
    with pytest.raises(ValueError):  # lb > ub
        diffsqp.admm_solve(**prob, **dict(cons, lb=cons["ub"] + 1))
    with pytest.raises(ValueError):  # unknown strategy
        diffsqp.admm_solve(
            **prob, **cons, settings=diffsqp.AdmmSettings(rho_strategy="magic")
        )
    with pytest.raises(ValueError):  # unknown lqr mode
        diffsqp.admm_solve(
            **prob, **cons, settings=diffsqp.AdmmSettings(lqr_mode="lazy")
        )
    with pytest.raises(ValueError):  # alpha out of (0, 2)
        diffsqp.admm_solve(
            **prob, **cons, settings=diffsqp.AdmmSettings(alpha=2.5)
        )
    with pytest.raises(ValueError):  # unknown method
        diffsqp.qp_solve(**prob, **cons, method="ipm")
    with pytest.raises(TypeError):  # settings / method mismatch
        diffsqp.qp_solve(**prob, **cons, method="admm", settings=dict(rho0=1.0))
    with pytest.raises(ValueError):  # bad shape
        diffsqp.admm_solve(
            **prob, **dict(cons, N=cons["N"][:, :-1].contiguous())
        )
    with pytest.raises(ValueError):  # partial C, D, d
        diffsqp.admm_solve(
            **prob, **cons, C=torch.zeros(2, 5, 1, 3, dtype=torch.float64)
        )
    with pytest.raises((TypeError, ValueError)):  # dtype mismatch
        diffsqp.admm_solve(**prob, **dict(cons, M=cons["M"].float()))
