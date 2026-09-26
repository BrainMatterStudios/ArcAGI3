import pytest

torch = pytest.importorskip("torch")


def test_sequential_weights_match_joint_autograd():
    from flashnext_train.pref import pref_weights
    torch.manual_seed(0)
    theta = torch.randn(6, requires_grad=True)
    xc, xr = torch.randn(6), torch.randn(6)
    n_c = lambda th: torch.nn.functional.softplus(th @ xc)      # two "NLL" functions of the parameters
    n_r = lambda th: torch.nn.functional.softplus(th @ xr) * 1.3
    beta, gamma = 1.0, 0.3
    L = n_c(theta) + beta * torch.nn.functional.softplus(gamma - n_r(theta) + n_c(theta))
    g_joint = torch.autograd.grad(L, theta)[0]
    with torch.no_grad():
        w_c, w_r, pref, s = pref_weights(float(n_c(theta)), float(n_r(theta)), beta, gamma)
    g_c = torch.autograd.grad(n_c(theta), theta)[0]
    g_r = torch.autograd.grad(n_r(theta), theta)[0]
    g_seq = w_c * g_c + w_r * g_r
    assert torch.allclose(g_joint, g_seq, atol=1e-6), (g_joint, g_seq)
    assert abs(float(L) - (float(n_c(theta)) + beta * pref)) < 1e-6
    # margin met -> rejected pressure vanishes; margin violated -> approaches -beta
    assert pref_weights(0.5, 5.0, 1.0, 0.3)[1] > -0.02 and pref_weights(5.0, 0.5, 1.0, 0.3)[1] < -0.98
