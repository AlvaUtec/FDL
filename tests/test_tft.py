"""Track T (25 Nov): swp.models.tft (variable layout, interpolation of the CME kernels, causality, shapes)."""
import numpy as np
import torch

from swp.models import tft as T


def test_group_of_and_layout():
    assert T.group_of("V_lag12") == "V" and T.group_of("V_6h_mean_3") == "V_6h_mean" and T.group_of("V_rot1_+24") == "V_rot1"
    assert T.group_of("kmunet_cmt+1.5d") == "kmunet_cmt" and T.group_of("cme_dt") == "cme_static"
    assert T.group_of("cme_kv18_+30") is None
    names = ["V_lag1", "V_lag2", "N_last"] + [f"cme_{p}{s}_+{l}" for p in ("k", "kv", "kd") for s in (12, 18, 24)
                                               for l in T.CME_LEADS] + ["cme_n", "cme_era"]
    g, F = T.layout(names)
    assert g == {"V": [0, 1], "N_last": [2], "cme_static": [len(names) - 2, len(names) - 1]}
    assert F.shape == (9, 12) and names[F[4, 2]] == "cme_kv18_+18"


def test_interpolation_of_the_leads():
    A = T.interp_matrix()
    v = np.arange(6, 73, 6, dtype=float)                 # value = lead itself
    got = A @ v
    assert np.allclose(got[5:], np.arange(6, 73)) and np.allclose(got[:5], 6.0) and np.allclose(A.sum(1), 1)


def test_decoder_never_sees_later_leads():
    torch.manual_seed(0)
    net = T.TFT([2, 1, 3], 16, H=72, d=16, heads=4, dropout=0.0, seq_steps=4).eval()
    st = [torch.randn(2, 2), torch.randn(2, 1), torch.randn(2, 3)]
    past, fut = torch.randn(2, 4, 5, 12), torch.randn(2, 72, 16)
    y, w = net(st, past, fut, weights=True)
    assert y.shape == (2, 72) and w["static"].shape == (2, 3) and w["past"].shape == (2, 5) and w["future"].shape == (2, 72, 16)
    assert torch.allclose(w["static"].sum(-1), torch.ones(2)) and torch.allclose(w["future"].sum(-1), torch.ones(2, 72))
    fut2 = fut.clone()
    fut2[:, 40:] += 5.0                                   # change the known inputs of leads 41..72 only
    y2 = net(st, past, fut2)
    assert torch.allclose(y[:, :40], y2[:, :40], atol=1e-5) and not torch.allclose(y[:, 40:], y2[:, 40:])


def test_calendar():
    t0 = np.asarray([np.datetime64("2026-01-01T00:00", "ns").astype(np.int64)])
    c = T.calendar(t0)
    assert c.shape == (1, 72, 7) and np.isclose(c[0, 5, 0], np.sin(2 * np.pi * 6 / 24)) and np.isclose(c[0, -1, 6], 1.0)
