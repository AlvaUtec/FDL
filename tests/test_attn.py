import numpy as np
import pytest

torch = pytest.importorskip("torch")

from swp.models.attn import ROT, AttnInputs, AttnNet, fit_stats, split_columns  # noqa: E402

GLOBAL = ["logI193_mean", "bright_cm30"]


def _setup(n=64, seq=24):
    rng = np.random.default_rng(0)
    offs = [-1.0, 0.0, 1.0]
    names = ["V_lag0", "N_last", "doy_sin"] + [f"{e}_cmt{k:+.1f}d" for e in ("kmunet", "vote") for k in offs] + \
        ["logI193_mean_lag0d", "bright_cm30_lag0d", "aia_available"]
    X = rng.normal(size=(n, len(names)))
    X[: n // 2, names.index("aia_available")] = 0.0                     # first half: no images
    X[: n // 2, 3:11] = np.nan
    T = 3 * ROT
    ch = rng.normal(size=(T, 5))
    pos = np.arange(T - n - 80, T - 80)                                 # room for the 72 h targets
    cols = split_columns(names, ["kmunet", "vote"], GLOBAL)
    stats = fit_stats(X, ch, pos - 1, cols, np.arange(n // 2, n))
    return names, X, ch, pos, cols, stats, seq


def test_split_columns():
    names, X, ch, pos, cols, stats, seq = _setup()
    tab, chc, offsets, glob, avail = cols
    assert [names[i] for i in tab] == ["V_lag0", "N_last", "doy_sin"]
    assert offsets == [-1.0, 0.0, 1.0] and chc.shape == (3, 2)
    assert names[chc[1, 1]] == "vote_cmt+0.0d"
    assert [names[i] for i in glob] == ["logI193_mean_lag0d", "bright_cm30_lag0d"]
    assert names[avail] == "aia_available"


def _net(cols, seq):
    tab, chc, offsets, glob, avail = cols
    torch.manual_seed(0)
    return AttnNet(len(tab), len(glob), chc.shape[1], len(offsets), 10, seq, 72, d=16, heads=2, enc_layers=1,
                   dec_layers=1, ff=32, dropout=0.0).eval()


def test_shapes_masking_and_attention():
    names, X, ch, pos, cols, stats, seq = _setup()
    net = _net(cols, seq)
    inp = AttnInputs(X, ch, pos, 1, seq, cols, stats, "cpu")
    idx = torch.arange(len(X))
    with torch.no_grad():
        out, attn = net(*inp.batch(idx, images=True), want_attn=True)
    assert out.shape == (len(X), 72) and torch.isfinite(out).all()
    n_tok = 1 + seq // 6 + 2 * 20 + 3 + 1
    assert attn.shape == (len(X), 72, n_tok)
    img = slice(n_tok - 4, n_tok)
    assert torch.allclose(attn[: len(X) // 2, :, img].sum(-1), torch.zeros(1), atol=1e-6)   # no image: no attention
    assert attn[len(X) // 2:, :, img].sum() > 0
    # stage 1 (images=False): the image values do not matter at all
    X2 = X.copy()
    X2[len(X) // 2:, 3:11] += 5.0
    inp2 = AttnInputs(X2, ch, pos, 1, seq, cols, stats, "cpu")
    with torch.no_grad():
        a = net(*inp.batch(idx, images=False))
        b = net(*inp2.batch(idx, images=False))
        c = net(*inp2.batch(idx, images=True))
    assert torch.allclose(a, b, atol=1e-5)
    assert not torch.allclose(a[len(X) // 2:], c[len(X) // 2:], atol=1e-3)


def test_no_future_rows_used():
    """Changing hourly channel rows after pos - lag must not change any forecast."""
    names, X, ch, pos, cols, stats, seq = _setup()
    net = _net(cols, seq)
    lag = 1
    inp = AttnInputs(X, ch, pos, lag, seq, cols, stats, "cpu")
    ch2 = ch.copy()
    k = 10
    ch2[pos[k] - lag + 1:] = 99.0                                      # everything after sample k's cutoff
    inp2 = AttnInputs(X, ch2, pos, lag, seq, cols, stats, "cpu")
    with torch.no_grad():
        a = net(*inp.batch(torch.arange(k + 1), images=True))
        b = net(*inp2.batch(torch.arange(k + 1), images=True))
    assert torch.allclose(a, b, atol=1e-5)
