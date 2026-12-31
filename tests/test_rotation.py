"""The rotation option of the in-repo quantizer (qbdvla.quant.rotation)."""
import pytest
import torch
from torch import nn

from qbdvla.quant.apply import quantize_modules, remove_activation_hooks
from qbdvla.quant.presets import parse_spec
from qbdvla.quant.rotation import RotationBank, _hadamard, _segments


@pytest.mark.parametrize("n", [1, 2, 16, 64])
def test_hadamard_is_orthonormal(n):
    h = _hadamard(n)
    assert torch.allclose(h @ h.T, torch.eye(n), atol=1e-6)


@pytest.mark.parametrize("width,block", [(64, 64), (1152, 64), (4304, 64), (2176, 64), (100, 64), (7, 64), (32, 64),
                                          (2, 64), (16384, 64), (1024, 16)])
def test_segments_cover_the_width(width, block):
    segs = _segments(width, block)
    off = 0
    for o, length, size in segs:
        assert o == off and length % size == 0 and size <= block and size & (size - 1) == 0
        off += length
    assert off == width


@pytest.mark.parametrize("width", [64, 1152, 4304, 2176, 100, 7, 2])
@pytest.mark.parametrize("rounds", [1, 2])
def test_rotation_is_orthogonal(width, rounds):
    torch.manual_seed(0)
    rot = RotationBank(block=64, rounds=rounds, seed=3).get("layer", width)
    x = torch.randn(5, 3, width, dtype=torch.float64).to(torch.float32)
    w = torch.randn(11, width)
    xr, wr = rot.apply(x), rot.apply(w)
    assert xr.shape == x.shape and wr.shape == w.shape
    # norms and inner products are kept: (x R)(W R)^T = x W^T
    assert torch.allclose(xr.norm(dim=-1), x.norm(dim=-1), rtol=1e-4)
    assert torch.allclose(xr @ wr.T, x @ w.T, atol=1e-3 * float((x @ w.T).abs().max()))
    # the rotation of the identity is an orthogonal matrix
    r = rot.apply(torch.eye(width))
    assert torch.allclose(r @ r.T, torch.eye(width), atol=1e-4)


def test_rotation_is_deterministic_and_shared_by_width():
    x = torch.randn(4, 256)
    a = RotationBank(seed=0).get("blocks.0.q_proj", 256)
    b = RotationBank(seed=0).get("blocks.0.q_proj", 256)
    assert torch.equal(a.apply(x), b.apply(x))                       # reproducible across banks (and processes)
    bank = RotationBank(seed=0)
    q, k = bank.get("blocks.0.q_proj", 256), bank.get("blocks.7.k_proj", 256)
    assert q is k and len(bank) == 1                                 # one rotation per input width
    assert not torch.allclose(a.apply(x), RotationBank(seed=1).get("blocks.0.q_proj", 256).apply(x))
    assert bank.get("other", 128) is not q and len(bank) == 2
    assert RotationBank().get("scalar", 1) is None
    assert bank.describe()["shared"] == "per input width"


def test_per_layer_rotations_differ_by_layer():
    x = torch.randn(4, 256)
    bank = RotationBank(seed=0, per_layer=True)
    a, c = bank.get("blocks.0.fc1", 256), bank.get("blocks.1.fc1", 256)
    assert a is not c and not torch.allclose(a.apply(x), c.apply(x))
    assert torch.equal(a.apply(x), RotationBank(seed=0, per_layer=True).get("blocks.0.fc1", 256).apply(x))
    assert bank.describe()["shared"] == "per layer"


def test_rotation_spreads_an_outlier_channel():
    rot = RotationBank(block=64, rounds=2, seed=0).get("l", 2048)
    x = torch.zeros(1, 2048)
    x[0, 17] = 100.0
    xr = rot.apply(x)
    # one round leaves 64 features of magnitude 100 / 8; the second round mixes them over the 32 blocks of this
    # width (a block that receives k of them peaks at k * 100 / 64), so the peak falls well below one round's
    assert float(xr.abs().max()) <= 100.0 / 10
    assert int((xr.abs() > 1e-6).sum()) > 1000


def _model(width=256, hidden=128, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 32))


def test_weight_only_level_keeps_the_function_and_restores():
    m = _model()
    saved = {k: v.clone() for k, v in m.state_dict().items()}
    x = torch.randn(6, 9, 256)
    with torch.no_grad():
        y0 = m(x)
    rep = quantize_modules([("m", m)], parse_spec("W8"), rotation=RotationBank(seed=0, weight_only_levels=True))
    assert rep.n_layers == 2 and all(l.rotated for l in rep.layers)
    assert all(l.act_bits is None for l in rep.layers)
    # the stored weights are the rotated ones, the hooks rotate the inputs: the output is that of 8-bit weights
    assert not torch.allclose(m[0].weight, saved["0.weight"], atol=1e-3)
    with torch.no_grad():
        y1 = m(x)
    assert float((y1 - y0).norm() / y0.norm()) < 0.02
    # removing the hooks and restoring the weights gives the original model back
    assert remove_activation_hooks([("m", m)]) == 2
    m.load_state_dict(saved)
    with torch.no_grad():
        assert torch.equal(m(x), y0)


def test_rotation_keeps_the_small_channels_of_low_bit_inputs():
    """A few channels dominate every token (as in transformer residual streams). The per-token 4-bit grid of the
    plain quantizer is set by them and rounds every other channel to zero, so the layer loses the whole
    contribution of the other channels; after the rotation the grid resolves it."""
    torch.manual_seed(1)
    width = 512
    x = torch.randn(64, width)
    x[:, :4] *= 20.0
    x_out = torch.zeros_like(x)
    x_out[:, :4] = x[:, :4]

    def err(rotation):
        torch.manual_seed(2)
        m = nn.Sequential(nn.Linear(width, 128))
        with torch.no_grad():
            y0, small = m(x), m(x) - m(x_out)        # exact output, and the part the small channels contribute
            quantize_modules([("m", m)], parse_spec("W8A4"), rotation=rotation)
            return float((m(x) - y0).norm() / small.norm())

    plain, rotated = err(None), err(RotationBank(seed=0))
    assert plain > 0.8, plain                        # most of the contribution of the small channels is lost
    assert rotated < 0.5 * plain, (plain, rotated)


def test_second_quantization_of_a_rotated_layer_raises():
    m = _model()
    bank = RotationBank(seed=0)
    quantize_modules([("m", m)], parse_spec("W4A8"), rotation=bank)
    with pytest.raises(RuntimeError):
        quantize_modules([("m", m)], parse_spec("W4A8"), rotation=bank)


def test_search_space_applies_and_restores_a_rotated_configuration():
    from qbdvla.components import ComponentMap
    from qbdvla.search.greedy import WeightVault
    from qbdvla.search.space import Config, GroupSpec, SearchSpace

    torch.manual_seed(0)
    net = nn.ModuleDict({"enc": nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 64)),
                         "head": nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 8))})
    cmap = ComponentMap(ve=[("enc", net["enc"])], ah=[("head", net["head"])])
    space = SearchSpace(cmap, [GroupSpec("ve", "ve", levels=("BASELINE", "W4", "W4A8")),
                               GroupSpec("ah", "ah", levels=("BASELINE", "W4", "W4A8"))])
    space.rotation = RotationBank(seed=0)
    vault = WeightVault(space)
    x = torch.randn(3, 96)
    f = lambda: net["head"](net["enc"](x))
    y0 = f()
    applied = space.apply(Config({"ve": "W4A8", "ah": "W4"}))
    assert applied == {"ve": 2, "ah": 2}
    y1 = f()
    assert not torch.equal(y1, y0) and float((y1 - y0).norm() / y0.norm()) < 0.5
    vault.restore()
    assert torch.equal(f(), y0)
    # the same configuration gives the same output again (the rotation of a layer is fixed)
    space.apply(Config({"ve": "W4A8", "ah": "W4"}))
    assert torch.equal(f(), y1)
    vault.restore()
    # a weight-only level keeps the original basis: no hook, and the weights of the plain quantizer
    space.apply(Config({"ve": "BASELINE", "ah": "W4"}))
    assert not hasattr(net["head"][0], "_qbd_act_hook_handle")
    w_rot_bank = net["head"][0].weight.detach().clone()
    vault.restore()
    space.rotation = None
    space.apply(Config({"ve": "BASELINE", "ah": "W4"}))
    assert not hasattr(net["head"][0], "_qbd_act_hook_handle")
    assert torch.equal(net["head"][0].weight, w_rot_bank)
    vault.restore()


def test_clipped_input_grid():
    from qbdvla.quant.apply import _fake_quant_act_clipped
    from qbdvla.quant.fake_quant import ActQuantSpec, fake_quant_act

    torch.manual_seed(0)
    x = torch.randn(7, 300)
    spec = ActQuantSpec(bits=4)
    # range 1.0 is the plain per-token grid (the hook uses the plain function itself at 1.0)
    assert torch.allclose(_fake_quant_act_clipped(x.clone(), spec, 1.0), fake_quant_act(x.clone(), spec), atol=1e-5)
    y = _fake_quant_act_clipped(x.clone(), spec, 0.5)
    top = x.abs().amax(dim=-1, keepdim=True) * 0.5
    assert float((y.abs() - top * 8 / 7).max()) <= 1e-5        # saturates at q_min * scale
    assert int(torch.unique(y[0]).numel()) <= 16
    # a tighter range lowers the error of a dense (Gaussian) token at 4 bits
    e1 = float((fake_quant_act(x.clone(), spec) - x).pow(2).mean())
    e2 = float((_fake_quant_act_clipped(x.clone(), spec, 0.75) - x).pow(2).mean())
    assert e2 < e1


def test_bank_passes_the_clip_to_the_hook():
    m = _model()
    x = torch.randn(4, 256)
    outs = []
    for clip in (1.0, 0.6):
        mm = _model()
        quantize_modules([("m", mm)], parse_spec("W8A4"), rotation=RotationBank(seed=0, act_clip=clip))
        with torch.no_grad():
            outs.append(mm(x))
    assert not torch.equal(outs[0], outs[1])
    with pytest.raises(ValueError):
        RotationBank(act_clip=0.0)


def test_weight_only_level_is_not_rotated_by_default():
    a, b = _model(), _model()
    ra = quantize_modules([("m", a)], parse_spec("W4"), rotation=RotationBank(seed=0))
    quantize_modules([("m", b)], parse_spec("W4"))
    assert not any(l.rotated for l in ra.layers)
    assert not hasattr(a[0], "_qbd_act_hook_handle")
    assert torch.equal(a[0].weight, b[0].weight) and torch.equal(a[2].weight, b[2].weight)
    assert RotationBank().describe()["layers"] == "layers with quantized inputs"
