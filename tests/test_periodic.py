import torch

from loopsprites.periodic import CircularTimeAttention, CircularTimeConv, TemporalBlock


def _rand_init(m):
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.2)


def test_conv_shift_equivariant():
    torch.manual_seed(0)
    m = CircularTimeConv(8)
    x = torch.randn(2, 8, 16, 5, 5)
    for s in (1, 5, 15):
        assert torch.allclose(m(torch.roll(x, s, 2)), torch.roll(m(x), s, 2), atol=1e-5)


def test_attention_shift_equivariant():
    torch.manual_seed(0)
    m = CircularTimeAttention(16, heads=4, T=16)
    _rand_init(m)
    x = torch.randn(3, 16, 16)
    for s in (1, 7):
        assert torch.allclose(m(torch.roll(x, s, 1)), torch.roll(m(x), s, 1), atol=1e-5)


def test_block_identity_at_init_and_equivariant():
    torch.manual_seed(0)
    T, B, C = 16, 2, 32
    blk = TemporalBlock(C, T=T)
    x = torch.randn(B * T, C, 4, 4)
    assert torch.allclose(blk(x), x)  # zero-init output projection
    _rand_init(blk)

    def roll(y, s):  # roll frames inside each clip of a (B*T, ...) batch
        return torch.roll(y.view(B, T, *y.shape[1:]), s, 1).reshape(y.shape)

    y = blk(x)
    assert not torch.allclose(y, x)
    for s in (1, 9):
        assert torch.allclose(blk(roll(x, s)), roll(y, s), atol=1e-4)


def _block_roll_err(pad, pos, s=3):
    torch.manual_seed(0)
    T, B, C = 16, 2, 32
    blk = TemporalBlock(C, T=T, pad=pad, pos=pos)
    x = torch.randn(B * T, C, 4, 4)
    assert torch.allclose(blk(x), x)  # every variant starts as identity
    _rand_init(blk)

    def roll(y):
        return torch.roll(y.view(B, T, *y.shape[1:]), s, 1).reshape(y.shape)

    return (blk(roll(x)) - roll(blk(x))).abs().max().item()


def test_only_fully_periodic_block_is_equivariant():
    assert _block_roll_err("circular", "circulant") < 1e-4
    for pad, pos in [("zeros", "abs"), ("zeros", "linear"), ("zeros", "circulant"), ("circular", "abs"),
                     ("circular", "linear")]:
        assert _block_roll_err(pad, pos) > 1e-2, (pad, pos)
