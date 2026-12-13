"""Low-rank adapters (LoRA) for the convolutions of the MuscleMap 2-D UNet.

out = W x + (alpha / r) * B(A(x)), A has the base kernel/stride (rank r outputs), B is 1x1 and
zero-initialised, so an untrained adapter leaves the model unchanged. Only A and B train.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LoRAConv(nn.Module):
    def __init__(self, base: nn.Module, rank: int = 8, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        if isinstance(base, nn.ConvTranspose2d):
            self.down = nn.ConvTranspose2d(base.in_channels, rank, base.kernel_size, base.stride,
                                           base.padding, base.output_padding, bias=False,
                                           dilation=base.dilation)
        else:
            self.down = nn.Conv2d(base.in_channels, rank, base.kernel_size, base.stride,
                                  base.padding, dilation=base.dilation, bias=False)
        self.up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


def add_lora(net: nn.Module, rank: int = 8, alpha: float = 8.0, min_channels: int = 16) -> int:
    """Wrap every Conv2d/ConvTranspose2d with >= min_channels outputs. Returns #wrapped."""
    n = 0
    for name, mod in list(net.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, (nn.Conv2d, nn.ConvTranspose2d)) and not isinstance(mod, LoRAConv) \
                    and child.out_channels >= min_channels:
                setattr(mod, cname, LoRAConv(child, rank, alpha))
                n += 1
    for p in net.parameters():
        p.requires_grad = False
    for m in net.modules():
        if isinstance(m, LoRAConv):
            for p in list(m.down.parameters()) + list(m.up.parameters()):
                p.requires_grad = True
    return n


def lora_state(net: nn.Module, rank: int) -> dict:
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items() if ".down." in k or ".up." in k}
    return {"rank": rank, "state": sd}


def load_lora(net: nn.Module, adapter: dict):
    missing = net.load_state_dict(adapter["state"], strict=False)
    bad = [k for k in missing.unexpected_keys]
    if bad:
        raise RuntimeError(f"Unexpected adapter keys: {bad[:5]}")


def n_trainable(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
