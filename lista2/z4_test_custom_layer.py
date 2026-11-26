#!/usr/bin/env python3
# Lista 2 zadanie 4
# Napisać kilka testów jednostkowych dla sprawdzenia (np. na małych, konkretnych danych),
# czy nowa warstwa działa zgodnie z oczekiwaniami.


import torch
from torch import nn

from z3_custom_layer import CustomLayer


def test_registered_parameters():
    # czy parametry są zarejestrowane
    layer = CustomLayer(6, 4, K=2)
    params = dict(layer.named_parameters())

    assert list(params.keys()) == ["weight", "bias"]
    assert params["weight"].shape == (3, 2)
    assert params["bias"].shape == (2,)
    assert all(p.requires_grad for p in params.values())


def test_concrete_values():
    # wyniki (i wymiar wyjścia) na małych, konkretnych danych policzonych ręcznie
    layer = CustomLayer(4, 2, K=2)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0], [2.0]]))
        layer.bias.copy_(torch.tensor([10.0]))

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0],
                      [0.0, 0.0, 0.0, 0.0]])
    # kawałek 1: 1*1 + 2*2 + 10 = 15
    # kawałek 2: 3*1 + 4*2 + 10 = 21
    # zerowe wejście daje sam bias
    expected = torch.tensor([[15.0, 21.0],
                             [10.0, 10.0]])
    y = layer(x)
    assert y.shape == (2, 2)
    assert torch.allclose(y, expected)


def test_parts_are_independent():
    # kawałki się nie mieszają
    torch.manual_seed(0)
    layer = CustomLayer(6, 4, K=2)
    x1 = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    x2 = torch.tensor([[1.0, 2.0, 3.0, -7.0, 0.0, 9.0]])

    y1, y2 = layer(x1), layer(x2)
    assert torch.allclose(y1[:, :2], y2[:, :2])
    assert not torch.allclose(y1[:, 2:], y2[:, 2:])


def test_same_weights_for_every_part():
    # wagi są wspólne
    torch.manual_seed(0)
    layer = CustomLayer(9, 6, K=3)
    part = torch.tensor([[0.5, -1.0, 2.0]])
    x = torch.cat([part, part, part], dim=1)

    y = layer(x)
    assert torch.allclose(y[:, 0:2], y[:, 2:4])
    assert torch.allclose(y[:, 0:2], y[:, 4:6])


def test_K_equal_1_is_ordinary_linear():
    # dla K=1 warstwa to zwykłe nn.Linear
    torch.manual_seed(0)
    layer = CustomLayer(5, 3, K=1)
    linear = nn.Linear(5, 3)
    with torch.no_grad():
        linear.weight.copy_(layer.weight.T)
        linear.bias.copy_(layer.bias)

    x = torch.randn(4, 5)
    assert torch.allclose(layer(x), linear(x))
