#!/usr/bin/env python3
# Lista 2 zadanie 3
# Zaimplementować własną warstwę, tworząc klasę dziedziczącą po nn.Module, można się wzorować na tym przykładzie
#  -- jest istotne, żeby: wywołac konstruktor klasy bazowej super().__init__(),
# zarejestrować trenowalne parametry używając Parameter, napisać funkcję forward.
# Na przykład, taka warstwa może, dla zadanego K, dzielić wejście na K części i każdą część mnożyć przez ustaloną macierz
#  i dodawać ustalony wektor, a następnie łączyć otrzymane K wyników w jeden wektor.
# Można założyć, że wymiar wejścia jest podzielny przez K
# (czyli efektywnie taka warstwa określa wewnętrzną mniejszą warstwę gęstą, którą nakłada osobno na każdy z kawałków wektora, a następnie skleja wyniki).

import math
import torch
from torch import nn


# własna warstwa jak z przykładu
class CustomLayer(nn.Module):
    def __init__(self, in_features, out_features, K):
        super().__init__()
        assert in_features % K == 0 and out_features % K == 0
        self.K = K
        part_in = in_features // K
        part_out = out_features // K

        # macierz i jeden wektor używane dla każdego kawałka
        bound = 1 / math.sqrt(part_in)
        self.weight = nn.Parameter(torch.empty(part_in, part_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(part_out).uniform_(-bound, bound))

    def forward(self, x):
        parts = torch.chunk(x, self.K, dim=1)                  # K kawałków (batch, part_in)
        outputs = [p @ self.weight + self.bias for p in parts]  # każdy (batch, part_out)
        return torch.cat(outputs, dim=1)                        # (batch, out_features)
