"""U-Net 2D pequeña."""
from itertools import pairwise

import torch
from torch import nn


def bloque(entrada, salida):
    return nn.Sequential(
        nn.Conv2d(entrada, salida, 3, padding=1, bias=False), nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
        nn.Conv2d(salida, salida, 3, padding=1, bias=False), nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Cuatro niveles. Entra (n, 1, alto, ancho) con lados múltiplos de 8; sale (n, clases, alto, ancho)."""

    def __init__(self, clases=4, base=24):
        super().__init__()
        canales = [base, 2 * base, 4 * base, 8 * base]
        self.bajada = nn.ModuleList(bloque(e, s) for e, s in zip([1, *canales], canales))
        self.subida = nn.ModuleList(nn.ConvTranspose2d(s, e, 2, stride=2) for e, s in pairwise(canales))
        self.fusion = nn.ModuleList(bloque(2 * e, e) for e in canales[:-1])
        self.salida = nn.Conv2d(base, clases, 1)

    def forward(self, x):
        saltos = []
        for i, capa in enumerate(self.bajada):
            x = capa(x if i == 0 else nn.functional.max_pool2d(x, 2))
            saltos.append(x)
        for i in reversed(range(len(self.subida))):
            x = self.fusion[i](torch.cat([self.subida[i](x), saltos[i]], dim=1))
        return self.salida(x)


def perdida(logits, real):
    """Entropía cruzada + (1 - Dice suave) promediado sobre las tres estructuras."""
    p = logits.softmax(dim=1)[:, 1:]
    r = nn.functional.one_hot(real, logits.shape[1]).movedim(-1, 1)[:, 1:].float()
    ejes = (0, 2, 3)
    dice = (2 * (p * r).sum(ejes) + 1) / (p.sum(ejes) + r.sum(ejes) + 1)
    return nn.functional.cross_entropy(logits, real) + 1 - dice.mean()
