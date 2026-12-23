"""Utilitários de visualização com paleta institucional UFAC e escala logarítmica corrigida."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.config import COR_DESTAQUE_ALERTA, COR_UFAC_AMARELO, COR_UFAC_AZUL


def configurar_estilo_ufac() -> None:
    """Aplica estilo visual limpo e padronizado para figuras do TCC."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 10,
        }
    )


def formatar_ticks_log10_reais(ax: plt.Axes, max_potencia: int = 7) -> None:
    """Configura ticks log10 iniciando estritamente em R$ 1 (10^0), evitando R$ 0 espúrio."""
    ticks = list(range(0, max_potencia + 1))
    labels = [
        f"R$ 10^{t}" if t >= 6 else f"R$ {10**t:,}".replace(",", ".")
        for t in ticks
    ]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(left=0)


__all__ = [
    "COR_UFAC_AZUL",
    "COR_UFAC_AMARELO",
    "COR_DESTAQUE_ALERTA",
    "configurar_estilo_ufac",
    "formatar_ticks_log10_reais",
]
