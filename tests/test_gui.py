import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from openviews.app import MainWindow


def test_gui_smoke():
    app = QApplication.instance() or QApplication([])
    assert app is not None

    window = MainWindow()
    erros = []
    window.error = erros.append

    rng = np.random.default_rng(7)
    n = 120
    index = pd.date_range("2015-01-01", periods=n, freq="MS", name="data")
    renda = 100 + np.cumsum(rng.normal(0.5, 1.5, n))
    juros = 10 + np.cumsum(rng.normal(0, 0.25, n))
    ipca = 0.4 + rng.normal(0, 0.2, n)
    consumo = 15 + 0.8 * renda - 0.6 * juros + rng.normal(0, 2, n)
    df = pd.DataFrame(
        {"consumo": consumo, "renda": renda, "juros": juros, "ipca": ipca},
        index=index,
    )
    window.set_data(df)

    # genr altera a base e não abre nova aba
    assert window.execute("genr r2 = renda^2") is True
    assert erros == []
    assert "r2" in window.df.columns

    comandos = [
        "help",
        "stats consumo renda",
        "corr consumo renda juros",
        "plot consumo renda",
        "plot d(renda)",
        "scat renda consumo",
        "ls consumo c renda juros",
        "ls consumo c renda juros --white",
        "ls consumo c renda juros --nw",
        "ls d(consumo) c d(renda)",
        "adf renda",
        "adf renda c aic",
        "coint consumo renda juros",
        "arima ipca 1 0 0 6",
        "correl ipca 12",
        "var d(consumo) d(renda) 2",
        "irf d(consumo) d(renda) 2 6",
        "fevd d(consumo) d(renda) 2 6",
        "granger d(consumo) d(renda) 4",
    ]
    abas_antes = window.tabs.count()
    for cmd in comandos:
        ok = window.execute(cmd)
        assert ok is True, f"Falhou: {cmd}"
        assert erros == [], f"Erros em {cmd}: {erros}"
    assert window.tabs.count() > abas_antes

    # Caso negativo de segurança
    assert window.execute("genr z = ().__class__") is False
    assert len(erros) == 1
