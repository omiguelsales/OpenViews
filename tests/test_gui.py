import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from openviews.app import EquationWidget, MainWindow, PanelWidget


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

    assert window.execute("genr r2 = renda^2") is True
    assert erros == []
    assert "r2" in window.df.columns
    assert window.windowTitle().endswith("*")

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
        "bg 2",
        "bp",
        "white",
        "arch 2",
        "jb",
        "vif",
        "reset 2",
        "cusum",
        "cusumsq",
        "forecast static",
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
    assert "resid" in window.df.columns
    assert "fit" in window.df.columns

    # Caso negativo de segurança
    assert window.execute("genr z = ().__class__") is False
    assert len(erros) == 1


def test_gui_panel_workflow(tmp_path):
    app = QApplication.instance() or QApplication([])
    assert app is not None

    window = MainWindow()
    erros = []
    window.error = erros.append

    rng = np.random.default_rng(11)
    rows = []
    for i, ent in enumerate(["A", "B", "C", "D"]):
        for t in [2019, 2020, 2021, 2022, 2023]:
            x = rng.normal(5, 1)
            z = rng.normal(2, 0.5)
            y = 1.0 + i + 0.8 * x - 0.3 * z + rng.normal(0, 0.4)
            rows.append({"municipio": ent, "ano": t, "y": y, "x": x, "z": z})
    window.set_data(pd.DataFrame(rows))

    assert window.execute("panelset municipio ano") is True
    assert window.execute("panel y c x z --fe --cluster_entity") is True
    assert window.execute("hausman") is True
    assert erros == []
    assert any(isinstance(window.tabs.widget(i), PanelWidget) for i in range(window.tabs.count()))

    # Persistência do painel no .ov
    ov_path = tmp_path / "painel_gui.ov"
    window.save_project_to(ov_path)
    assert window.dirty is False

    window2 = MainWindow()
    window2.error = erros.append
    window2.load_project_from(ov_path)
    assert erros == []
    assert window2.panel_spec is not None
    assert window2.panel_spec["id_col"] == "municipio"
    assert window2.df["municipio"].iloc[0] == "A"
    assert any(isinstance(window2.tabs.widget(i), PanelWidget) for i in range(window2.tabs.count()))


def test_gui_project_save_open_and_close_prompt(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    assert app is not None

    window = MainWindow()
    erros = []
    window.error = erros.append

    idx = pd.date_range("2023-01-01", periods=12, freq="MS", name="data")
    df = pd.DataFrame(
        {"consumo": np.arange(12, dtype=float) * 2.0 + 1.0, "renda": np.arange(12, dtype=float)},
        index=idx,
    )
    window.set_data(df)
    window.command.remember("genr dob = consumo * 2")
    assert window.execute("genr dob = consumo * 2") is True
    assert window.execute("stats consumo") is True
    assert window.execute("ls consumo c renda") is True
    assert window.dirty is True
    assert window.windowTitle().endswith("*")

    ov_path = tmp_path / "meu_projeto.ov"
    window.save_project_to(ov_path)
    assert window.dirty is False
    assert not window.windowTitle().endswith("*")

    window2 = MainWindow()
    window2.error = erros.append
    window2.load_project_from(ov_path)
    assert erros == []
    assert "consumo" in window2.df.columns
    assert "dob" in window2.df.columns
    assert "resid" in window2.df.columns
    assert "fit" in window2.df.columns
    assert window2.command.history == ["genr dob = consumo * 2"]
    assert window2.tabs.count() == 3
    assert isinstance(window2.tabs.widget(2), EquationWidget)
    assert window2.dirty is False
    assert not window2.windowTitle().endswith("*")

    ev_clean = QCloseEvent()
    window2.closeEvent(ev_clean)
    assert ev_clean.isAccepted()

    window2.mark_dirty(True)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Cancel)
    ev_cancel = QCloseEvent()
    window2.closeEvent(ev_cancel)
    assert not ev_cancel.isAccepted()


def test_gui_open_file_dispatches_ov(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    assert app is not None

    window = MainWindow()
    erros = []
    window.error = erros.append

    idx = pd.date_range("2024-01-01", periods=6, freq="MS", name="data")
    df = pd.DataFrame({"ipca": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}, index=idx)
    window.set_data(df)
    ov_path = tmp_path / "teste_abrir.ov"
    window.save_project_to(ov_path)

    window2 = MainWindow()
    window2.error = erros.append
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(ov_path), "Projeto OpenViews (*.ov)"),
    )
    window2.open_file()
    if window2._io_worker is not None:
        window2._io_worker.wait(5000)
        app.processEvents()
    assert erros == []
    assert window2.df is not None
    assert list(window2.df.columns) == ["ipca"]
    assert window2.project_path == str(ov_path)
    assert window2.dirty is False
