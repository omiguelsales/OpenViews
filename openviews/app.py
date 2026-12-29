"""Interface gráfica."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from scipy import stats as scipy_stats
from PySide6.QtCore import QAbstractTableModel, QThread, Qt, Signal
from PySide6.QtGui import QAction, QFontDatabase, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import APP_NAME, __version__, data, engine, panel, project
from .equation import EquationResult
from .panel import PanelResult

STYLE = """
QMenuBar {
    background-color: transparent;
    padding: 4px 8px 0px 8px;
    spacing: 4px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
QMenuBar::item {
    background: transparent;
    padding: 4px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: rgba(255, 255, 255, 0.12);
}
QMenuBar::item:pressed {
    background-color: rgba(255, 255, 255, 0.18);
}
QToolBar {
    spacing: 6px;
    padding: 8px 10px 4px 10px;
    border: none;
    background: transparent;
}
QToolBar::separator {
    width: 1px;
    margin: 6px 4px;
    background-color: palette(mid);
}
QToolBar QToolButton {
    background-color: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 4px;
    padding: 5px 12px;
    font-weight: 500;
}
QToolBar QToolButton:hover {
    background-color: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.28);
}
QToolBar QToolButton:pressed {
    background-color: rgba(255, 255, 255, 0.22);
}
QPushButton#eqBtn, QToolButton#eqBtn {
    background-color: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 12px;
}
QPushButton#eqBtn:hover, QToolButton#eqBtn:hover {
    background-color: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.26);
}
QLineEdit {
    padding: 7px 12px;
    border-radius: 6px;
    border: 1px solid palette(mid);
}
QLineEdit:focus {
    border: 1px solid #4c9aff;
}
QListWidget {
    border-radius: 6px;
    border: 1px solid palette(mid);
    padding: 4px;
    outline: 0;
}
QListWidget::item {
    padding: 6px 8px;
    border-radius: 4px;
    margin: 1px 0px;
}
QListWidget::item:hover {
    background-color: rgba(255, 255, 255, 0.06);
}
QListWidget::item:selected {
    background-color: rgba(76, 154, 255, 0.28);
}
QTabWidget::pane {
    border: 1px solid palette(mid);
    top: -1px;
}
QTabBar::tab {
    background-color: rgba(0, 0, 0, 0.22);
    border: 1px solid palette(mid);
    border-bottom: none;
    padding: 6px 14px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: palette(window);
    border: 1px solid palette(mid);
    border-bottom: 1px solid palette(window);
    font-weight: 600;
}
QTabBar::tab:!selected:hover {
    background-color: rgba(255, 255, 255, 0.08);
}
QPushButton#tabClose {
    background: transparent;
    border: none;
    color: rgba(255, 255, 255, 0.65);
    font-size: 14px;
    font-weight: 600;
    padding: 0px;
}
QPushButton#tabClose:hover {
    color: #ffffff;
    background-color: rgba(255, 255, 255, 0.16);
}
QTableView {
    gridline-color: palette(midlight);
    border: none;
}
QPlainTextEdit {
    padding: 12px 14px;
    border: none;
}
QStatusBar {
    padding: 3px 10px 6px 10px;
    font-size: 12px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
}
"""


class ProjectSaveWorker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, path, df, results, history, equations, panel_spec, panels, compression="AUTO", parent=None):
        super().__init__(parent)
        self.path = str(path)
        self.df = df
        self.results = results
        self.history = history
        self.equations = equations
        self.panel_spec = panel_spec
        self.panels = panels
        self.compression = compression

    def run(self):
        try:
            project.save_project(
                self.path,
                self.df,
                self.results,
                self.history,
                equations=self.equations,
                panel_spec=self.panel_spec,
                panels=self.panels,
                compression=self.compression,
            )
            self.succeeded.emit(self.path)
        except Exception as exc:
            self.failed.emit(str(exc))


class ProjectLoadWorker(QThread):
    succeeded = Signal(str, object, object, object, object)
    failed = Signal(str)

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = str(path)

    def run(self):
        try:
            df, results, history, meta = project.load_project(self.path)
            self.succeeded.emit(self.path, df, results, history, meta)
        except Exception as exc:
            self.failed.emit(str(exc))


class FrameModel(QAbstractTableModel):
    """Mostra o DataFrame sem copiar os dados para a interface (bom para bases grandes)."""

    def __init__(self, df):
        super().__init__()
        self.df = df

    def rowCount(self, parent=None):
        return len(self.df)

    def columnCount(self, parent=None):
        return self.df.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            value = self.df.iat[index.row(), index.column()]
            if pd.isna(value):
                return "NA"
            if isinstance(value, (int, float, np.integer, np.floating)):
                return f"{value:.10g}"
            return str(value)
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self.df.columns[section])
        label = self.df.index[section]
        return label.strftime("%d/%m/%Y") if isinstance(label, pd.Timestamp) else str(label + 1)


class CommandLine(QLineEdit):
    def __init__(self):
        super().__init__()
        self.history, self.position = [], 0
        self.setPlaceholderText("Digite um comando (ex.: ls y c x) e aperte Enter. help mostra a lista.")

    def remember(self, text):
        self.history.append(text)
        self.position = len(self.history)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Up, Qt.Key_Down) and self.history:
            step = -1 if event.key() == Qt.Key_Up else 1
            self.position = max(0, min(len(self.history), self.position + step))
            self.setText(self.history[self.position] if self.position < len(self.history) else "")
        else:
            super().keyPressEvent(event)


def ask(parent, title, fields):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    form = QFormLayout(dialog)
    edits = []
    for label, default in fields:
        edit = QLineEdit(default)
        edit.setMinimumWidth(320)
        form.addRow(label, edit)
        edits.append(edit)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if dialog.exec() != QDialog.Accepted:
        return None
    return [e.text().strip() for e in edits]


def _make_mono_text(content):
    widget = QPlainTextEdit(content)
    widget.setReadOnly(True)
    font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    font.setPointSize(11)
    widget.setFont(font)
    widget.setLineWrapMode(QPlainTextEdit.NoWrap)
    return widget


class EquationWidget(QWidget):
    """Aba de equação com barra de ferramentas (Saída, Gráficos, Diagnósticos, Previsão, Copiar)."""

    def __init__(self, eq: EquationResult, parent=None):
        super().__init__(parent)
        self.eq = eq
        self.stack = QStackedWidget()

        bar = QHBoxLayout()
        bar.setContentsMargins(8, 6, 8, 4)
        bar.setSpacing(6)

        btn_out = QPushButton("Saída")
        btn_out.setObjectName("eqBtn")
        btn_out.clicked.connect(self.show_output)

        btn_af = QPushButton("Real / Ajustado / Resíduo")
        btn_af.setObjectName("eqBtn")
        btn_af.clicked.connect(self.show_actual_fitted)

        btn_diag = QToolButton()
        btn_diag.setObjectName("eqBtn")
        btn_diag.setText("Diagnósticos")
        btn_diag.setPopupMode(QToolButton.InstantPopup)
        diag_menu = QMenu(btn_diag)
        diag_menu.addAction("Breusch-Godfrey (LM)", lambda: self.show_text_diag(eq.breusch_godfrey()["text"]))
        diag_menu.addAction("Breusch-Pagan", lambda: self.show_text_diag(eq.breusch_pagan()["text"]))
        diag_menu.addAction("White (heterocedasticidade)", lambda: self.show_text_diag(eq.white_test()["text"]))
        diag_menu.addAction("ARCH-LM", lambda: self.show_text_diag(eq.arch_lm()["text"]))
        diag_menu.addAction("Jarque-Bera (normalidade + histograma)", self.show_jarque_bera)
        diag_menu.addAction("VIF (multicolinearidade)", lambda: self.show_text_diag(eq.vif()["text"]))
        diag_menu.addAction("RESET de Ramsey", lambda: self.show_text_diag(eq.reset_test()["text"]))
        diag_menu.addAction("Chow (quebra estrutural)", lambda: self.show_text_diag(eq.chow_test()["text"]))
        diag_menu.addAction("CUSUM (bandas de 5%)", self.show_cusum)
        diag_menu.addAction("CUSUMSQ (bandas de 5%)", self.show_cusumsq)
        btn_diag.setMenu(diag_menu)

        btn_fc = QPushButton("Previsão")
        btn_fc.setObjectName("eqBtn")
        btn_fc.clicked.connect(lambda: self.show_text_diag(eq.forecast("static")["text"]))

        btn_copy = QPushButton("Copiar Tabela")
        btn_copy.setObjectName("eqBtn")
        btn_copy.clicked.connect(self.copy_table)

        bar.addWidget(btn_out)
        bar.addWidget(btn_af)
        bar.addWidget(btn_diag)
        bar.addWidget(btn_fc)
        bar.addStretch(1)
        bar.addWidget(btn_copy)

        self.output_widget = _make_mono_text(eq.summary_text())
        self.stack.addWidget(self.output_widget)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.stack)

    def _set_view(self, widget):
        while self.stack.count() > 1:
            old = self.stack.widget(1)
            self.stack.removeWidget(old)
            old.deleteLater()
        self.stack.addWidget(widget)
        self.stack.setCurrentWidget(widget)

    def show_output(self):
        self.stack.setCurrentWidget(self.output_widget)

    def show_text_diag(self, text):
        self._set_view(_make_mono_text(text))

    def copy_table(self):
        QApplication.clipboard().setText(self.eq.summary_text())

    def show_actual_fitted(self):
        eq = self.eq
        if eq.extra.get("compact") or not eq.y_actual:
            self.show_text_diag(
                "Gráfico Real/Ajustado/Resíduo indisponível no modo compacto para bases grandes."
            )
            return
        idx = eq._index()
        y = np.asarray(eq.y_actual, dtype=float)
        fit = np.asarray(eq.fitted, dtype=float)
        resid = np.asarray(eq.resid, dtype=float)

        fig = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.0])

        ax1 = fig.add_subplot(gs[0])
        ax1.plot(idx, y, label="Real", linewidth=1.5)
        ax1.plot(idx, fit, linestyle="--", label="Ajustado", linewidth=1.4)
        ax1.set_title(f"Real, Ajustado e Resíduo — {eq.dep_name}", fontsize=11)
        ax1.legend(frameon=False)
        ax1.grid(alpha=0.22)
        ax1.spines[["top", "right"]].set_visible(False)

        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax2.plot(idx, resid, linewidth=1.2, label="Resíduo")
        ax2.legend(frameon=False)
        ax2.grid(alpha=0.22)
        ax2.spines[["top", "right"]].set_visible(False)

        container = QWidget()
        v = QVBoxLayout(container)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(NavigationToolbar2QT(canvas, container))
        v.addWidget(canvas)
        self._set_view(container)

    def show_jarque_bera(self):
        info = self.eq.jarque_bera()
        e = info["resid"]

        fig = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        ax = fig.add_subplot()
        ax.hist(e, bins=min(20, max(8, len(e) // 6)), density=True, alpha=0.65, edgecolor="white")
        xs = np.linspace(e.min(), e.max(), 200)
        mu, sd = np.mean(e), np.std(e, ddof=1)
        if sd > 0:
            ax.plot(xs, scipy_stats.norm.pdf(xs, mu, sd), linewidth=1.6, label="Normal teórica")
        ax.set_title(
            f"Jarque-Bera = {info['jb_stat']:.4f} (p = {info['jb_pvalue']:.4f})  |  "
            f"Assimetria = {info['skew']:.3f}  |  Curtose = {info['kurtosis']:.3f}",
            fontsize=10,
        )
        ax.legend(frameon=False)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

        container = QWidget()
        v = QVBoxLayout(container)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(NavigationToolbar2QT(canvas, container))
        v.addWidget(canvas)
        v.addWidget(_make_mono_text(info["text"]))
        self._set_view(container)

    def show_cusum(self):
        info = self.eq.cusum_test()
        fig = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        ax = fig.add_subplot()
        ax.plot(info["t"], info["cusum"], linewidth=1.5, label="CUSUM")
        ax.plot(info["t"], info["upper"], linestyle="--", linewidth=1.1, label="Banda 5%")
        ax.plot(info["t"], info["lower"], linestyle="--", linewidth=1.1)
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set_title(info["text"], fontsize=10)
        ax.legend(frameon=False)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

        container = QWidget()
        v = QVBoxLayout(container)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(NavigationToolbar2QT(canvas, container))
        v.addWidget(canvas)
        self._set_view(container)

    def show_cusumsq(self):
        info = self.eq.cusumsq_test()
        fig = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        ax = fig.add_subplot()
        ax.plot(info["t"], info["cusumsq"], linewidth=1.5, label="CUSUMSQ")
        ax.plot(info["t"], info["upper"], linestyle="--", linewidth=1.1, label="Banda 5%")
        ax.plot(info["t"], info["lower"], linestyle="--", linewidth=1.1)
        ax.set_title(info["text"], fontsize=10)
        ax.legend(frameon=False)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

        container = QWidget()
        v = QVBoxLayout(container)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(NavigationToolbar2QT(canvas, container))
        v.addWidget(canvas)
        self._set_view(container)


class PanelWidget(QWidget):
    """Aba de resultado de Dados em Painel com Saída, Teste de Hausman e Copiar Tabela."""

    def __init__(self, res: PanelResult, df_getter, parent=None):
        super().__init__(parent)
        self.res = res
        self.df_getter = df_getter
        self.stack = QStackedWidget()

        bar = QHBoxLayout()
        bar.setContentsMargins(8, 6, 8, 4)
        bar.setSpacing(6)

        btn_out = QPushButton("Saída")
        btn_out.setObjectName("eqBtn")
        btn_out.clicked.connect(self.show_output)

        btn_hausman = QPushButton("Teste de Hausman")
        btn_hausman.setObjectName("eqBtn")
        btn_hausman.clicked.connect(self.show_hausman)

        btn_copy = QToolButton()
        btn_copy.setObjectName("eqBtn")
        btn_copy.setText("Copiar Tabela")
        btn_copy.setPopupMode(QToolButton.InstantPopup)
        copy_menu = QMenu(btn_copy)
        copy_menu.addAction("Texto", lambda: QApplication.clipboard().setText(self.res.summary_text()))
        copy_menu.addAction("TSV (Planilha)", lambda: QApplication.clipboard().setText(self.res.to_tsv()))
        copy_menu.addAction("LaTeX", lambda: QApplication.clipboard().setText(self.res.to_latex()))
        btn_copy.setMenu(copy_menu)

        bar.addWidget(btn_out)
        bar.addWidget(btn_hausman)
        bar.addStretch(1)
        bar.addWidget(btn_copy)

        self.output_widget = _make_mono_text(res.summary_text())
        self.stack.addWidget(self.output_widget)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.stack)

    def _set_view(self, widget):
        while self.stack.count() > 1:
            old = self.stack.widget(1)
            self.stack.removeWidget(old)
            old.deleteLater()
        self.stack.addWidget(widget)
        self.stack.setCurrentWidget(widget)

    def show_output(self):
        self.stack.setCurrentWidget(self.output_widget)

    def show_hausman(self):
        df = self.df_getter()
        try:
            h = panel.compute_hausman(df, self.res.id_col, self.res.time_col, self.res.dep_name, self.res.reg_names)
            self._set_view(_make_mono_text(h["text"]))
        except Exception as exc:
            self._set_view(_make_mono_text(f"Não foi possível calcular o Teste de Hausman:\n{exc}"))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.df = None
        self.project_path = None
        self.dirty = False
        self.last_eq = None
        self.panel_spec = None
        self.last_panel = None
        self._io_worker = None
        self.resize(1160, 760)

        self.series_label = QLabel("Séries (0)")
        self.series_filter = QLineEdit()
        self.series_filter.setPlaceholderText("Filtrar séries...")
        self.series_filter.setClearButtonEnabled(True)
        self.series_filter.textChanged.connect(self.filter_series)

        self.series = QListWidget()
        self.series.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.series.itemDoubleClicked.connect(lambda item: self.execute(f"plot {item.text()}"))

        sidebar = QWidget()
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(6)
        side_layout.addWidget(self.series_label)
        side_layout.addWidget(self.series_filter)
        side_layout.addWidget(self.series)

        self.table = QTableView()
        self.table.setAlternatingRowColors(True)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.table, "Planilha")

        splitter = QSplitter()
        splitter.addWidget(sidebar)
        splitter.addWidget(self.tabs)
        splitter.setSizes([230, 930])

        self.command = CommandLine()
        self.command.returnPressed.connect(self.run_command)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 6, 10, 8)
        layout.setSpacing(8)
        layout.addWidget(self.command)
        layout.addWidget(splitter)
        self.setCentralWidget(central)
        self.build_menus()
        self.build_toolbar()
        self.update_title()
        self.update_status()

    def update_title(self):
        name = Path(self.project_path).name if self.project_path else None
        title = f"{APP_NAME} — {name}" if name else APP_NAME
        if self.dirty:
            title += " *"
        self.setWindowTitle(title)

    def update_status(self, message=None):
        if message:
            self.statusBar().showMessage(message)
            return
        if self.df is None:
            self.statusBar().showMessage("Abra um arquivo (Ctrl+O) ou carregue os dados de exemplo.")
            return
        proj = Path(self.project_path).name if self.project_path else "sem arquivo"
        state = "não salvo" if self.dirty else "salvo"
        panel_info = ""
        if self.panel_spec:
            bal = "bal." if self.panel_spec["balanced"] else "desbal."
            panel_info = f"  |  Painel: N={self.panel_spec['n_entities']}, {bal}"
        self.statusBar().showMessage(
            f"Projeto: {proj}  |  Amostra: {len(self.df)} obs.  |  Séries: {self.df.shape[1]}{panel_info}  |  {state}"
        )

    def mark_dirty(self, dirty=True):
        self.dirty = dirty
        self.update_title()
        self.update_status()

    def _add_closable_tab(self, widget, title):
        index = self.tabs.addTab(widget, title)
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(4, 0, 8, 0)
        layout.setSpacing(0)
        btn = QPushButton("×")
        btn.setObjectName("tabClose")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setFixedSize(18, 18)
        btn.clicked.connect(lambda checked=False, w=widget: self.tabs.removeTab(self.tabs.indexOf(w)))
        layout.addWidget(btn)
        self.tabs.tabBar().setTabButton(index, self.tabs.tabBar().ButtonPosition.RightSide, container)
        return index

    def action(self, menu, text, slot, shortcut=None):
        item = QAction(text, self)
        if shortcut:
            item.setShortcut(QKeySequence(shortcut))
        item.triggered.connect(lambda checked=False: slot())
        menu.addAction(item)
        return item

    def build_toolbar(self):
        tb = QToolBar("Atalhos")
        tb.setMovable(False)
        self.addToolBar(tb)
        self.action(tb, "Abrir", self.open_file)
        self.action(tb, "Salvar", self.save_project_dialog)
        self.action(tb, "BCB", self.import_sgs)
        tb.addSeparator()
        self.action(tb, "MQO", self.ols_dialog)
        self.action(tb, "Painel", self.panel_dialog)
        self.action(tb, "ADF", self.adf_dialog)
        self.action(tb, "ARIMA", self.arima_dialog)
        self.action(tb, "VAR", self.var_dialog)
        self.action(tb, "Correlograma", self.correl_dialog)
        self.action(tb, "Gráfico", lambda: self.on_selected("plot"))

    def build_menus(self):
        self.menuBar().setNativeMenuBar(True)
        file = self.menuBar().addMenu("Arquivo")
        self.action(file, "Abrir projeto (.ov)...", self.open_project_dialog)
        self.action(file, "Salvar projeto (.ov)", self.save_project_dialog, "Ctrl+S")
        self.action(file, "Salvar projeto como...", lambda: self.save_project_dialog(save_as=True), "Ctrl+Shift+S")
        file.addSeparator()
        self.action(file, "Abrir dados ou projeto...", self.open_file, "Ctrl+O")
        self.action(file, "Carregar dados de exemplo", self.load_example)
        self.action(file, "Importar série do Banco Central...", self.import_sgs)
        file.addSeparator()
        self.action(file, "Salvar dados em CSV...", self.save_data)
        self.action(file, "Salvar resultado da aba...", self.save_result)
        self.action(file, "Sair", self.close)

        view = self.menuBar().addMenu("Ver")
        self.action(view, "Estatísticas descritivas", lambda: self.on_selected("stats"))
        self.action(view, "Correlação", lambda: self.on_selected("corr"))
        self.action(view, "Correlograma (ACF/PACF)...", self.correl_dialog)
        self.action(view, "Gráfico de linha", lambda: self.on_selected("plot"))
        self.action(view, "Dispersão (2 séries)", lambda: self.on_selected("scat"))

        estimate = self.menuBar().addMenu("Estimar")
        self.action(estimate, "MQO...", self.ols_dialog)
        self.action(estimate, "Estrutura de Painel...", self.panelset_dialog)
        self.action(estimate, "Painel (Pooled / FE / RE / FD)...", self.panel_dialog)
        estimate.addSeparator()
        self.action(estimate, "Teste ADF...", self.adf_dialog)
        self.action(estimate, "Cointegração (Engle-Granger)...", self.coint_dialog)
        self.action(estimate, "ARIMA (com previsão)...", self.arima_dialog)
        estimate.addSeparator()
        self.action(estimate, "VAR...", self.var_dialog)
        self.action(estimate, "Impulso-Resposta (IRF)...", self.irf_dialog)
        self.action(estimate, "Decomposição da Variância (FEVD)...", self.fevd_dialog)
        self.action(estimate, "Causalidade de Granger...", self.granger_dialog)

        help_menu = self.menuBar().addMenu("Ajuda")
        self.action(help_menu, "Comandos", lambda: self.execute("help"), "F1")
        self.action(help_menu, "Sobre", lambda: QMessageBox.about(
            self, APP_NAME, f"{APP_NAME} {__version__}\nEconometria de código aberto (GPL-3)."))

    def error(self, message):
        QMessageBox.warning(self, APP_NAME, str(message))

    def filter_series(self, text):
        needle = text.strip().lower()
        for i in range(self.series.count()):
            item = self.series.item(i)
            item.setHidden(needle not in item.text().lower())

    def set_data(self, df):
        self.df = df
        self.table.setModel(FrameModel(df))
        self.series.clear()
        self.series.addItems(list(df.columns))
        self.series_label.setText(f"Séries ({df.shape[1]})")
        self.filter_series(self.series_filter.text())
        self.update_status()

    def replace_data(self, df):
        while self.tabs.count() > 1:
            self.tabs.removeTab(1)
        self.last_eq = None
        self.panel_spec = None
        self.last_panel = None
        self.set_data(df)

    def collect_results(self):
        results = []
        for i in range(1, self.tabs.count()):
            widget = self.tabs.widget(i)
            if isinstance(widget, QPlainTextEdit):
                results.append({
                    "title": self.tabs.tabText(i),
                    "text": widget.toPlainText(),
                })
        return results

    def collect_equations(self):
        equations = []
        for i in range(1, self.tabs.count()):
            widget = self.tabs.widget(i)
            if isinstance(widget, EquationWidget):
                equations.append(widget.eq)
        return equations

    def collect_panels(self):
        panels = []
        for i in range(1, self.tabs.count()):
            widget = self.tabs.widget(i)
            if isinstance(widget, PanelWidget):
                panels.append(widget.res)
        return panels

    def _apply_loaded_project(self, path, df, results, history, meta):
        self.replace_data(df)
        self.panel_spec = meta.get("panel_spec")
        for item in results:
            self._add_closable_tab(self._text_widget(item["text"]), item["title"])
        for eq_dict in meta.get("equations", []):
            eq = EquationResult.from_dict(eq_dict)
            self.last_eq = eq
            self._add_closable_tab(EquationWidget(eq, self), eq.title())
        for p_dict in meta.get("panels", []):
            p_res = PanelResult.from_dict(p_dict)
            self.last_panel = p_res
            self._add_closable_tab(PanelWidget(p_res, lambda: self.df, self), p_res.title())
        self.command.history = list(history)
        self.command.position = len(self.command.history)
        self.project_path = str(path)
        self.mark_dirty(False)

    def save_project_to(self, path):
        if self.df is None:
            raise ValueError("Não há dados para salvar no projeto.")
        project.save_project(
            path,
            self.df,
            self.collect_results(),
            self.command.history,
            equations=self.collect_equations(),
            panel_spec=self.panel_spec,
            panels=self.collect_panels(),
            compression="AUTO",
        )
        self.project_path = str(path)
        self.mark_dirty(False)

    def load_project_from(self, path):
        df, results, history, meta = project.load_project(path)
        self._apply_loaded_project(path, df, results, history, meta)

    def save_project_async(self, path):
        if self.df is None:
            self.error("Não há dados para salvar no projeto.")
            return False
        if self._io_worker is not None and self._io_worker.isRunning():
            self.update_status("Aguarde a operação de arquivo atual terminar...")
            return False
        self.update_status(f"Salvando projeto em {Path(path).name}...")
        worker = ProjectSaveWorker(
            path,
            self.df,
            self.collect_results(),
            list(self.command.history),
            self.collect_equations(),
            self.panel_spec,
            self.collect_panels(),
            compression="AUTO",
            parent=self,
        )
        self._io_worker = worker
        worker.succeeded.connect(self._on_save_succeeded)
        worker.failed.connect(self._on_save_failed)
        worker.finished.connect(self._clear_io_worker)
        worker.start()
        return True

    def load_project_async(self, path):
        if self._io_worker is not None and self._io_worker.isRunning():
            self.update_status("Aguarde a operação de arquivo atual terminar...")
            return False
        self.update_status(f"Abrindo projeto {Path(path).name}...")
        worker = ProjectLoadWorker(path, parent=self)
        self._io_worker = worker
        worker.succeeded.connect(self._on_load_succeeded)
        worker.failed.connect(self._on_load_failed)
        worker.finished.connect(self._clear_io_worker)
        worker.start()
        return True

    def _on_save_succeeded(self, path):
        self.project_path = str(path)
        self.mark_dirty(False)

    def _on_save_failed(self, message):
        self.update_status()
        self.error(f"Não consegui salvar o projeto:\n{message}")

    def _on_load_succeeded(self, path, df, results, history, meta):
        self._apply_loaded_project(path, df, results, history, meta)

    def _on_load_failed(self, message):
        self.update_status()
        self.error(f"Não consegui abrir o projeto:\n{message}")

    def _clear_io_worker(self):
        self._io_worker = None

    def save_project_dialog(self, save_as=False):
        if self.df is None:
            self.error("Não há dados para salvar no projeto.")
            return False
        path = self.project_path if (self.project_path and not save_as) else None
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "Salvar projeto OpenViews", "projeto.ov", "Projeto OpenViews (*.ov)"
            )
            if not path:
                return False
            if not path.lower().endswith(".ov"):
                path += ".ov"
        return self.save_project_async(path)

    def open_project_dialog(self):
        if self.dirty and not self.confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir projeto OpenViews", "", "Projeto OpenViews (*.ov)"
        )
        if not path:
            return
        self.load_project_async(path)

    def confirm_discard(self):
        reply = QMessageBox.question(
            self,
            APP_NAME,
            "Há alterações não salvas. Deseja salvar o projeto antes de continuar?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if reply == QMessageBox.Save:
            return self.save_project_dialog()
        return reply == QMessageBox.Discard

    def closeEvent(self, event):
        if self.dirty and not self.confirm_discard():
            event.ignore()
            return
        event.accept()

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir dados ou projeto",
            "",
            "OpenViews e Dados (*.ov *.csv *.txt *.xlsx *.xlsm);;Projeto OpenViews (*.ov);;Dados (*.csv *.txt *.xlsx *.xlsm)",
        )
        if not path:
            return
        if path.lower().endswith(".ov"):
            if self.dirty and not self.confirm_discard():
                return
            self.load_project_async(path)
            return
        try:
            self.replace_data(data.read_file(path))
            self.project_path = None
            self.mark_dirty(True)
        except Exception as exc:
            self.error(f"Não consegui abrir o arquivo:\n{exc}")

    def load_example(self):
        rng = np.random.default_rng(42)
        n = 120
        index = pd.date_range("2015-01-01", periods=n, freq="MS", name="data")
        renda = 100 + np.cumsum(rng.normal(0.5, 1.5, n))
        juros = 10 + np.cumsum(rng.normal(0, 0.25, n))
        consumo = 15 + 0.8 * renda - 0.6 * juros + rng.normal(0, 2, n)
        self.replace_data(pd.DataFrame({"consumo": consumo, "renda": renda, "juros": juros}, index=index))
        self.project_path = None
        self.mark_dirty(True)
        self.update_status("Dados FICTÍCIOS de exemplo. Tente: ls consumo c renda juros")

    def import_sgs(self):
        values = ask(self, "Banco Central (SGS)", [("Código da série (433 = IPCA mensal)", "433"),
                                                  ("Início (dd/mm/aaaa)", "01/01/2018"),
                                                  ("Fim (vazio = hoje)", "")])
        if not values:
            return
        if self.df is not None and not isinstance(self.df.index, pd.DatetimeIndex):
            return self.error("Sua base atual não tem datas, então não dá para juntar a série.")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            new = data.fetch_sgs(*values)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            return self.error(f"Falha ao baixar a série:\n{exc}")
        QApplication.restoreOverrideCursor()
        if self.df is None:
            self.set_data(new)
        else:
            name = new.columns[0]
            old = self.df.drop(columns=name, errors="ignore")
            self.set_data(old.join(new, how="outer").sort_index())
        self.mark_dirty(True)

    def save_data(self):
        if self.df is None:
            return self.error("Não há dados para salvar.")
        path, _ = QFileDialog.getSaveFileName(self, "Salvar dados", "dados.csv", "CSV (*.csv)")
        if path:
            try:
                self.df.to_csv(path, sep=";", decimal=",", encoding="utf-8-sig",
                               index=isinstance(self.df.index, pd.DatetimeIndex), date_format="%Y-%m-%d")
            except OSError as exc:
                self.error(exc)

    def save_result(self):
        widget = self.tabs.currentWidget()
        if isinstance(widget, EquationWidget):
            text = widget.eq.summary_text()
        elif isinstance(widget, PanelWidget):
            text = widget.res.summary_text()
        elif isinstance(widget, QPlainTextEdit):
            text = widget.toPlainText()
        else:
            return self.error("Abra uma aba de resultado. Gráficos se salvam pelo ícone de disquete.")
        path, _ = QFileDialog.getSaveFileName(self, "Salvar resultado", "resultado.txt", "Texto (*.txt)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)
            except OSError as exc:
                self.error(exc)

    def selected(self):
        return [name for name in (self.series.item(i).text() for i in range(self.series.count())
                                  if self.series.item(i).isSelected())]

    def on_selected(self, command):
        names = self.selected()
        if not names:
            return self.error("Selecione uma ou mais séries na lista à esquerda.")
        self.execute(f"{command} {' '.join(names)}")

    def ols_dialog(self):
        names = self.selected()
        values = ask(self, "Mínimos Quadrados", [
            ("Variável dependente", names[0] if names else ""),
            ("Regressores", " ".join(["c"] + names[1:])),
            ("Erros padrão (padrao, white ou nw)", "padrao")])
        if values:
            flag = ""
            opt = values[2].lower()
            if opt == "white":
                flag = " --white"
            elif opt in ("nw", "hac"):
                flag = " --nw"
            self.execute(f"ls {values[0]} {values[1]}{flag}")

    def panelset_dialog(self):
        names = self.selected()
        values = ask(self, "Estrutura de Painel", [
            ("Unidade (id)", names[0] if names else ""),
            ("Tempo (t)", names[1] if len(names) > 1 else ""),
        ])
        if values and values[0] and values[1]:
            self.execute(f"panelset {values[0]} {values[1]}")

    def panel_dialog(self):
        if not self.panel_spec:
            self.panelset_dialog()
            if not self.panel_spec:
                return
        names = self.selected()
        values = ask(self, "Estimar Dados em Painel", [
            ("Variável dependente", names[0] if names else ""),
            ("Explicativas (ex.: c x1 x2)", " ".join(["c"] + names[1:])),
            ("Método (pooled, fe, fe_time, fe_both, re, fd)", "fe"),
            ("Erros padrão (unadjusted, robust, cluster_entity, cluster_time, cluster_both)", "unadjusted"),
        ])
        if values and values[0] and values[1]:
            method = values[2] or "fe"
            se = values[3] or "unadjusted"
            self.execute(f"panel {values[0]} {values[1]} --{method} --{se}")

    def adf_dialog(self):
        names = self.selected()
        values = ask(self, "Teste ADF", [("Série", names[0] if names else ""),
                                        ("n, c ou ct", "c")])
        if values:
            self.execute(f"adf {values[0]} {values[1]}")

    def coint_dialog(self):
        names = self.selected()
        values = ask(self, "Cointegração (Engle-Granger)", [
            ("Séries (y x1 x2 ...)", " ".join(names)),
            ("c ou ct", "c")])
        if values and values[0]:
            self.execute(f"coint {values[0]} {values[1] or 'c'}")

    def arima_dialog(self):
        names = self.selected()
        values = ask(self, "ARIMA com previsão", [
            ("Série", names[0] if names else ""),
            ("Ordem (p d q)", "1 0 1"),
            ("Passos de previsão", "12")])
        if values and values[0] and values[1]:
            h = values[2] or "12"
            self.execute(f"arima {values[0]} {values[1]} {h}")

    def var_dialog(self):
        names = self.selected()
        values = ask(self, "Modelo VAR", [
            ("Séries endógenas (y1 y2 ...)", " ".join(names)),
            ("Defasagens (vazio = auto AIC)", "")])
        if values and values[0]:
            lags = f" {values[1]}" if values[1] else ""
            self.execute(f"var {values[0]}{lags}")

    def irf_dialog(self):
        names = self.selected()
        values = ask(self, "Função Impulso-Resposta (IRF)", [
            ("Séries endógenas (y1 y2 ...)", " ".join(names)),
            ("Defasagens (ex.: 1)", "1"),
            ("Períodos (horizonte)", "10")])
        if values and values[0]:
            lags = values[1] or "1"
            h = values[2] or "10"
            self.execute(f"irf {values[0]} {lags} {h}")

    def fevd_dialog(self):
        names = self.selected()
        values = ask(self, "Decomposição da Variância (FEVD)", [
            ("Séries endógenas (y1 y2 ...)", " ".join(names)),
            ("Defasagens (ex.: 1)", "1"),
            ("Períodos (horizonte)", "10")])
        if values and values[0]:
            lags = values[1] or "1"
            h = values[2] or "10"
            self.execute(f"fevd {values[0]} {lags} {h}")

    def granger_dialog(self):
        names = self.selected()
        values = ask(self, "Causalidade de Granger", [
            ("Variável dependente (y)", names[0] if names else ""),
            ("Variável explicativa (x)", names[1] if len(names) > 1 else ""),
            ("Defasagens máximas (maxlag)", "4")])
        if values and values[0] and values[1]:
            maxlag = values[2] or "4"
            self.execute(f"granger {values[0]} {values[1]} {maxlag}")

    def correl_dialog(self):
        names = self.selected()
        values = ask(self, "Correlograma (ACF/PACF)", [
            ("Série", names[0] if names else ""),
            ("Defasagens", "20")])
        if values and values[0]:
            lags = values[1] or "20"
            self.execute(f"correl {values[0]} {lags}")

    def run_command(self):
        text = self.command.text().strip()
        if text:
            self.command.remember(text)
            if self.execute(text):
                self.command.clear()

    def _text_widget(self, content):
        return _make_mono_text(content)

    def _store_eq_series(self, eq: EquationResult):
        if self.df is None or eq.extra.get("compact") or not eq.resid:
            return
        updated = self.df.copy()
        idx = eq._index()
        updated["resid"] = np.nan
        updated["fit"] = np.nan
        updated.loc[idx, "resid"] = eq.resid
        updated.loc[idx, "fit"] = eq.fitted
        self.set_data(updated)

    def execute(self, line):
        try:
            kind, title, content = engine.run(
                self.df,
                line,
                last_eq=self.last_eq,
                panel_spec=self.panel_spec,
                last_panel=self.last_panel,
            )
        except Exception as exc:
            self.error(exc)
            return False
        if kind == "data":
            self.set_data(content)
            self.mark_dirty(True)
            return True
        if kind == "panel_spec":
            self.panel_spec = content
            widget = self._text_widget(content["text"])
            self.tabs.setCurrentIndex(self._add_closable_tab(widget, title))
            self.mark_dirty(True)
            return True
        if kind == "panel":
            self.last_panel = content
            widget = PanelWidget(content, lambda: self.df, self)
            self.tabs.setCurrentIndex(self._add_closable_tab(widget, title))
            self.mark_dirty(True)
            return True
        if kind == "equation":
            self.last_eq = content
            self._store_eq_series(content)
            widget = EquationWidget(content, self)
            self.tabs.setCurrentIndex(self._add_closable_tab(widget, title))
            self.mark_dirty(True)
            return True
        if kind == "forecast":
            text, plot_data = content
            self._add_closable_tab(self._text_widget(text), title)
            chart_widget = self.forecast_chart(plot_data)
            self.tabs.setCurrentIndex(self._add_closable_tab(chart_widget, f"Gráfico {title}"))
            self.mark_dirty(True)
            return True
        if kind == "correl":
            text, plot_data = content
            self._add_closable_tab(self._text_widget(text), title)
            chart_widget = self.correl_chart(plot_data)
            self.tabs.setCurrentIndex(self._add_closable_tab(chart_widget, f"Gráfico {title}"))
            self.mark_dirty(True)
            return True
        if kind == "irf":
            text, plot_data = content
            self._add_closable_tab(self._text_widget(text), title)
            chart_widget = self.irf_chart(plot_data)
            self.tabs.setCurrentIndex(self._add_closable_tab(chart_widget, f"Gráfico {title}"))
            self.mark_dirty(True)
            return True
        if kind == "text":
            widget = self._text_widget(content)
        else:
            widget = self.chart(kind, content)
        self.tabs.setCurrentIndex(self._add_closable_tab(widget, title))
        self.mark_dirty(True)
        return True

    def irf_chart(self, plot_data):
        names = plot_data["names"]
        k = len(names)
        periods = plot_data["periods"]
        irfs = plot_data["irfs"]
        lower = plot_data["lower"]
        upper = plot_data["upper"]

        figure = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(figure)
        for i, resp in enumerate(names):
            for j, shock in enumerate(names):
                ax = figure.add_subplot(k, k, i * k + j + 1)
                ax.plot(periods, irfs[:, i, j], linewidth=1.4)
                ax.fill_between(periods, lower[:, i, j], upper[:, i, j], alpha=0.18)
                ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
                ax.set_title(f"{resp} <- {shock}", fontsize=9)
                ax.tick_params(labelsize=8)
                ax.grid(alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(NavigationToolbar2QT(canvas, widget))
        layout.addWidget(canvas)
        return widget

    def correl_chart(self, plot_data):
        figure = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(figure)
        lags = plot_data["lags"]
        ci = plot_data["ci"]
        for idx, (key, title) in enumerate([("acf", "ACF (Autocorrelação)"),
                                            ("pacf", "PACF (Autocorrelação Parcial)")], start=1):
            ax = figure.add_subplot(1, 2, idx)
            ax.bar(lags, plot_data[key], width=0.5, alpha=0.8)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.axhline(ci, linestyle="--", linewidth=0.8, alpha=0.7)
            ax.axhline(-ci, linestyle="--", linewidth=0.8, alpha=0.7)
            ax.set_title(f"{title} — {plot_data['name']}")
            ax.set_xlabel("Defasagem")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(NavigationToolbar2QT(canvas, widget))
        layout.addWidget(canvas)
        return widget

    def forecast_chart(self, plot_data):
        figure = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(figure)
        axes = figure.add_subplot()
        hist = plot_data["hist"]
        mean = plot_data["mean"]
        lower = plot_data["lower"]
        upper = plot_data["upper"]
        axes.plot(hist.index, hist.values, label=plot_data["name"])
        axes.plot(mean.index, mean.values, linestyle="--", label="Previsão")
        axes.fill_between(mean.index, lower.values, upper.values, alpha=0.2, label="IC 95%")
        p, d, q = plot_data["order"]
        axes.set_title(f"Previsão ARIMA({p},{d},{q}) — {plot_data['name']}")
        axes.legend(frameon=False)
        axes.grid(alpha=0.25)
        axes.spines[["top", "right"]].set_visible(False)
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(NavigationToolbar2QT(canvas, widget))
        layout.addWidget(canvas)
        return widget

    def chart(self, kind, series):
        figure = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(figure)
        axes = figure.add_subplot()
        if kind == "scat":
            x, y = series
            axes.scatter(x, y, s=18, alpha=0.75)
            axes.set_xlabel(x.name)
            axes.set_ylabel(y.name)
        else:
            for s in series:
                axes.plot(s.index if isinstance(s.index, pd.DatetimeIndex) else s.index + 1, s, label=s.name)
            axes.legend(frameon=False)
        axes.grid(alpha=0.25)
        axes.spines[["top", "right"]].set_visible(False)
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(NavigationToolbar2QT(canvas, widget))
        layout.addWidget(canvas)
        return widget


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
