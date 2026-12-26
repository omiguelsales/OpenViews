"""Interface gráfica."""
import sys

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, Qt
from PySide6.QtGui import QAction, QFont, QFontDatabase, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QDialogButtonBox,
                               QFileDialog, QFormLayout, QLineEdit, QListWidget, QMainWindow,
                               QMessageBox, QPlainTextEdit, QSplitter, QTableView, QTabWidget,
                               QVBoxLayout, QWidget)

from . import APP_NAME, __version__, data, engine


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
            return "NA" if pd.isna(value) else f"{value:.10g}"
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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.df = None
        self.setWindowTitle(APP_NAME)
        self.resize(1100, 720)

        self.series = QListWidget()
        self.series.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table = QTableView()
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.addTab(self.table, "Planilha")
        self.tabs.tabBar().setTabButton(0, self.tabs.tabBar().ButtonPosition.RightSide, None)
        self.tabs.tabCloseRequested.connect(lambda i: i and self.tabs.removeTab(i))

        splitter = QSplitter()
        splitter.addWidget(self.series)
        splitter.addWidget(self.tabs)
        splitter.setSizes([200, 900])

        self.command = CommandLine()
        self.command.returnPressed.connect(self.run_command)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.command)
        layout.addWidget(splitter)
        self.setCentralWidget(central)
        self.build_menus()
        self.statusBar().showMessage("Abra um arquivo (Ctrl+O) ou carregue os dados de exemplo.")

    def action(self, menu, text, slot, shortcut=None):
        item = QAction(text, self)
        if shortcut:
            item.setShortcut(QKeySequence(shortcut))
        item.triggered.connect(lambda checked=False: slot())
        menu.addAction(item)

    def build_menus(self):
        file = self.menuBar().addMenu("Arquivo")
        self.action(file, "Abrir CSV ou Excel...", self.open_file, "Ctrl+O")
        self.action(file, "Carregar dados de exemplo", self.load_example)
        self.action(file, "Importar série do Banco Central...", self.import_sgs)
        file.addSeparator()
        self.action(file, "Salvar dados em CSV...", self.save_data, "Ctrl+S")
        self.action(file, "Salvar resultado da aba...", self.save_result)
        self.action(file, "Sair", self.close)

        view = self.menuBar().addMenu("Ver")
        self.action(view, "Estatísticas descritivas", lambda: self.on_selected("stats"))
        self.action(view, "Correlação", lambda: self.on_selected("corr"))
        self.action(view, "Gráfico de linha", lambda: self.on_selected("plot"))
        self.action(view, "Dispersão (2 séries)", lambda: self.on_selected("scat"))

        estimate = self.menuBar().addMenu("Estimar")
        self.action(estimate, "MQO...", self.ols_dialog)
        self.action(estimate, "Teste ADF...", self.adf_dialog)
        self.action(estimate, "Cointegração (Engle-Granger)...", self.coint_dialog)
        self.action(estimate, "ARIMA (com previsão)...", self.arima_dialog)

        help_menu = self.menuBar().addMenu("Ajuda")
        self.action(help_menu, "Comandos", lambda: self.execute("help"), "F1")
        self.action(help_menu, "Sobre", lambda: QMessageBox.about(
            self, APP_NAME, f"{APP_NAME} {__version__}\nEconometria de código aberto (GPL-3)."))

    def error(self, message):
        QMessageBox.warning(self, APP_NAME, str(message))

    def set_data(self, df):
        self.df = df
        self.table.setModel(FrameModel(df))
        self.series.clear()
        self.series.addItems(list(df.columns))
        self.statusBar().showMessage(f"{len(df)} observações, {df.shape[1]} séries")

    def replace_data(self, df):
        """Troca a base inteira; fecha resultados antigos para não misturar."""
        while self.tabs.count() > 1:
            self.tabs.removeTab(1)
        self.set_data(df)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Abrir dados", "", "Dados (*.csv *.txt *.xlsx *.xlsm)")
        if path:
            try:
                self.replace_data(data.read_file(path))
            except Exception as exc:
                self.error(f"Não consegui abrir o arquivo:\n{exc}")

    def load_example(self):
        import numpy as np
        rng = np.random.default_rng(42)
        n = 120
        index = pd.date_range("2015-01-01", periods=n, freq="MS", name="data")
        renda = 100 + np.cumsum(rng.normal(0.5, 1.5, n))
        juros = 10 + np.cumsum(rng.normal(0, 0.25, n))
        consumo = 15 + 0.8 * renda - 0.6 * juros + rng.normal(0, 2, n)
        self.replace_data(pd.DataFrame({"consumo": consumo, "renda": renda, "juros": juros}, index=index))
        self.statusBar().showMessage("Dados FICTÍCIOS de exemplo. Tente: ls consumo c renda juros")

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
        if not isinstance(widget, QPlainTextEdit):
            return self.error("Abra uma aba de resultado. Gráficos se salvam pelo ícone de disquete.")
        path, _ = QFileDialog.getSaveFileName(self, "Salvar resultado", "resultado.txt", "Texto (*.txt)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(widget.toPlainText())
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

    def run_command(self):
        text = self.command.text().strip()
        if text:
            self.command.remember(text)
            if self.execute(text):
                self.command.clear()

    def execute(self, line):
        try:
            kind, title, content = engine.run(self.df, line)
        except Exception as exc:
            self.error(exc)
            return False
        if kind == "data":
            self.set_data(content)
            return True
        if kind == "text":
            widget = QPlainTextEdit(content)
            widget.setReadOnly(True)
            font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
            font.setPointSize(10)
            widget.setFont(font)
            widget.setLineWrapMode(QPlainTextEdit.NoWrap)
        else:
            widget = self.chart(kind, content)
        self.tabs.setCurrentIndex(self.tabs.addTab(widget, title))
        return True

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
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
