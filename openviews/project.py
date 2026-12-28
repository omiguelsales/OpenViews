"""Salvar e abrir projetos OpenViews (.ov) com segurança (ZIP com CSV e JSON)."""
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import zipfile

import pandas as pd

from . import __version__
from .equation import EquationResult

PROJECT_FORMAT_VERSION = 1


def save_project(path, df, results=None, history=None, equations=None):
    """Salva sessão completa em arquivo .ov usando escrita atômica."""
    if df is None:
        raise ValueError("Não há dados para salvar no projeto.")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    is_datetime = isinstance(df.index, pd.DatetimeIndex)
    index_name = df.index.name

    eq_payload = []
    for eq in (equations or []):
        if isinstance(eq, EquationResult):
            eq_payload.append(eq.to_dict())
        elif isinstance(eq, dict):
            eq_payload.append(eq)

    meta = {
        "format": "openviews-project",
        "format_version": PROJECT_FORMAT_VERSION,
        "app_version": __version__,
        "index_type": "datetime" if is_datetime else "range",
        "index_name": index_name,
        "columns": [str(c) for c in df.columns],
        "results": [
            {"title": str(item["title"]), "text": str(item["text"])}
            for item in (results or [])
        ],
        "equations": eq_payload,
        "history": [str(cmd) for cmd in (history or [])],
    }

    csv_buffer = StringIO()
    df.to_csv(
        csv_buffer,
        index=is_datetime,
        index_label=index_name if is_datetime else None,
        date_format="%Y-%m-%dT%H:%M:%S",
        na_rep="",
    )
    csv_bytes = csv_buffer.getvalue().encode("utf-8")
    meta_bytes = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(
        prefix=".openviews_", suffix=".tmp", dir=str(target.parent)
    )
    try:
        os.close(fd)
        with zipfile.ZipFile(tmp_name, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("meta.json", meta_bytes)
            zf.writestr("data.csv", csv_bytes)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_project(path):
    """Lê um arquivo .ov e devolve (df, results, history, meta)."""
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"Arquivo de projeto não encontrado: {target}")

    try:
        zf_ctx = zipfile.ZipFile(target, mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Arquivo .ov inválido ou corrompido.") from exc

    with zf_ctx as zf:
        names = set(zf.namelist())
        if "meta.json" not in names or "data.csv" not in names:
            raise ValueError("Arquivo .ov incompleto (faltam meta.json ou data.csv).")

        try:
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Metadados inválidos no arquivo .ov.") from exc

        if not isinstance(meta, dict) or meta.get("format") != "openviews-project":
            raise ValueError("Formato de projeto .ov não reconhecido.")

        if meta.get("format_version") != PROJECT_FORMAT_VERSION:
            raise ValueError("Versão do arquivo .ov incompatível com esta versão do OpenViews.")

        raw_csv = zf.read("data.csv").decode("utf-8")
        index_type = meta.get("index_type", "range")
        if index_type == "datetime":
            df = pd.read_csv(StringIO(raw_csv), index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index)
            df.index.name = meta.get("index_name")
        else:
            df = pd.read_csv(StringIO(raw_csv))
            df.index = pd.RangeIndex(start=0, stop=len(df))
            df.index.name = meta.get("index_name")

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        results = []
        for item in meta.get("results", []):
            if isinstance(item, dict) and "title" in item and "text" in item:
                results.append({"title": str(item["title"]), "text": str(item["text"])})

        history = [str(cmd) for cmd in meta.get("history", [])]

    return df, results, history, meta
