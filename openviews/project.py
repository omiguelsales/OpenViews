"""Salvar e abrir projetos OpenViews (.ov) com segurança (ZIP com CSV e JSON)."""
import json
import os
from pathlib import Path
import tempfile
import zipfile

import pandas as pd

from . import __version__
from .equation import EquationResult
from .panel import PanelResult

PROJECT_FORMAT_VERSION = 1
AUTO_STORED_THRESHOLD = 250_000


def _resolve_compression(compression, n_rows):
    if compression is None:
        return zipfile.ZIP_DEFLATED
    if isinstance(compression, int):
        if compression in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
            return compression
        raise ValueError(f"Compressão ZIP inválida: {compression}")
    opt = str(compression).strip().upper()
    if opt in ("DEFLATE", "ZIP_DEFLATED"):
        return zipfile.ZIP_DEFLATED
    if opt in ("STORED", "ZIP_STORED", "NONE"):
        return zipfile.ZIP_STORED
    if opt == "AUTO":
        return zipfile.ZIP_STORED if n_rows >= AUTO_STORED_THRESHOLD else zipfile.ZIP_DEFLATED
    raise ValueError(f"Opção de compressão desconhecida: '{compression}'. Use 'DEFLATE', 'STORED' ou 'AUTO'.")


def save_project(
    path,
    df,
    results=None,
    history=None,
    equations=None,
    panel_spec=None,
    panels=None,
    compression="DEFLATE",
    csv_chunksize=250_000,
):
    """Salva sessão completa em arquivo .ov usando arquivo temporário em disco e escrita atômica."""
    if df is None:
        raise ValueError("Não há dados para salvar no projeto.")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    zip_compression = _resolve_compression(compression, len(df))
    is_datetime = isinstance(df.index, pd.DatetimeIndex)
    index_name = df.index.name

    eq_payload = []
    for eq in (equations or []):
        if isinstance(eq, EquationResult):
            eq_payload.append(eq.to_dict())
        elif isinstance(eq, dict):
            eq_payload.append(eq)

    panel_payload = []
    for p in (panels or []):
        if isinstance(p, PanelResult):
            panel_payload.append(p.to_dict())
        elif isinstance(p, dict):
            panel_payload.append(p)

    string_cols = [
        str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
    ]

    meta = {
        "format": "openviews-project",
        "format_version": PROJECT_FORMAT_VERSION,
        "app_version": __version__,
        "index_type": "datetime" if is_datetime else "range",
        "index_name": index_name,
        "columns": [str(c) for c in df.columns],
        "string_columns": string_cols,
        "compression": "STORED" if zip_compression == zipfile.ZIP_STORED else "DEFLATE",
        "results": [
            {"title": str(item["title"]), "text": str(item["text"])}
            for item in (results or [])
        ],
        "equations": eq_payload,
        "panel_spec": panel_spec if isinstance(panel_spec, dict) else None,
        "panels": panel_payload,
        "history": [str(cmd) for cmd in (history or [])],
    }

    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    fd_zip, tmp_zip = tempfile.mkstemp(
        prefix=".openviews_", suffix=".tmp", dir=str(target.parent)
    )
    fd_csv, tmp_csv = tempfile.mkstemp(
        prefix=".openviews_csv_", suffix=".tmp", dir=str(target.parent)
    )
    try:
        os.close(fd_zip)
        os.close(fd_csv)

        df.to_csv(
            tmp_csv,
            index=is_datetime,
            index_label=index_name if is_datetime else None,
            date_format="%Y-%m-%dT%H:%M:%S",
            na_rep="",
            encoding="utf-8",
            chunksize=max(1, int(csv_chunksize)),
        )

        with zipfile.ZipFile(tmp_zip, mode="w", compression=zip_compression, allowZip64=True) as zf:
            zf.writestr("meta.json", meta_bytes)
            zf.write(tmp_csv, arcname="data.csv")

        os.replace(tmp_zip, target)
    except Exception:
        if os.path.exists(tmp_zip):
            os.unlink(tmp_zip)
        raise
    finally:
        if os.path.exists(tmp_csv):
            os.unlink(tmp_csv)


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

        index_type = meta.get("index_type", "range")
        with zf.open("data.csv", mode="r") as raw_stream:
            if index_type == "datetime":
                df = pd.read_csv(raw_stream, index_col=0, parse_dates=True, encoding="utf-8")
                df.index = pd.to_datetime(df.index)
                df.index.name = meta.get("index_name")
            else:
                df = pd.read_csv(raw_stream, encoding="utf-8")
                df.index = pd.RangeIndex(start=0, stop=len(df))
                df.index.name = meta.get("index_name")

        string_cols = set(meta.get("string_columns", []))
        panel_spec = meta.get("panel_spec")
        if isinstance(panel_spec, dict) and panel_spec.get("id_col"):
            id_col = panel_spec["id_col"]
            if id_col in df.columns and not pd.api.types.is_numeric_dtype(df[id_col]):
                string_cols.add(id_col)

        for col in df.columns:
            if col not in string_cols and not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        results = []
        for item in meta.get("results", []):
            if isinstance(item, dict) and "title" in item and "text" in item:
                results.append({"title": str(item["title"]), "text": str(item["text"])})

        history = [str(cmd) for cmd in meta.get("history", [])]

    return df, results, history, meta
