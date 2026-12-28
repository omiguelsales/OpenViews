"""Leitura de arquivos e séries do Banco Central."""
import csv
import json
import re
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


def _clean_name(name, used):
    base = "".join(ch if ch.isalnum() else "_" for ch in str(name).strip()).strip("_").lower()
    base = base or "serie"
    if base[0].isdigit():
        base = "s_" + base
    if base in {"c", "log", "exp", "sqrt", "abs", "d", "dlog"}:  # nomes reservados
        base += "_1"
    new, i = base, 2
    while new in used:
        new, i = f"{base}_{i}", i + 1
    used.add(new)
    return new


def prepare(df):
    """Padroniza nomes, usa a coluna de datas como índice, converte números e preserva texto (id de painel)."""
    df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    if df.empty:
        raise ValueError("O arquivo não contém dados válidos.")
    first = df.columns[0]
    col = df[first]
    if not pd.api.types.is_numeric_dtype(col):
        text = col.astype(str)
        iso = text.str.match(r"^\d{4}-\d{2}").all()
        dates = pd.to_datetime(col, errors="coerce", format="ISO8601" if iso else "mixed",
                               dayfirst=not iso)
        if dates.notna().all():
            df = df.drop(columns=first)
            df.index = pd.DatetimeIndex(dates, name="data")
            df = df.sort_index()
    used = set()
    df.columns = [_clean_name(c, used) for c in df.columns]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raw = df[c].astype("string").str.strip()
            if raw.str.contains(",", na=False).any():  # formato 1.234,56
                raw = raw.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            num = pd.to_numeric(raw, errors="coerce")
            if num.notna().sum() == df[c].notna().sum():
                df[c] = num.astype(float)
            else:
                df[c] = df[c].astype("string").str.strip()
        else:
            df[c] = df[c].astype(float)
    if df.select_dtypes("number").empty:
        raise ValueError("Não encontrei nenhuma coluna numérica no arquivo.")
    return df


def read_file(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        return prepare(pd.read_excel(path))
    try:
        sample = path.read_text(encoding="utf-8-sig")[:5000]
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        sample = path.read_text(encoding="latin-1")[:5000]
        encoding = "latin-1"
    header = sample.splitlines()[0] if sample else ""
    sep = max([";", "\t", ","], key=header.count)
    decimal = "." if sep == "," else ","
    df = pd.read_csv(path, sep=sep, encoding=encoding, quoting=csv.QUOTE_MINIMAL,
                     decimal=decimal, thousands="." if decimal == "," and _has_thousands(sample) else None)
    return prepare(df)


def _has_thousands(sample):
    return bool(re.search(r"\d{1,3}(\.\d{3})+,\d", sample))


def parse_sgs(payload, name):
    if not isinstance(payload, list) or not payload:
        raise ValueError("O Banco Central não devolveu dados para esse código/período.")
    index = pd.to_datetime([p["data"] for p in payload], format="%d/%m/%Y")
    values = pd.to_numeric([p["valor"] for p in payload], errors="coerce")
    return pd.DataFrame({name: values}, index=pd.DatetimeIndex(index, name="data"), dtype=float)


def fetch_sgs(code, start="", end=""):
    """Baixa uma série do SGS. Datas no formato dd/mm/aaaa."""
    query = {"formato": "json"}
    if start:
        query["dataInicial"] = start
    if end:
        query["dataFinal"] = end
    url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{int(code)}/dados?"
           + urllib.parse.urlencode(query))
    context = ssl.create_default_context()
    try:  # no Mac, o Python do python.org pode vir sem certificados instalados
        import certifi
        context.load_verify_locations(certifi.where())
    except ImportError:
        pass
    with urllib.request.urlopen(url, timeout=30, context=context) as response:
        payload = json.load(response)
    return parse_sgs(payload, f"sgs{int(code)}")
