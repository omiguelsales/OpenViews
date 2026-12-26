"""Interpreta os comandos digitados. Não depende da interface."""
import re

from . import models
from .expr import evaluate, split_terms

HELP = """Comandos do OpenViews

  ls y c x1 x2          regressão por MQO (c = constante)
  genr z = log(x)       cria uma série
  adf x [n|c|ct]        teste de raiz unitária
  stats x y             estatísticas descritivas
  corr x y z            matriz de correlação
  plot x y              gráfico de linha
  scat x y              dispersão (x no eixo horizontal)
  help                  esta ajuda

Nas expressões: + - * / ^, log( ), exp( ), sqrt( ), abs( ), d( ), dlog( ), x(-1)
Exemplo: ls dlog(consumo) c dlog(renda) juros(-1)
"""


def run(df, line):
    """Devolve (tipo, título, conteúdo). tipo: text, plot, scat ou data."""
    line = line.strip()
    if not line:
        raise ValueError("Digite um comando.")
    command, _, rest = line.partition(" ")
    command = command.lower()
    if command == "help":
        return "text", "Ajuda", HELP
    if df is None:
        raise ValueError("Abra um arquivo de dados primeiro.")
    if command == "genr":
        match = re.fullmatch(r"\s*([A-Za-z_]\w*)\s*=\s*(.+)", rest)
        if not match:
            raise ValueError("Use: genr nome = expressão")
        name = match.group(1).lower()
        if name in {"c", "log", "exp", "sqrt", "abs", "d", "dlog"}:
            raise ValueError(f"'{name}' é um nome reservado.")
        new = df.copy()
        new[name] = evaluate(match.group(2), df)
        return "data", name, new
    terms = split_terms(rest)
    if command == "ls":
        text, _ = models.ols_report(df, terms)
        return "text", "MQO " + (terms[0] if terms else ""), text
    if command == "adf":
        if not 1 <= len(terms) <= 2:
            raise ValueError("Use: adf x [n|c|ct]")
        return "text", "ADF " + terms[0], models.adf_report(df, *terms)
    if command == "stats":
        return "text", "Estatísticas", models.stats_report(df, terms)
    if command == "corr":
        return "text", "Correlação", models.corr_report(df, terms)
    if command in ("plot", "scat"):
        if command == "scat" and len(terms) != 2:
            raise ValueError("Use: scat x y")
        if not terms:
            raise ValueError("Use: plot x [y ...]")
        series = [evaluate(t, df).rename(t) for t in terms]
        return command, ("Dispersão" if command == "scat" else "Gráfico"), series
    raise ValueError(f"Comando desconhecido: {command}. Digite help.")
