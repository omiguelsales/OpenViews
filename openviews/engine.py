"""Interpreta os comandos digitados. Não depende da interface."""
import re

from . import models
from .expr import evaluate, split_terms

HELP = """Comandos do OpenViews

  ls y c x1 x2          regressão por MQO (c = constante)
    opções: --white (erros robustos HC1) ou --nw (Newey-West/HAC)
  genr z = log(x)       cria uma série
  adf x [n|c|ct]        teste de raiz unitária
  coint y x1 [x2 ...]   teste de cointegração (Engle-Granger)
  arima y p d q [h]     modelo ARIMA(p,d,q) com previsão de h passos
  stats x y             estatísticas descritivas
  corr x y z            matriz de correlação
  plot x y              gráfico de linha
  scat x y              dispersão (x no eixo horizontal)
  help                  esta ajuda

Nas expressões: + - * / ^, log( ), exp( ), sqrt( ), abs( ), d( ), dlog( ), x(-1)
Exemplo: arima ipca 1 0 1 12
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
        cov = "ols"
        cleaned = []
        for t in terms:
            low = t.lower()
            if low == "--white":
                cov = "white"
            elif low in ("--nw", "--hac"):
                cov = "nw"
            else:
                cleaned.append(t)
        text, _ = models.ols_report(df, cleaned, cov=cov)
        suffix = {"ols": "", "white": " (White)", "nw": " (NW)"}[cov]
        return "text", "MQO " + (cleaned[0] if cleaned else "") + suffix, text
    if command == "adf":
        if not 1 <= len(terms) <= 2:
            raise ValueError("Use: adf x [n|c|ct]")
        return "text", "ADF " + terms[0], models.adf_report(df, *terms)
    if command == "coint":
        trend = "c"
        if terms and terms[-1].lower() in ("c", "ct"):
            trend = terms.pop().lower()
        if len(terms) < 2:
            raise ValueError("Use: coint y x1 [x2 ...] [c|ct]")
        return "text", "Coint " + terms[0], models.coint_report(df, terms, trend)
    if command == "arima":
        if not 4 <= len(terms) <= 5:
            raise ValueError("Use: arima y p d q [horizonte]")
        try:
            p, d, q = int(terms[1]), int(terms[2]), int(terms[3])
            h = int(terms[4]) if len(terms) == 5 else 12
        except ValueError:
            raise ValueError("Os parâmetros p, d, q e horizonte devem ser números inteiros.")
        text, _ = models.arima_report(df, terms[0], p, d, q, horizon=h)
        return "text", f"ARIMA({p},{d},{q}) {terms[0]}", text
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
