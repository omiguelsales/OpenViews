"""MQO, testes de diagnóstico, ADF e estatísticas."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan, het_white
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller

from .expr import evaluate

LINE = "=" * 72
THIN = "-" * 72


def _sample(columns):
    data = pd.concat(columns, axis=1)
    mask = data.notna().all(axis=1).to_numpy()
    if not mask.any():
        raise ValueError("Não há observações completas para essas séries.")
    pos = np.flatnonzero(mask)
    if pos[-1] - pos[0] + 1 != len(pos) and isinstance(data.index, pd.DatetimeIndex):
        gaps = True
    else:
        gaps = False
    return data[mask], gaps


def ols(df, terms):
    if len(terms) < 2:
        raise ValueError("Use: ls y c x1 x2 ...")
    dep, regs = terms[0], terms[1:]
    columns = [evaluate(dep, df).rename("__y")]
    for i, term in enumerate(regs):
        series = pd.Series(1.0, index=df.index) if term.lower() == "c" else evaluate(term, df)
        columns.append(series.rename(f"__x{i}"))
    data, gaps = _sample(columns)
    y = data["__y"].to_numpy()
    X = data.drop(columns="__y").to_numpy()
    n, k = X.shape
    if n <= k:
        raise ValueError("Há poucas observações para o número de regressores.")
    if np.linalg.matrix_rank(X) < k:
        raise ValueError("Matriz singular: há regressores perfeitamente colineares.")
    res = sm.OLS(y, X, hasconst="c" in [t.lower() for t in regs]).fit()
    return res, dep, regs, data, gaps


def ols_report(df, terms):
    res, dep, regs, data, gaps = ols(df, terms)
    n, k = int(res.nobs), len(regs)
    resid = res.resid
    rows = [LINE, f"Variável dependente: {dep}", "Método: Mínimos Quadrados Ordinários",
            f"Amostra: {_label(data.index[0])} a {_label(data.index[-1])}    Observações: {n}"]
    if gaps:
        rows.append("Aviso: há buracos na amostra; testes de autocorrelação exigem cautela.")
    rows += [LINE, f"{'Variável':<22}{'Coef.':>13}{'Erro padrão':>13}{'Estat. t':>11}{'Prob.':>11}", THIN]
    for name, b, se, t, p in zip(regs, res.params, res.bse, res.tvalues, res.pvalues):
        rows.append(f"{name[:21]:<22}{b:>13.6g}{se:>13.6g}{t:>11.4f}{p:>11.4f}")
    has_const = any(t.lower() == "c" for t in regs)
    # critérios divididos por n, na mesma convenção do EViews
    aic = (-2 * res.llf + 2 * k) / n
    sic = (-2 * res.llf + k * np.log(n)) / n
    hq = (-2 * res.llf + 2 * k * np.log(np.log(n))) / n
    stats = [("R²", res.rsquared), ("R² ajustado", res.rsquared_adj),
             ("E.P. da regressão", np.sqrt(res.ssr / res.df_resid)),
             ("Soma dos quadrados dos resíduos", res.ssr), ("Log-verossimilhança", res.llf),
             ("Akaike", aic), ("Schwarz", sic), ("Hannan-Quinn", hq),
             ("Durbin-Watson", durbin_watson(resid))]
    if has_const and k > 1:
        stats += [("Estatística F", res.fvalue), ("Prob. (F)", res.f_pvalue)]
    else:
        rows.append("Obs.: sem constante ou só com constante, o F não é informado.")
    rows.append(THIN)
    rows += [f"{label:<40}{value:>14.6g}" for label, value in stats]

    rows += [LINE, "Diagnóstico dos resíduos", THIN, f"{'Teste':<40}{'Estatística':>14}{'Prob.':>11}"]

    def add(label, func):
        try:
            stat, p = func()
            rows.append(f"{label:<40}{stat:>14.4f}{p:>11.4f}")
        except Exception:
            rows.append(f"{label:<40}{'não calculado':>25}")

    add("Jarque-Bera (normalidade)", lambda: jarque_bera(resid)[:2])
    if has_const and k > 1:
        add("Breusch-Pagan-Koenker (heteroced.)", lambda: het_breuschpagan(resid, res.model.exog)[:2])
        add("White (heteroced.)", lambda: het_white(resid, res.model.exog)[:2])
    for lags in (1, 2):
        add(f"Breusch-Godfrey LM, {lags} defasagem(ns)",
            lambda lags=lags: acorr_breusch_godfrey(res, nlags=lags)[:2])
    rows.append(LINE)
    return "\n".join(rows), res


def _label(x):
    return x.strftime("%d/%m/%Y") if isinstance(x, pd.Timestamp) else str(x + 1)


def adf_report(df, term, trend="c"):
    names = {"n": "sem constante", "c": "constante", "ct": "constante e tendência"}
    if trend not in names:
        raise ValueError("Opção do ADF: n, c ou ct.")
    data, gaps = _sample([evaluate(term, df).rename("y")])
    if gaps:
        raise ValueError("A série tem valores faltando no meio; o ADF precisa de amostra contínua.")
    if len(data) < 12 or data["y"].nunique() < 2:
        raise ValueError("O ADF precisa de pelo menos 12 observações e de uma série não constante.")
    stat, p, lags, nobs, crit = adfuller(data["y"], regression=trend, autolag="BIC")[:5]
    rows = [LINE, f"Teste de Dickey-Fuller Aumentado: {term}",
            "H0: a série tem raiz unitária", f"Determinísticos: {names[trend]}",
            f"Defasagens (critério de Schwarz): {lags}    Observações: {nobs}", THIN,
            f"{'Estatística ADF':<30}{stat:>12.4f}", f"{'p-valor (MacKinnon)':<30}{p:>12.4f}"]
    rows += [f"{'Valor crítico ' + level:<30}{value:>12.4f}" for level, value in crit.items()]
    rows += [THIN, "Rejeita H0 a 5%." if p < 0.05 else "Não rejeita H0 a 5%.", LINE]
    return "\n".join(rows)


def stats_report(df, terms):
    terms = terms or list(df.columns)
    out = [LINE, "Estatísticas descritivas", LINE]
    for term in terms:
        s = evaluate(term, df).dropna()
        if s.empty:
            out.append(f"{term}: sem observações")
            continue
        items = [("Observações", len(s)), ("Média", s.mean()), ("Mediana", s.median()),
                 ("Máximo", s.max()), ("Mínimo", s.min()), ("Desvio padrão", s.std()),
                 ("Assimetria", ((s - s.mean()) ** 3).mean() / s.std(ddof=0) ** 3 if s.std() else np.nan),
                 ("Curtose", ((s - s.mean()) ** 4).mean() / s.std(ddof=0) ** 4 if s.std() else np.nan)]
        out += [term, THIN] + [f"  {a:<28}{b:>16.6g}" for a, b in items] + [""]
    return "\n".join(out)


def corr_report(df, terms):
    terms = terms or list(df.columns)
    if len(terms) < 2:
        raise ValueError("Escolha pelo menos duas séries.")
    data, _ = _sample([evaluate(t, df).rename(t) for t in terms])
    return f"{LINE}\nCorrelações ({len(data)} observações)\n{LINE}\n{data.corr().round(4).to_string()}"
