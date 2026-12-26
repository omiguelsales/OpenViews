"""MQO, testes de diagnóstico, ADF, cointegração, ARIMA e estatísticas."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (acorr_breusch_godfrey, acorr_ljungbox,
                                          het_breuschpagan, het_white)
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, coint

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


def ols(df, terms, cov="ols"):
    if len(terms) < 2:
        raise ValueError("Use: ls y c x1 x2 ... [--white|--nw]")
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
    model = sm.OLS(y, X, hasconst="c" in [t.lower() for t in regs])
    if cov == "white":
        res = model.fit(cov_type="HC1")
    elif cov == "nw":
        maxlags = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))
        res = model.fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    else:
        res = model.fit()
    return res, dep, regs, data, gaps


def ols_report(df, terms, cov="ols"):
    res, dep, regs, data, gaps = ols(df, terms, cov=cov)
    n, k = int(res.nobs), len(regs)
    resid = res.resid
    cov_labels = {
        "ols": "Padrão (homocedásticos)",
        "white": "Robustos de White (HC1)",
        "nw": f"Newey-West (HAC, {max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))} defasagens)",
    }
    rows = [LINE, f"Variável dependente: {dep}", "Método: Mínimos Quadrados Ordinários",
            f"Erros padrão: {cov_labels.get(cov, cov_labels['ols'])}",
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
        fval = float(res.fvalue) if np.ndim(res.fvalue) == 0 else float(res.fvalue[0][0])
        fpval = float(res.f_pvalue)
        stats += [("Estatística F", fval), ("Prob. (F)", fpval)]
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


def coint_report(df, terms, trend="c"):
    names = {"c": "constante", "ct": "constante e tendência"}
    if trend not in names:
        raise ValueError("Opção do teste de cointegração: c ou ct.")
    if len(terms) < 2:
        raise ValueError("Use: coint y x1 [x2 ...] [c|ct]")
    columns = [evaluate(t, df).rename(f"__v{i}") for i, t in enumerate(terms)]
    data, gaps = _sample(columns)
    if gaps:
        raise ValueError("Há valores faltando no meio da amostra; o teste precisa de amostra contínua.")
    if len(data) < 15:
        raise ValueError("O teste de Engle-Granger precisa de pelo menos 15 observações completas.")
    y = data["__v0"].to_numpy()
    X = data.drop(columns="__v0").to_numpy()
    stat, p, crit = coint(y, X, trend=trend, autolag="bic")
    rows = [
        LINE,
        "Teste de Cointegração de Engle-Granger",
        f"Variável dependente: {terms[0]}    Demais séries: {', '.join(terms[1:])}",
        "H0: as séries não são cointegradas (raiz unitária nos resíduos)",
        f"Determinísticos: {names[trend]}    Observações: {len(data)}",
        THIN,
        f"{'Estatística t':<30}{stat:>12.4f}",
        f"{'p-valor (MacKinnon)':<30}{p:>12.4f}",
    ]
    for level, value in zip(("1%", "5%", "10%"), crit):
        rows.append(f"{'Valor crítico ' + level:<30}{value:>12.4f}")
    rows += [THIN, "Rejeita H0 a 5% (há evidência de cointegração)." if p < 0.05
             else "Não rejeita H0 a 5% (sem evidência de cointegração).", LINE]
    return "\n".join(rows)


def arima_report(df, term, p=1, d=0, q=0, horizon=12):
    if min(p, d, q) < 0 or horizon < 1:
        raise ValueError("Use inteiros não negativos para p, d, q e horizonte >= 1.")
    data, gaps = _sample([evaluate(term, df).rename("y")])
    if gaps:
        raise ValueError("A série tem valores faltando no meio; o ARIMA precisa de amostra contínua.")
    y = data["y"].to_numpy()
    n = len(y)
    if n < max(15, p + d + q + 5):
        raise ValueError("Há poucas observações para estimar esse modelo ARIMA.")
    trend = "c" if d == 0 else "n"
    res = ARIMA(y, order=(p, d, q), trend=trend).fit()
    k = len(res.params)
    aic = (-2 * res.llf + 2 * k) / n
    sic = (-2 * res.llf + k * np.log(n)) / n
    hq = (-2 * res.llf + 2 * k * np.log(np.log(n))) / n
    rows = [
        LINE,
        f"Modelo ARIMA({p},{d},{q}): {term}",
        f"Amostra: {_label(data.index[0])} a {_label(data.index[-1])}    Observações: {n}",
        LINE,
        f"{'Parâmetro':<22}{'Coef.':>13}{'Erro padrão':>13}{'Estat. z':>11}{'Prob.':>11}",
        THIN,
    ]
    for name, b, se, z, pv in zip(res.param_names, res.params, res.bse, res.tvalues, res.pvalues):
        rows.append(f"{name[:21]:<22}{b:>13.6g}{se:>13.6g}{z:>11.4f}{pv:>11.4f}")
    rows += [
        THIN,
        f"{'Log-verossimilhança':<40}{res.llf:>14.6g}",
        f"{'Akaike':<40}{aic:>14.6g}",
        f"{'Schwarz':<40}{sic:>14.6g}",
        f"{'Hannan-Quinn':<40}{hq:>14.6g}",
        LINE,
        "Diagnóstico dos resíduos (Ljung-Box)",
        THIN,
        f"{'Defasagens':<40}{'Estatística':>14}{'Prob.':>11}",
    ]
    for lag in (6, 12):
        if lag < len(res.resid):
            lb = acorr_ljungbox(res.resid, lags=[lag], return_df=True)
            rows.append(f"{f'Ljung-Box Q({lag})':<40}{lb['lb_stat'].iloc[0]:>14.4f}{lb['lb_pvalue'].iloc[0]:>11.4f}")

    fc = res.get_forecast(steps=horizon)
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.05)
    rows += [
        LINE,
        f"Previsão ({horizon} passos à frente, IC 95%)",
        THIN,
        f"{'Passo':<12}{'Previsão':>16}{'Lim. Inf. 95%':>18}{'Lim. Sup. 95%':>18}",
    ]
    for i in range(horizon):
        rows.append(f"{f't+{i + 1}':<12}{mean[i]:>16.6g}{ci[i, 0]:>18.6g}{ci[i, 1]:>18.6g}")
    rows.append(LINE)
    return "\n".join(rows), res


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
