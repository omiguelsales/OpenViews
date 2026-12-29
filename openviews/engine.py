"""Motor de comandos e estimação econométrica."""
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, coint, grangercausalitytests, pacf

from .equation import EquationResult
from .expr import evaluate, split_terms
from .panel import compute_hausman, describe_panel, fit_panel

_VALID_NAME = re.compile(r"^[A-Za-z_]\w*$")
_RESERVED_NAMES = {"c", "log", "exp", "sqrt", "abs", "d", "dlog"}

HELP_TEXT = """Comandos disponíveis:

  stats y1 y2 ...               Estatísticas descritivas
  corr y1 y2 ...                Matriz de correlação
  plot y1 y2 ...                Gráfico de linha
  scat x y                      Gráfico de dispersão (2 séries)
  genr nova = expressao         Cria/atualiza uma série (ex.: genr d_ipca = d(ipca))
  ls y [c] x1 x2 [--white|--nw] Mínimos Quadrados Ordinários (HC1 ou Newey-West)
  bg [lags]                     Teste Breusch-Godfrey (LM) na última equação
  bp                            Teste Breusch-Pagan na última equação
  white                         Teste de White na última equação
  arch [lags]                   Teste ARCH-LM na última equação
  jb                            Teste Jarque-Bera (normalidade) na última equação
  vif                           Fator de Inflação da Variância na última equação
  reset [power]                 Teste RESET de Ramsey na última equação
  chow [obs]                    Teste de quebra estrutural de Chow
  cusum                         Teste CUSUM (bandas de 5%)
  cusumsq                       Teste CUSUMSQ (bandas de 5%)
  forecast [static|dynamic]     Avaliação de previsão da última equação
  wald var = valor              Teste de Wald linear na última equação
  panelset id tempo             Define a estrutura de painel (unidade e tempo)
  panel y [c] x1 x2 [--met] [--se]
                                Estima painel:
                                  métodos: --pooled, --fe, --fe_time, --fe_both, --re, --fd
                                  erros:   --unadjusted, --robust, --cluster_entity,
                                           --cluster_time, --cluster_both
                                  (obs.: --fd não aceita constante 'c')
  hausman                       Executa o Teste de Hausman no último modelo de painel
  adf y [n|c|ct] [bic|aic]      Teste ADF (padrão: c, critério Schwarz/bic)
  coint y x1 x2 ... [c|ct]      Teste de cointegração de Engle-Granger
  arima y p d q [h]             Estima ARIMA(p,d,q) e gera previsão h passos (IC 95%)
  correl y [lags]               Correlograma ACF/PACF + tabela Ljung-Box
  var y1 y2 ... [lags]          Estima VAR (sem lags = seleção automática pelo AIC)
  irf y1 y2 ... [lags] [h]      Função Impulso-Resposta do VAR (tabela + gráfico)
  fevd y1 y2 ... [lags] [h]     Decomposição da Variância do Erro de Previsão (VAR)
  granger y x [maxlag]          Teste de Causalidade de Granger (x causa y?)
  help                          Mostra esta ajuda
"""


def _require_df(df):
    if df is None or df.empty:
        raise ValueError("Nenhuma base carregada. Abra um arquivo ou importe uma série.")


def _eval_frame(df, terms):
    """Avalia cada termo com expr.evaluate e monta um DataFrame mantendo o índice."""
    cols = {}
    for t in terms:
        s = evaluate(t, df)
        cols[t] = s.rename(t)
    return pd.DataFrame(cols, index=df.index)


def _contiguous(series, nome):
    """Remove NaN apenas no início e no fim; erro se houver buraco no meio."""
    if series.isna().all():
        raise ValueError(f"A série '{nome}' não tem observações válidas.")
    first = series.first_valid_index()
    last = series.last_valid_index()
    trimmed = series.loc[first:last]
    if trimmed.isna().any():
        raise ValueError(
            f"A série '{nome}' tem valores faltando no meio da amostra. "
            "Este teste exige amostra contínua."
        )
    return trimmed


def _contiguous_frame(df, names):
    """Avalia várias séries e exige amostra contínua conjunta após remover bordas."""
    frame = _eval_frame(df, names)
    valid = frame.notna().all(axis=1)
    if not valid.any():
        raise ValueError("Não há observações completas para essas séries.")
    first = valid[valid].index[0]
    last = valid[valid].index[-1]
    trimmed = frame.loc[first:last]
    if trimmed.isna().any().any():
        for col in trimmed.columns:
            if trimmed[col].isna().any():
                raise ValueError(
                    f"A série '{col}' tem valores faltando no meio da amostra. "
                    "Este teste exige amostra contínua."
                )
    return trimmed


def _has_gaps(mask):
    pos = np.flatnonzero(mask)
    if len(pos) == 0:
        return False
    return (pos[-1] - pos[0] + 1) != len(pos)


def _fit_var_helper(df, names, lags=None):
    if len(names) < 2:
        raise ValueError("O modelo VAR precisa de pelo menos 2 séries.")
    sub = _contiguous_frame(df, names)
    if len(sub) < len(names) * 3 + 5:
        raise ValueError("Poucas observações válidas para estimar o VAR.")
    model = VAR(sub)
    maxlags = min(8, max(1, (len(sub) - len(names) - 2) // (len(names) + 1)))
    order = model.select_order(maxlags=maxlags)
    if lags is None:
        lags = int(order.aic) if order.aic >= 1 else 1
    elif lags < 1:
        raise ValueError("O número de defasagens precisa ser pelo menos 1.")
    elif lags > maxlags:
        raise ValueError(f"Com {len(sub)} observações, use no máximo {maxlags} defasagens.")
    res = model.fit(lags)
    return res, order, maxlags, lags


def _stats(df, args):
    names = args or list(df.columns)
    sub = _eval_frame(df, names)
    desc = sub.describe().T
    desc["missing"] = sub.isna().sum()
    return "text", "Estatísticas", desc.to_string(float_format=lambda v: f"{v:.4f}")


def _corr(df, args):
    names = args or list(df.columns)
    if len(names) < 2:
        raise ValueError("Informe pelo menos 2 séries para calcular a correlação.")
    mat = _eval_frame(df, names).corr()
    return "text", "Correlação", mat.to_string(float_format=lambda v: f"{v:.4f}")


def _plot(df, args):
    if not args:
        raise ValueError("Uso: plot y1 [y2 ...]")
    series_list = [evaluate(n, df).rename(n) for n in args]
    title = "Gráfico" if len(args) == 1 else f"Gráfico ({len(args)})"
    return "line", title, series_list


def _scat(df, args):
    if len(args) != 2:
        raise ValueError("Uso: scat x y")
    sub = _eval_frame(df, args).dropna()
    return "scat", f"Dispersão {args[0]} x {args[1]}", (sub[args[0]], sub[args[1]])


def _genr(df, expr_str):
    if "=" not in expr_str:
        raise ValueError("Uso: genr nova_serie = expressao")
    left, right = expr_str.split("=", 1)
    name = left.strip().lower()
    formula = right.strip()
    if not name:
        raise ValueError("Informe o nome da nova série antes de '='.")
    if not _VALID_NAME.match(name):
        raise ValueError(f"Nome de série inválido: '{name}'. Use apenas letras, números e _, começando por letra ou _.")
    if name in _RESERVED_NAMES:
        raise ValueError(f"O nome '{name}' é reservado e não pode ser usado como nome de série.")
    if not formula:
        raise ValueError("Informe a expressão após '='.")
    out = df.copy()
    out[name] = evaluate(formula, out)
    return "data", name, out


def fit_ols(df, args):
    """Faz o parse dos argumentos e estima MQO. Retorna (res, dep, regs, cov_type, has_gaps)."""
    cov_type = "nonrobust"
    clean_args = []
    for tok in args:
        low = tok.lower()
        if low == "--white":
            cov_type = "HC1"
        elif low in ("--nw", "--hac"):
            cov_type = "HAC"
        else:
            clean_args.append(tok)

    if len(clean_args) < 2:
        raise ValueError("Uso: ls y [c] x1 x2 ... [--white|--nw]")

    dep = clean_args[0]
    regs = clean_args[1:]
    has_const = False
    x_names = []
    for r in regs:
        if r.lower() in ("c", "const"):
            has_const = True
        else:
            x_names.append(r)

    if len(x_names) != len(set(x_names)):
        raise ValueError("Há regressores repetidos na equação.")

    y_arr = evaluate(dep, df).to_numpy(dtype=np.float64, copy=False)
    x_arrays = [evaluate(r, df).to_numpy(dtype=np.float64, copy=False) for r in x_names]

    mask = np.isfinite(y_arr)
    for arr in x_arrays:
        mask &= np.isfinite(arr)

    gaps = _has_gaps(mask)
    nobs = int(np.count_nonzero(mask))
    if nobs < len(x_names) + (2 if has_const else 1):
        raise ValueError("Poucas observações válidas para estimar o modelo.")

    y_clean = np.ascontiguousarray(y_arr[mask], dtype=np.float64)
    idx_clean = df.index[mask]

    cols = []
    col_names = []
    if has_const:
        cols.append(np.ones(nobs, dtype=np.float64))
        col_names.append("const")
    for r, arr in zip(x_names, x_arrays):
        cols.append(arr[mask])
        col_names.append(r)

    X_arr = np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)
    y_s = pd.Series(y_clean, index=idx_clean, name=dep, copy=False)
    X_df = pd.DataFrame(X_arr, index=idx_clean, columns=col_names, copy=False)

    model = sm.OLS(y_s, X_df)
    if cov_type == "HAC":
        maxlags = max(1, int(np.floor(4 * (nobs / 100) ** (2 / 9))))
        res = model.fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    else:
        res = model.fit(cov_type=cov_type)

    return res, dep, regs, cov_type, gaps


def _ols(df, args):
    res, dep, regs, cov_type, gaps = fit_ols(df, args)
    eq = EquationResult.from_statsmodels(res, dep, regs, cov_type, gaps)
    return "equation", eq.title(), eq


def _require_eq(last_eq):
    if last_eq is None:
        raise ValueError("Nenhuma equação estimada. Rode um comando 'ls' primeiro.")
    return last_eq


def _panelset(df, args):
    if len(args) != 2:
        raise ValueError("Uso: panelset id_coluna tempo_coluna")
    info = describe_panel(df, args[0], args[1])
    return "panel_spec", f"Painel {args[0]}/{args[1]}", info


def _panel_cmd(df, args, panel_spec=None):
    if not panel_spec:
        raise ValueError("Estrutura de painel não definida. Use 'panelset id tempo' primeiro.")

    method = "fe"
    cov_type = "unadjusted"
    clean_args = []
    method_flags = {
        "--pooled": "pooled",
        "--fe": "fe",
        "--fe_time": "fe_time",
        "--fe_both": "fe_both",
        "--twoway": "fe_both",
        "--re": "re",
        "--fd": "fd",
    }
    cov_flags = {
        "--unadjusted": "unadjusted",
        "--robust": "robust",
        "--white": "robust",
        "--cluster": "cluster_entity",
        "--cluster_entity": "cluster_entity",
        "--cluster_time": "cluster_time",
        "--cluster_both": "cluster_both",
    }
    for tok in args:
        low = tok.lower()
        if low in method_flags:
            method = method_flags[low]
        elif low in cov_flags:
            cov_type = cov_flags[low]
        else:
            clean_args.append(tok)

    if len(clean_args) < 2:
        raise ValueError(
            "Uso: panel y [c] x1 x2 ... [--pooled|--fe|--fe_time|--fe_both|--re|--fd] "
            "[--unadjusted|--robust|--cluster_entity|--cluster_time|--cluster_both]"
        )

    dep = clean_args[0]
    regs = clean_args[1:]
    res = fit_panel(
        df,
        panel_spec["id_col"],
        panel_spec["time_col"],
        dep,
        regs,
        method=method,
        cov_type=cov_type,
    )
    return "panel", res.title(), res


def _hausman_cmd(df, last_panel=None):
    if last_panel is None:
        raise ValueError("Nenhum modelo de painel estimado. Rode um comando 'panel' primeiro.")
    regs = list(last_panel.reg_names)
    res = compute_hausman(df, last_panel.id_col, last_panel.time_col, last_panel.dep_name, regs)
    return "text", "Hausman", res["text"]


def _adf(df, args):
    if not args:
        raise ValueError("Uso: adf serie [n|c|ct] [bic|aic]")
    name = args[0]
    reg = args[1].lower() if len(args) > 1 else "c"
    if reg not in ("n", "c", "ct"):
        raise ValueError("Especificação inválida para ADF. Use: n, c ou ct.")
    crit_arg = args[2].lower() if len(args) > 2 else "bic"
    if crit_arg not in ("bic", "aic"):
        raise ValueError("Critério inválido para ADF. Use: bic (Schwarz) ou aic.")
    autolag = "BIC" if crit_arg == "bic" else "AIC"
    crit_label = "Schwarz" if crit_arg == "bic" else "AIC"

    series = _contiguous(evaluate(name, df), name)
    if len(series) < 10:
        raise ValueError("Poucas observações válidas para o teste ADF.")
    stat, pvalue, usedlag, nobs, crit, _ = adfuller(
        series, regression=reg, autolag=autolag, result_object=False
    )
    lines = [
        f"Teste ADF — {name} (regressão: {reg}, critério: {crit_label})",
        "-" * 52,
        f"Estatística t:      {stat:.4f}",
        f"p-valor:            {pvalue:.4f}",
        f"Defasagens ({crit_label}): {usedlag}",
        f"Observações:        {nobs}",
        "",
        "Valores críticos:",
    ]
    for k, v in crit.items():
        lines.append(f"  {k:>4}: {v:.4f}")
    return "text", f"ADF {name}", "\n".join(lines)


def _coint(df, args):
    if len(args) < 2:
        raise ValueError("Uso: coint y x1 [x2 ...] [c|ct]")
    trend = "c"
    if args[-1].lower() in ("c", "ct"):
        trend = args[-1].lower()
        names = args[:-1]
    else:
        names = args
    if len(names) < 2:
        raise ValueError("Informe pelo menos 2 séries para o teste de cointegração.")
    sub = _contiguous_frame(df, names)
    if len(sub) < 15:
        raise ValueError("Poucas observações válidas para cointegração.")
    stat, pvalue, crit = coint(sub.iloc[:, 0], sub.iloc[:, 1:], trend=trend)
    lines = [
        f"Teste de Cointegração Engle-Granger (trend: {trend})",
        f"Variáveis: {', '.join(names)}",
        "-" * 50,
        f"Estatística t:      {stat:.4f}",
        f"p-valor:            {pvalue:.4f}",
        "",
        "Valores críticos:",
        f"   1%: {crit[0]:.4f}",
        f"   5%: {crit[1]:.4f}",
        f"  10%: {crit[2]:.4f}",
    ]
    return "text", f"Coint {names[0]}", "\n".join(lines)


def _arima(df, args):
    if len(args) < 4:
        raise ValueError("Uso: arima serie p d q [passos]")
    name = args[0]
    try:
        p, d, q = int(args[1]), int(args[2]), int(args[3])
        steps = int(args[4]) if len(args) > 4 else 12
    except ValueError:
        raise ValueError("p, d, q e passos precisam ser números inteiros.")
    if steps < 1:
        raise ValueError("O número de passos de previsão deve ser >= 1.")

    series = _contiguous(evaluate(name, df), name)
    if len(series) < max(p, d, q) + 10:
        raise ValueError("Poucas observações válidas para estimar o ARIMA.")

    model = ARIMA(series, order=(p, d, q))
    res = model.fit()
    fc = res.get_forecast(steps=steps)
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.05)
    lower, upper = ci.iloc[:, 0], ci.iloc[:, 1]

    if isinstance(series.index, pd.DatetimeIndex):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            freq = pd.infer_freq(series.index)
        if freq:
            future_idx = pd.date_range(series.index[-1], periods=steps + 1, freq=freq)[1:]
            mean.index = lower.index = upper.index = future_idx
    else:
        future_idx = pd.RangeIndex(start=series.index[-1] + 1, stop=series.index[-1] + 1 + steps)
        mean.index = lower.index = upper.index = future_idx

    fc_table = pd.DataFrame({
        "Previsão": mean,
        "IC 95% Inf": lower,
        "IC 95% Sup": upper,
    })
    text = (
        f"{res.summary().as_text()}\n\n"
        f"Previsão ({steps} passos — IC 95%)\n"
        f"{'-' * 48}\n"
        f"{fc_table.to_string(float_format=lambda v: f'{v:.4f}')}"
    )
    plot_data = {
        "name": name,
        "order": (p, d, q),
        "hist": series,
        "mean": mean,
        "lower": lower,
        "upper": upper,
    }
    return "forecast", f"ARIMA({p},{d},{q}) {name}", (text, plot_data)


def _correl(df, args):
    if not args:
        raise ValueError("Uso: correl serie [defasagens]")
    name = args[0]
    nlags = int(args[1]) if len(args) > 1 else 20
    if nlags < 1:
        raise ValueError("O número de defasagens precisa ser >= 1.")

    series = _contiguous(evaluate(name, df), name)
    nlags = min(nlags, max(1, len(series) // 2 - 1))
    acf_vals = acf(series, nlags=nlags, fft=False)[1:]
    pacf_vals = pacf(series, nlags=nlags, method="ywm")[1:]
    lb = acorr_ljungbox(series, lags=nlags, return_df=True)
    ci = 1.96 / np.sqrt(len(series))

    lines = [
        f"Correlograma — {name} ({len(series)} obs.)",
        f"Banda de confiança 95%: ±{ci:.4f}",
        "",
        f"{'Lag':>4} {'ACF':>10} {'PACF':>10} {'Q-Stat':>12} {'Prob':>10}",
        "-" * 50,
    ]
    for i in range(nlags):
        lines.append(
            f"{i + 1:>4} {acf_vals[i]:>10.4f} {pacf_vals[i]:>10.4f} "
            f"{lb['lb_stat'].iloc[i]:>12.4f} {lb['lb_pvalue'].iloc[i]:>10.4f}"
        )

    plot_data = {
        "name": name,
        "lags": np.arange(1, nlags + 1),
        "acf": acf_vals,
        "pacf": pacf_vals,
        "ci": ci,
    }
    return "correl", f"Correlograma {name}", ("\n".join(lines), plot_data)


def _var(df, args):
    if len(args) < 2:
        raise ValueError("Uso: var y1 y2 [y3 ...] [defasagens]")

    lags = None
    if args[-1].isdigit():
        lags = int(args[-1])
        names = args[:-1]
    else:
        names = args

    res, order, maxlags, lags = _fit_var_helper(df, names, lags)

    lines = [
        f"Vector Autoregression Estimates (VAR({lags}))",
        f"Observações incluídas: {res.nobs}",
        "",
        "VAR Lag Order Selection Criteria",
        f"{'Lag':>4} {'AIC':>12} {'BIC/SC':>12} {'HQIC':>12} {'FPE':>12}",
        "-" * 56,
    ]
    for lag in range(maxlags + 1):
        aic_v = order.ics["aic"][lag]
        bic_v = order.ics["bic"][lag]
        hq_v = order.ics["hqic"][lag]
        fpe_v = order.ics["fpe"][lag]
        aic_s = f"{aic_v:.4f}{'*' if lag == order.aic else ' '}"
        bic_s = f"{bic_v:.4f}{'*' if lag == order.bic else ' '}"
        hq_s = f"{hq_v:.4f}{'*' if lag == order.hqic else ' '}"
        fpe_s = f"{fpe_v:.4e}{'*' if lag == order.fpe else ' '}"
        lines.append(f"{lag:>4} {aic_s:>12} {bic_s:>12} {hq_s:>12} {fpe_s:>12}")

    lines.append("")
    lines.append(f"* indica o menor valor pelo critério. Estimado com {lags} defasagem(ns).")
    lines.append("")

    col_w = max(14, max(len(n) for n in names) + 2)
    header = f"{'':<18}" + "".join(f"{n:>{col_w}}" for n in names)
    lines.append(header)
    lines.append("-" * len(header))

    params = res.params
    bse = res.stderr
    tvals = res.tvalues

    for row in params.index:
        lines.append(f"{row:<18}" + "".join(f"{params.loc[row, n]:>{col_w}.6f}" for n in names))
        lines.append(f"{'':<18}" + "".join(f"{f'({bse.loc[row, n]:.5f})':>{col_w}}" for n in names))
        lines.append(f"{'':<18}" + "".join(f"{f'[{tvals.loc[row, n]:.3f}]':>{col_w}}" for n in names))
        lines.append("")

    lines.append("-" * len(header))
    y_actual = res.endog[lags:]
    resid = res.resid.values
    nobs = res.nobs
    k_eq = params.shape[0]
    r2_list, adj_r2_list, ssr_list, se_list, f_list = [], [], [], [], []
    for j in range(len(names)):
        yj = y_actual[:, j]
        ej = resid[:, j]
        ssr = float(np.sum(ej ** 2))
        tss = float(np.sum((yj - np.mean(yj)) ** 2))
        r2 = 1.0 - (ssr / tss) if tss > 0 else np.nan
        df_resid = nobs - k_eq
        adj_r2 = 1.0 - (1.0 - r2) * (nobs - 1) / df_resid if df_resid > 0 else np.nan
        se_eq = np.sqrt(ssr / df_resid) if df_resid > 0 else np.nan
        df_model = k_eq - 1
        f_stat = ((tss - ssr) / df_model) / (ssr / df_resid) if (df_model > 0 and df_resid > 0 and ssr > 0) else np.nan
        r2_list.append(r2)
        adj_r2_list.append(adj_r2)
        ssr_list.append(ssr)
        se_list.append(se_eq)
        f_list.append(f_stat)

    lines.append(f"{'R-squared':<18}" + "".join(f"{v:>{col_w}.6f}" for v in r2_list))
    lines.append(f"{'Adj. R-squared':<18}" + "".join(f"{v:>{col_w}.6f}" for v in adj_r2_list))
    lines.append(f"{'Sum sq. resids':<18}" + "".join(f"{v:>{col_w}.4f}" for v in ssr_list))
    lines.append(f"{'S.E. equation':<18}" + "".join(f"{v:>{col_w}.6f}" for v in se_list))
    lines.append(f"{'F-statistic':<18}" + "".join(f"{v:>{col_w}.4f}" for v in f_list))
    lines.append("-" * len(header))
    lines.append(f"Log Likelihood: {res.llf:.4f}")
    lines.append(f"AIC:            {res.aic:.6f}")
    lines.append(f"BIC/SC:         {res.bic:.6f}")
    lines.append(f"HQIC:           {res.hqic:.6f}")
    lines.append(f"FPE:            {res.fpe:.6e}")

    return "text", f"VAR({lags})", "\n".join(lines)


def _parse_var_nums(args):
    """Separa nomes das séries e até 2 inteiros finais (lags, periodos)."""
    nums = []
    idx = len(args)
    while idx > 0 and args[idx - 1].isdigit():
        nums.append(int(args[idx - 1]))
        idx -= 1
    nums.reverse()
    names = args[:idx]
    if len(nums) == 0:
        lags, periods = None, 10
    elif len(nums) == 1:
        lags, periods = nums[0], 10
    else:
        lags, periods = nums[-2], nums[-1]
    return names, lags, periods


def _irf(df, args):
    if len(args) < 2:
        raise ValueError("Uso: irf y1 y2 [y3 ...] [lags] [periodos]")
    names, lags, periods = _parse_var_nums(args)
    if periods < 1:
        raise ValueError("O número de períodos da IRF precisa ser >= 1.")

    res, _, _, lags = _fit_var_helper(df, names, lags)
    irf_res = res.irf(periods)
    vals = irf_res.irfs
    lower, upper = irf_res.errband_mc(orth=False, repl=200, signif=0.05)

    lines = [
        f"Função Impulso-Resposta (IRF) — VAR({lags})",
        f"Horizonte: {periods} períodos (banda de confiança 95%)",
        "",
    ]
    for j, shock in enumerate(names):
        lines.append(f"Resposta a um choque em: {shock}")
        header = f"{'Per.':>4}" + "".join(f"{resp:>14}" for resp in names)
        lines.append(header)
        lines.append("-" * len(header))
        for h in range(periods + 1):
            row = f"{h:>4}" + "".join(f"{vals[h, i, j]:>14.6f}" for i in range(len(names)))
            lines.append(row)
        lines.append("")

    plot_data = {
        "names": names,
        "periods": np.arange(periods + 1),
        "irfs": vals,
        "lower": lower,
        "upper": upper,
        "lags": lags,
    }
    return "irf", f"IRF VAR({lags})", ("\n".join(lines), plot_data)


def _fevd(df, args):
    if len(args) < 2:
        raise ValueError("Uso: fevd y1 y2 [y3 ...] [lags] [periodos]")
    names, lags, periods = _parse_var_nums(args)
    if periods < 1:
        raise ValueError("O número de períodos da FEVD precisa ser >= 1.")

    res, _, _, lags = _fit_var_helper(df, names, lags)
    fevd_res = res.fevd(periods)
    decomp = fevd_res.decomp

    lines = [
        f"Decomposição da Variância do Erro de Previsão (FEVD) — VAR({lags})",
        f"Horizonte: {periods} períodos (em %)",
        "",
    ]
    for i, target in enumerate(names):
        lines.append(f"Variância de: {target}")
        header = f"{'Per.':>4}" + "".join(f"{src:>12}" for src in names)
        lines.append(header)
        lines.append("-" * len(header))
        for h in range(periods):
            row = f"{h + 1:>4}" + "".join(f"{decomp[i, h, j] * 100:>11.2f}%" for j in range(len(names)))
            lines.append(row)
        lines.append("")

    return "text", f"FEVD VAR({lags})", "\n".join(lines)


def _granger(df, args):
    if len(args) < 2:
        raise ValueError("Uso: granger y x [maxlag]")
    y_name, x_name = args[0], args[1]
    maxlag = int(args[2]) if len(args) > 2 else 4
    if maxlag < 1:
        raise ValueError("maxlag precisa ser >= 1.")

    sub = _contiguous_frame(df, [y_name, x_name])
    if len(sub) < maxlag * 3 + 5:
        raise ValueError("Poucas observações válidas para o teste de Granger.")

    result = grangercausalitytests(sub[[y_name, x_name]], maxlag=maxlag)
    lines = [
        "Teste de Causalidade de Granger",
        f"H0: {x_name} NÃO Granger-causa {y_name}",
        "",
        f"{'Lag':>4} {'F-Stat':>12} {'p-valor':>12} {'Decisão (5%)':>16}",
        "-" * 48,
    ]
    for lag in range(1, maxlag + 1):
        f_stat, p_val, _, _ = result[lag][0]["ssr_ftest"]
        decision = "Rejeita H0" if p_val < 0.05 else "Não rejeita"
        lines.append(f"{lag:>4} {f_stat:>12.4f} {p_val:>12.4f} {decision:>16}")

    return "text", f"Granger {x_name}->{y_name}", "\n".join(lines)


def run(df, line, last_eq=None, panel_spec=None, last_panel=None):
    line = line.strip()
    if not line:
        raise ValueError("Digite um comando.")
    parts = split_terms(line)
    cmd = parts[0].lower()
    args = parts[1:]

    if cmd == "help":
        return "text", "Ajuda", HELP_TEXT

    if cmd in ("bg", "bp", "white", "arch", "jb", "vif", "reset", "chow", "cusum", "cusumsq", "forecast", "wald"):
        eq = _require_eq(last_eq)
        if cmd == "bg":
            lags = int(args[0]) if args else 2
            return "text", "Breusch-Godfrey", eq.breusch_godfrey(lags)["text"]
        if cmd == "bp":
            return "text", "Breusch-Pagan", eq.breusch_pagan()["text"]
        if cmd == "white":
            return "text", "White", eq.white_test()["text"]
        if cmd == "arch":
            lags = int(args[0]) if args else 1
            return "text", "ARCH-LM", eq.arch_lm(lags)["text"]
        if cmd == "jb":
            return "text", "Jarque-Bera", eq.jarque_bera()["text"]
        if cmd == "vif":
            return "text", "VIF", eq.vif()["text"]
        if cmd == "reset":
            power = int(args[0]) if args else 2
            return "text", "RESET", eq.reset_test(power)["text"]
        if cmd == "chow":
            bidx = int(args[0]) if args else None
            return "text", "Chow", eq.chow_test(bidx)["text"]
        if cmd == "cusum":
            return "text", "CUSUM", eq.cusum_test()["text"]
        if cmd == "cusumsq":
            return "text", "CUSUMSQ", eq.cusumsq_test()["text"]
        if cmd == "forecast":
            mode = args[0] if args else "static"
            return "text", f"Previsão ({mode})", eq.forecast(mode)["text"]
        if cmd == "wald":
            restriction = line[len(parts[0]):].strip()
            return "text", "Wald", eq.wald_test(restriction)["text"]

    _require_df(df)

    if cmd == "stats":
        return _stats(df, args)
    if cmd == "corr":
        return _corr(df, args)
    if cmd == "plot":
        return _plot(df, args)
    if cmd == "scat":
        return _scat(df, args)
    if cmd == "genr":
        return _genr(df, line[len(parts[0]):].strip())
    if cmd == "ls":
        return _ols(df, args)
    if cmd == "panelset":
        return _panelset(df, args)
    if cmd == "panel":
        return _panel_cmd(df, args, panel_spec=panel_spec)
    if cmd == "hausman":
        return _hausman_cmd(df, last_panel=last_panel)
    if cmd == "adf":
        return _adf(df, args)
    if cmd == "coint":
        return _coint(df, args)
    if cmd == "arima":
        return _arima(df, args)
    if cmd == "correl":
        return _correl(df, args)
    if cmd == "var":
        return _var(df, args)
    if cmd == "irf":
        return _irf(df, args)
    if cmd == "fevd":
        return _fevd(df, args)
    if cmd == "granger":
        return _granger(df, args)

    raise ValueError(f"Comando desconhecido: '{cmd}'. Digite help para ver a lista.")
