"""Estrutura, estimação e diagnósticos de Dados em Painel via linearmodels."""
from dataclasses import dataclass
import warnings

from linearmodels.panel import (
    FirstDifferenceOLS,
    PanelOLS,
    PooledOLS,
    RandomEffects,
)
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def _sig_stars(pvalue):
    if pvalue is None or not np.isfinite(pvalue):
        return ""
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.10:
        return "*"
    return ""


def _cov_label(cov_type):
    labels = {
        "unadjusted": "Comum (unadjusted)",
        "robust": "Robusto (White / HC)",
        "cluster_entity": "Clusterizado por entidade",
        "cluster_time": "Clusterizado por tempo",
        "cluster_both": "Clusterizado (entidade e tempo)",
    }
    return labels.get(cov_type, cov_type)


def _method_label(method):
    labels = {
        "pooled": "Pooled OLS (MQO Agrupado)",
        "fe": "Efeitos Fixos (Entidade / Within)",
        "fe_time": "Efeitos Fixos (Tempo)",
        "fe_both": "Efeitos Fixos (Two-way)",
        "re": "Efeitos Aleatórios (GLS)",
        "fd": "Primeiras Diferenças (FD)",
    }
    return labels.get(method, method)


def describe_panel(df, id_col, time_col):
    """Valida e descreve a estrutura de painel (id, tempo) de um DataFrame."""
    if df is None or df.empty:
        raise ValueError("Nenhuma base carregada.")
    if id_col not in df.columns:
        raise ValueError(f"Série de identificador (id) não encontrada: '{id_col}'.")
    if time_col not in df.columns:
        raise ValueError(f"Série de tempo não encontrada: '{time_col}'.")
    if id_col == time_col:
        raise ValueError("As colunas de id e tempo precisam ser diferentes.")

    sub = df[[id_col, time_col]].dropna()
    if sub.empty:
        raise ValueError("Não há observações válidas para id e tempo.")

    dups = sub.duplicated(subset=[id_col, time_col], keep=False)
    if dups.any():
        sample = sub.loc[dups].iloc[0]
        raise ValueError(
            f"Há duplicatas na combinação ({id_col}, {time_col}). "
            f"Exemplo: ({sample[id_col]}, {sample[time_col]})."
        )

    n_entities = int(sub[id_col].nunique())
    n_periods = int(sub[time_col].nunique())
    n_obs = int(len(sub))
    balanced = n_obs == (n_entities * n_periods)

    t_vals = sub[time_col]
    if pd.api.types.is_datetime64_any_dtype(t_vals):
        t_min = pd.Timestamp(t_vals.min()).strftime("%Y-%m-%d")
        t_max = pd.Timestamp(t_vals.max()).strftime("%Y-%m-%d")
    else:
        t_min = str(t_vals.min())
        t_max = str(t_vals.max())

    status = "Balanceado" if balanced else "Desbalanceado"
    lines = [
        "Estrutura de Dados em Painel",
        "-" * 46,
        f"Unidade (id):      {id_col}",
        f"Tempo (t):         {time_col}",
        f"Unidades (N):      {n_entities}",
        f"Períodos (T):      {n_periods} ({t_min} a {t_max})",
        f"Observações:       {n_obs}",
        f"Tipo do painel:    {status}",
    ]
    if not balanced:
        lines.append("")
        lines.append("Aviso: painel desbalanceado (nem todas as unidades aparecem em todos os períodos).")

    return {
        "id_col": str(id_col),
        "time_col": str(time_col),
        "n_entities": n_entities,
        "n_periods": n_periods,
        "t_min": t_min,
        "t_max": t_max,
        "n_obs": n_obs,
        "balanced": balanced,
        "text": "\n".join(lines),
    }


def _prepare_panel_frame(df, id_col, time_col, dep, regs):
    info = describe_panel(df, id_col, time_col)

    has_const = False
    x_names = []
    for r in regs:
        if r.lower() in ("c", "const"):
            has_const = True
        else:
            x_names.append(r)

    if not x_names:
        raise ValueError("Informe pelo menos uma variável explicativa.")
    if len(x_names) != len(set(x_names)):
        raise ValueError("Há regressores repetidos no modelo de painel.")

    needed = [id_col, time_col, dep] + x_names
    for col in needed:
        if col not in df.columns:
            raise ValueError(f"Série não encontrada: '{col}'.")

    sub = df[needed].dropna().copy()
    if sub.empty:
        raise ValueError("Não há observações completas para estimar o modelo de painel.")

    if sub.duplicated(subset=[id_col, time_col]).any():
        raise ValueError(f"Há duplicatas na combinação ({id_col}, {time_col}).")

    # Garante tipo compatível com MultiIndex do linearmodels (datetime ou numérico)
    t_col = sub[time_col]
    if not pd.api.types.is_datetime64_any_dtype(t_col) and not pd.api.types.is_numeric_dtype(t_col):
        parsed = pd.to_datetime(t_col, errors="coerce")
        if parsed.isna().any():
            raise ValueError(
                f"A coluna de tempo '{time_col}' precisa conter datas ou números (ex.: anos)."
            )
        sub[time_col] = parsed

    panel_df = sub.set_index([id_col, time_col]).sort_index()
    y = panel_df[dep].astype(float)
    X = panel_df[x_names].astype(float)
    if has_const:
        X = sm.add_constant(X, has_constant="add")

    return panel_df, y, X, info


def _fit_lm_model(y, X, method, cov_type):
    if method == "pooled":
        mod = PooledOLS(y, X)
    elif method == "fe":
        mod = PanelOLS(y, X, entity_effects=True)
    elif method == "fe_time":
        mod = PanelOLS(y, X, time_effects=True)
    elif method == "fe_both":
        mod = PanelOLS(y, X, entity_effects=True, time_effects=True)
    elif method == "re":
        mod = RandomEffects(y, X)
    elif method == "fd":
        if "const" in X.columns:
            raise ValueError(
                "Constante (c) não é permitida no método de Primeiras Diferenças (--fd), "
                "pois a diferença de uma constante é zero. Remova o 'c' do comando."
            )
        mod = FirstDifferenceOLS(y, X)
    else:
        raise ValueError(
            f"Método de painel inválido: '{method}'. "
            "Use: pooled, fe, fe_time, fe_both, re ou fd."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cov_type == "unadjusted":
            return mod.fit(cov_type="unadjusted")
        if cov_type == "robust":
            return mod.fit(cov_type="robust")
        if cov_type == "cluster_entity":
            return mod.fit(cov_type="clustered", cluster_entity=True)
        if cov_type == "cluster_time":
            return mod.fit(cov_type="clustered", cluster_time=True)
        if cov_type == "cluster_both":
            return mod.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
    raise ValueError(
        f"Tipo de erro padrão inválido: '{cov_type}'. "
        "Use: unadjusted, robust, cluster_entity, cluster_time ou cluster_both."
    )


def compute_hausman(df, id_col, time_col, dep, regs):
    """Calcula o Teste de Hausman (Efeitos Fixos vs. Efeitos Aleatórios)."""
    _, y, X, _ = _prepare_panel_frame(df, id_col, time_col, dep, regs)
    X_re = X if "const" in X.columns else sm.add_constant(X, has_constant="add")
    fe_res = _fit_lm_model(y, X, "fe", "unadjusted")
    re_res = _fit_lm_model(y, X_re, "re", "unadjusted")

    common = [
        name for name in fe_res.params.index
        if name in re_res.params.index and name.lower() not in ("const", "intercept")
    ]
    if not common:
        raise ValueError("Não há coeficientes comuns (sem intercepto) para o teste de Hausman.")

    b_fe = fe_res.params.loc[common].to_numpy(dtype=float)
    b_re = re_res.params.loc[common].to_numpy(dtype=float)
    v_fe = fe_res.cov.loc[common, common].to_numpy(dtype=float)
    v_re = re_res.cov.loc[common, common].to_numpy(dtype=float)

    b_diff = b_fe - b_re
    v_diff = v_fe - v_re
    df_h = len(common)
    note = ""

    eigvals = np.linalg.eigvalsh(v_diff)
    if np.any(eigvals <= 1e-12):
        chi2 = float(b_diff.T @ np.linalg.pinv(v_diff) @ b_diff)
        note = "Aviso: (V_FE - V_RE) não é estritamente positiva definida; usada pseudoinversa."
    else:
        chi2 = float(b_diff.T @ np.linalg.inv(v_diff) @ b_diff)

    if chi2 < 0:
        note = "Aviso: estatística qui-quadrado negativa (V_FE - V_RE não positiva definida)."
        pval = float("nan")
    else:
        pval = float(1.0 - stats.chi2.cdf(chi2, df_h))

    lines = [
        "Teste de Hausman — Efeitos Fixos vs. Efeitos Aleatórios",
        "H0: Efeitos Aleatórios é consistente e eficiente",
        "-" * 58,
        f"Variáveis comparadas: {', '.join(common)}",
        f"Qui-quadrado({df_h}):     {chi2:.4f}",
        f"Prob. (p-valor):      {pval:.4f}" if np.isfinite(pval) else "Prob. (p-valor):      N/A",
    ]
    if note:
        lines.append("")
        lines.append(note)

    return {
        "chi2": chi2,
        "df": df_h,
        "pvalue": pval,
        "note": note,
        "text": "\n".join(lines),
    }


@dataclass
class PanelResult:
    dep_name: str
    reg_names: list
    param_names: list
    params: list
    bse: list
    tvalues: list
    pvalues: list
    cov_matrix: list
    method_key: str
    method: str
    cov_type: str
    id_col: str
    time_col: str
    n_entities: int
    n_periods: int
    t_min: str
    t_max: str
    n_obs: int
    balanced: bool
    r2_within: float
    r2_between: float
    r2_overall: float
    fvalue: float
    f_pvalue: float
    f_pool: float | None = None
    f_pool_pvalue: float | None = None
    hausman_chi2: float | None = None
    hausman_df: int | None = None
    hausman_pvalue: float | None = None
    hausman_note: str = ""

    def title(self):
        short = {
            "pooled": "Pooled",
            "fe": "FE",
            "fe_time": "FE Tempo",
            "fe_both": "FE Two-way",
            "re": "RE",
            "fd": "FD",
        }.get(self.method_key, self.method_key)
        return f"Painel {short} {self.dep_name}"

    def summary_text(self):
        bal_str = "Balanceado" if self.balanced else "Desbalanceado"
        lines = [
            f"Variável dependente: {self.dep_name}",
            f"Método: {self.method}",
            f"Painel: id={self.id_col}, tempo={self.time_col} | N={self.n_entities}, "
            f"T={self.n_periods} ({self.t_min} a {self.t_max}) | {bal_str}",
            f"Observações incluídas: {self.n_obs}",
            f"Erros padrão: {_cov_label(self.cov_type)}",
            "",
            f"{'Variável':<18} {'Coeficiente':>13} {'Erro Padrão':>13} {'Estat. t':>11} {'Prob.':>9}  Sig.",
            "-" * 74,
        ]
        for name, coef, se, tval, pval in zip(
            self.param_names, self.params, self.bse, self.tvalues, self.pvalues
        ):
            stars = _sig_stars(pval)
            lines.append(
                f"{name:<18} {coef:>13.6f} {se:>13.6f} {tval:>11.4f} {pval:>9.4f}  {stars}"
            )
        lines.append("-" * 74)
        lines.extend([
            f"{'R² Within':<24} {self.r2_within:>12.6f}   {'Estatística F':<20} {self.fvalue:>12.4f}",
            f"{'R² Between':<24} {self.r2_between:>12.6f}   {'Prob(F)':<20} {self.f_pvalue:>12.6f}",
            f"{'R² Overall':<24} {self.r2_overall:>12.6f}",
        ])
        if self.f_pool is not None and self.f_pool_pvalue is not None:
            lines.append(
                f"{'F Efeitos Fixos Red.':<24} {self.f_pool:>12.4f}   "
                f"{'Prob(F Red.)':<20} {self.f_pool_pvalue:>12.6f}"
            )
        if self.hausman_chi2 is not None and self.hausman_df is not None:
            hp = f"{self.hausman_pvalue:.6f}" if self.hausman_pvalue is not None and np.isfinite(self.hausman_pvalue) else "N/A"
            lines.append(
                f"{f'Hausman chi2({self.hausman_df})':<24} {self.hausman_chi2:>12.4f}   "
                f"{'Prob(Hausman)':<20} {hp:>12}"
            )
        lines.extend(["", "Significância: *** 1%   ** 5%   * 10%"])
        return "\n".join(lines)

    def to_tsv(self):
        rows = ["Variavel\tCoeficiente\tErro_Padrao\tEstat_t\tProb"]
        for name, coef, se, tval, pval in zip(
            self.param_names, self.params, self.bse, self.tvalues, self.pvalues
        ):
            rows.append(f"{name}\t{coef:.6f}\t{se:.6f}\t{tval:.4f}\t{pval:.4f}")
        return "\n".join(rows)

    def to_latex(self):
        lines = [
            "\\begin{tabular}{lrrrr}",
            "\\hline",
            "Variável & Coeficiente & Erro Padrão & Estat. t & Prob. \\\\",
            "\\hline",
        ]
        for name, coef, se, tval, pval in zip(
            self.param_names, self.params, self.bse, self.tvalues, self.pvalues
        ):
            stars = _sig_stars(pval)
            lines.append(f"{name} & {coef:.6f}{stars} & {se:.6f} & {tval:.4f} & {pval:.4f} \\\\")
        lines.extend(["\\hline", "\\end{tabular}"])
        return "\n".join(lines)

    def to_dict(self):
        return {
            "dep_name": self.dep_name,
            "reg_names": self.reg_names,
            "param_names": self.param_names,
            "params": self.params,
            "bse": self.bse,
            "tvalues": self.tvalues,
            "pvalues": self.pvalues,
            "cov_matrix": self.cov_matrix,
            "method_key": self.method_key,
            "method": self.method,
            "cov_type": self.cov_type,
            "id_col": self.id_col,
            "time_col": self.time_col,
            "n_entities": self.n_entities,
            "n_periods": self.n_periods,
            "t_min": self.t_min,
            "t_max": self.t_max,
            "n_obs": self.n_obs,
            "balanced": self.balanced,
            "r2_within": self.r2_within,
            "r2_between": self.r2_between,
            "r2_overall": self.r2_overall,
            "fvalue": self.fvalue,
            "f_pvalue": self.f_pvalue,
            "f_pool": self.f_pool,
            "f_pool_pvalue": self.f_pool_pvalue,
            "hausman_chi2": self.hausman_chi2,
            "hausman_df": self.hausman_df,
            "hausman_pvalue": self.hausman_pvalue,
            "hausman_note": self.hausman_note,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def fit_panel(df, id_col, time_col, dep, regs, method="fe", cov_type="unadjusted"):
    """Estima um modelo de dados em painel e retorna um PanelResult."""
    _, y, X, info = _prepare_panel_frame(df, id_col, time_col, dep, regs)
    res = _fit_lm_model(y, X, method, cov_type)

    f_pool = None
    f_pool_p = None
    if method in ("fe", "fe_time", "fe_both") and hasattr(res, "f_pooled"):
        try:
            f_pool = float(res.f_pooled.stat)
            f_pool_p = float(res.f_pooled.pval)
        except Exception:
            f_pool = None
            f_pool_p = None

    f_stat = float(res.f_statistic.stat) if res.f_statistic is not None else float("nan")
    f_pval = float(res.f_statistic.pval) if res.f_statistic is not None else float("nan")

    return PanelResult(
        dep_name=str(dep),
        reg_names=[str(r) for r in regs],
        param_names=[str(n) for n in res.params.index],
        params=[float(v) for v in res.params],
        bse=[float(v) for v in res.std_errors],
        tvalues=[float(v) for v in res.tstats],
        pvalues=[float(v) for v in res.pvalues],
        cov_matrix=[[float(c) for c in row] for row in np.asarray(res.cov)],
        method_key=method,
        method=_method_label(method),
        cov_type=cov_type,
        id_col=info["id_col"],
        time_col=info["time_col"],
        n_entities=info["n_entities"],
        n_periods=info["n_periods"],
        t_min=info["t_min"],
        t_max=info["t_max"],
        n_obs=int(res.nobs),
        balanced=info["balanced"],
        r2_within=float(res.rsquared_within),
        r2_between=float(res.rsquared_between),
        r2_overall=float(res.rsquared_overall),
        fvalue=f_stat,
        f_pvalue=f_pval,
        f_pool=f_pool,
        f_pool_pvalue=f_pool_p,
    )
