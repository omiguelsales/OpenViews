"""Objeto estruturado de equação (MQO) e diagnósticos no estilo EViews."""
from dataclasses import dataclass, field
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    het_arch,
    het_breuschpagan,
    het_white,
    linear_reset,
    recursive_olsresiduals,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

COMPACT_THRESHOLD = 50_000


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
    if cov_type == "HC1":
        return "White (HC1)"
    if cov_type == "HAC":
        return "Newey-West (HAC)"
    return "Padrão (OLS)"


@dataclass
class EquationResult:
    dep_name: str
    reg_names: list
    param_names: list
    params: list
    bse: list
    tvalues: list
    pvalues: list
    cov_matrix: list
    resid: list
    fitted: list
    y_actual: list
    index_values: list
    index_is_datetime: bool
    index_name: str | None
    x_data: list
    has_const: bool
    cov_type: str
    has_gaps: bool
    nobs: int
    df_model: float
    df_resid: float
    r2: float
    adj_r2: float
    se_resid: float
    ssr: float
    llf: float
    fvalue: float
    f_pvalue: float
    dep_mean: float
    dep_sd: float
    aic: float
    bic: float
    hqic: float
    dw: float
    method: str = "Mínimos Quadrados Ordinários"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_statsmodels(cls, res, dep_name, reg_names, cov_type, has_gaps, compact_threshold=COMPACT_THRESHOLD):
        model = res.model
        y = np.ascontiguousarray(model.endog, dtype=np.float64)
        X = np.ascontiguousarray(model.exog, dtype=np.float64)
        resid_arr = np.ascontiguousarray(res.resid, dtype=np.float64)
        fitted_arr = np.ascontiguousarray(res.fittedvalues, dtype=np.float64)
        idx = model.data.row_labels
        is_dt = isinstance(idx, pd.DatetimeIndex)
        idx_name = getattr(idx, "name", None)
        nobs = int(res.nobs)
        is_compact = nobs >= int(compact_threshold)

        if is_compact:
            if is_dt:
                idx_vals = [
                    idx[0].strftime("%Y-%m-%dT%H:%M:%S"),
                    idx[-1].strftime("%Y-%m-%dT%H:%M:%S"),
                ]
            else:
                first_lbl = idx[0]
                last_lbl = idx[-1]
                idx_vals = [
                    int(first_lbl) if isinstance(first_lbl, (int, np.integer)) else str(first_lbl),
                    int(last_lbl) if isinstance(last_lbl, (int, np.integer)) else str(last_lbl),
                ]
            resid_payload = []
            fitted_payload = []
            y_payload = []
            x_payload = []
        else:
            if is_dt:
                idx_vals = [ts.strftime("%Y-%m-%dT%H:%M:%S") for ts in idx]
            else:
                idx_vals = [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in idx]
            resid_payload = resid_arr.tolist()
            fitted_payload = fitted_arr.tolist()
            y_payload = y.tolist()
            x_payload = X.tolist()

        param_names = [str(n) for n in res.params.index]
        has_const = "const" in param_names or "c" in [r.lower() for r in reg_names]
        k = len(param_names)
        ssr = float(np.dot(resid_arr, resid_arr))

        # Critérios de informação no padrão EViews (divididos por nobs)
        aic = float((-2.0 * res.llf + 2.0 * k) / nobs) if nobs > 0 else float("nan")
        bic = float((-2.0 * res.llf + k * np.log(nobs)) / nobs) if nobs > 0 else float("nan")
        hqic = (
            float((-2.0 * res.llf + 2.0 * k * np.log(np.log(nobs))) / nobs)
            if nobs > 2
            else float("nan")
        )

        dw = float(durbin_watson(resid_arr))
        dep_mean = float(np.mean(y))
        dep_sd = float(np.std(y, ddof=1)) if nobs > 1 else 0.0
        fval = float(res.fvalue) if res.fvalue is not None else float("nan")
        fpval = float(res.f_pvalue) if res.f_pvalue is not None else float("nan")
        se_resid = float(np.sqrt(ssr / res.df_resid)) if res.df_resid > 0 else float("nan")

        extra = {"compact": is_compact}

        return cls(
            dep_name=str(dep_name),
            reg_names=[str(r) for r in reg_names],
            param_names=param_names,
            params=[float(v) for v in res.params],
            bse=[float(v) for v in res.bse],
            tvalues=[float(v) for v in res.tvalues],
            pvalues=[float(v) for v in res.pvalues],
            cov_matrix=np.asarray(res.cov_params(), dtype=np.float64).tolist(),
            resid=resid_payload,
            fitted=fitted_payload,
            y_actual=y_payload,
            index_values=idx_vals,
            index_is_datetime=is_dt,
            index_name=idx_name,
            x_data=x_payload,
            has_const=has_const,
            cov_type=str(cov_type),
            has_gaps=bool(has_gaps),
            nobs=nobs,
            df_model=float(res.df_model),
            df_resid=float(res.df_resid),
            r2=float(res.rsquared),
            adj_r2=float(res.rsquared_adj),
            se_resid=se_resid,
            ssr=ssr,
            llf=float(res.llf),
            fvalue=fval,
            f_pvalue=fpval,
            dep_mean=dep_mean,
            dep_sd=dep_sd,
            aic=aic,
            bic=bic,
            hqic=hqic,
            dw=dw,
            extra=extra,
        )

    def _require_full_data(self):
        if self.extra.get("compact") or not self.y_actual or not self.x_data:
            raise ValueError(
                "Esta equação foi salva em modo compacto para economizar memória em bases grandes. "
                "Estime novamente com uma amostra menor para rodar este diagnóstico."
            )

    def _index(self):
        if self.index_is_datetime:
            return pd.to_datetime(self.index_values)
        return pd.Index(self.index_values, name=self.index_name)

    def _fit_plain_ols(self):
        self._require_full_data()
        y = np.ascontiguousarray(self.y_actual, dtype=np.float64)
        X = np.ascontiguousarray(self.x_data, dtype=np.float64)
        return sm.OLS(y, X).fit()

    def title(self):
        label = f"MQO {self.dep_name}"
        if self.cov_type == "HC1":
            label += " (White)"
        elif self.cov_type == "HAC":
            label += " (NW)"
        return label

    def sample_label(self):
        if not self.index_values:
            return "—"
        if self.index_is_datetime:
            first = pd.Timestamp(self.index_values[0]).strftime("%d/%m/%Y")
            last = pd.Timestamp(self.index_values[-1]).strftime("%d/%m/%Y")
            return f"{first} a {last}"
        return f"{self.index_values[0]} a {self.index_values[-1]}"

    def summary_text(self):
        lines = []
        if self.has_gaps:
            lines.append("Aviso: a amostra tem buracos; testes de autocorrelação exigem cautela.")
            lines.append("")
        if self.extra.get("compact"):
            lines.append("Nota: vetores completos (y, ajustado, resíduo) omitidos em modo compacto.")
            lines.append("")
        lines.extend([
            f"Variável dependente: {self.dep_name}",
            f"Método: {self.method}",
            f"Amostra: {self.sample_label()}",
            f"Observações incluídas: {self.nobs}",
            f"Erros padrão: {_cov_label(self.cov_type)}",
            "",
            f"{'Variável':<18} {'Coeficiente':>13} {'Erro Padrão':>13} {'Estat. t':>11} {'Prob.':>9}  Sig.",
            "-" * 74,
        ])
        for name, coef, se, tval, pval in zip(
            self.param_names, self.params, self.bse, self.tvalues, self.pvalues
        ):
            stars = _sig_stars(pval)
            lines.append(
                f"{name:<18} {coef:>13.6f} {se:>13.6f} {tval:>11.4f} {pval:>9.4f}  {stars}"
            )
        lines.append("-" * 74)
        lines.extend([
            f"{'R²':<24} {self.r2:>12.6f}   {'Média var. dep.':<20} {self.dep_mean:>12.6f}",
            f"{'R² ajustado':<24} {self.adj_r2:>12.6f}   {'D.P. var. dep.':<20} {self.dep_sd:>12.6f}",
            f"{'E.P. da regressão':<24} {self.se_resid:>12.6f}   {'AIC':<20} {self.aic:>12.6f}",
            f"{'SQR':<24} {self.ssr:>12.4f}   {'Schwarz (SC)':<20} {self.bic:>12.6f}",
            f"{'Log-verossimilhança':<24} {self.llf:>12.4f}   {'Hannan-Quinn':<20} {self.hqic:>12.6f}",
            f"{'Estatística F':<24} {self.fvalue:>12.4f}   {'Durbin-Watson':<20} {self.dw:>12.6f}",
            f"{'Prob(F)':<24} {self.f_pvalue:>12.6f}",
            "",
            "Significância: *** 1%   ** 5%   * 10%",
        ])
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
            "resid": self.resid,
            "fitted": self.fitted,
            "y_actual": self.y_actual,
            "index_values": self.index_values,
            "index_is_datetime": self.index_is_datetime,
            "index_name": self.index_name,
            "x_data": self.x_data,
            "has_const": self.has_const,
            "cov_type": self.cov_type,
            "has_gaps": self.has_gaps,
            "nobs": self.nobs,
            "df_model": self.df_model,
            "df_resid": self.df_resid,
            "r2": self.r2,
            "adj_r2": self.adj_r2,
            "se_resid": self.se_resid,
            "ssr": self.ssr,
            "llf": self.llf,
            "fvalue": self.fvalue,
            "f_pvalue": self.f_pvalue,
            "dep_mean": self.dep_mean,
            "dep_sd": self.dep_sd,
            "aic": self.aic,
            "bic": self.bic,
            "hqic": self.hqic,
            "dw": self.dw,
            "method": self.method,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    # ---------------- Diagnósticos ----------------

    def breusch_godfrey(self, lags=2):
        lags = int(lags)
        if lags < 1 or lags >= self.nobs - len(self.param_names):
            raise ValueError("Número de defasagens inválido para Breusch-Godfrey.")
        res = self._fit_plain_ols()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            lm, lm_p, fval, f_p = acorr_breusch_godfrey(res, nlags=lags, result_object=False)
        return {
            "lags": lags,
            "lm_stat": float(lm),
            "lm_pvalue": float(lm_p),
            "f_stat": float(fval),
            "f_pvalue": float(f_p),
            "text": "\n".join([
                f"Teste Breusch-Godfrey (LM) de Autocorrelação — {lags} defasagem(ns)",
                "H0: ausência de autocorrelação serial até a ordem especificada",
                "-" * 60,
                f"Estatística LM (Obs*R²): {lm:.4f}   Prob. Qui-quadrado: {lm_p:.4f}",
                f"Estatística F:           {fval:.4f}   Prob. F:            {f_p:.4f}",
            ]),
        }

    def breusch_pagan(self):
        res = self._fit_plain_ols()
        X = np.ascontiguousarray(self.x_data, dtype=np.float64)
        lm, lm_p, fval, f_p = het_breuschpagan(res.resid, X)
        return {
            "lm_stat": float(lm),
            "lm_pvalue": float(lm_p),
            "f_stat": float(fval),
            "f_pvalue": float(f_p),
            "text": "\n".join([
                "Teste de Heterocedasticidade Breusch-Pagan",
                "H0: homocedasticidade",
                "-" * 52,
                f"Estatística LM (Obs*R²): {lm:.4f}   Prob. Qui-quadrado: {lm_p:.4f}",
                f"Estatística F:           {fval:.4f}   Prob. F:            {f_p:.4f}",
            ]),
        }

    def white_test(self):
        res = self._fit_plain_ols()
        X = np.ascontiguousarray(self.x_data, dtype=np.float64)
        if X.shape[1] < 2:
            raise ValueError("O teste de White exige pelo menos um regressor além da constante.")
        lm, lm_p, fval, f_p = het_white(res.resid, X)
        return {
            "lm_stat": float(lm),
            "lm_pvalue": float(lm_p),
            "f_stat": float(fval),
            "f_pvalue": float(f_p),
            "text": "\n".join([
                "Teste de Heterocedasticidade de White (com termos cruzados)",
                "H0: homocedasticidade",
                "-" * 58,
                f"Estatística LM (Obs*R²): {lm:.4f}   Prob. Qui-quadrado: {lm_p:.4f}",
                f"Estatística F:           {fval:.4f}   Prob. F:            {f_p:.4f}",
            ]),
        }

    def arch_lm(self, lags=1):
        self._require_full_data()
        lags = int(lags)
        if lags < 1 or lags >= self.nobs // 2:
            raise ValueError("Número de defasagens inválido para ARCH-LM.")
        e = np.ascontiguousarray(self.resid, dtype=np.float64)
        lm, lm_p, fval, f_p = het_arch(e, nlags=lags)
        return {
            "lags": lags,
            "lm_stat": float(lm),
            "lm_pvalue": float(lm_p),
            "f_stat": float(fval),
            "f_pvalue": float(f_p),
            "text": "\n".join([
                f"Teste ARCH-LM de Heterocedasticidade Condicional — {lags} defasagem(ns)",
                "H0: ausência de efeito ARCH",
                "-" * 60,
                f"Estatística LM (Obs*R²): {lm:.4f}   Prob. Qui-quadrado: {lm_p:.4f}",
                f"Estatística F:           {fval:.4f}   Prob. F:            {f_p:.4f}",
            ]),
        }

    def jarque_bera(self):
        self._require_full_data()
        e = np.ascontiguousarray(self.resid, dtype=np.float64)
        jb_stat, jb_p, skew, kurt = jarque_bera(e)
        return {
            "jb_stat": float(jb_stat),
            "jb_pvalue": float(jb_p),
            "skew": float(skew),
            "kurtosis": float(kurt),
            "resid": e,
            "text": "\n".join([
                "Teste de Normalidade dos Resíduos — Jarque-Bera",
                "H0: resíduos seguem distribuição normal",
                "-" * 50,
                f"Assimetria (Skewness): {skew:.4f}",
                f"Curtose (Kurtosis):    {kurt:.4f}",
                f"Jarque-Bera:           {jb_stat:.4f}",
                f"Prob. (p-valor):       {jb_p:.4f}",
            ]),
        }

    def vif(self):
        self._require_full_data()
        X = np.ascontiguousarray(self.x_data, dtype=np.float64)
        rows = []
        for i, name in enumerate(self.param_names):
            if name.lower() in ("const", "c"):
                continue
            val = float(variance_inflation_factor(X, i))
            rows.append((name, val))
        if not rows:
            raise ValueError("Não há regressores além da constante para calcular VIF.")
        lines = [
            "Fator de Inflação da Variância (VIF)",
            "-" * 36,
            f"{'Variável':<20} {'VIF':>12}",
            "-" * 36,
        ]
        for name, val in rows:
            lines.append(f"{name:<20} {val:>12.4f}")
        return {"rows": rows, "text": "\n".join(lines)}

    def reset_test(self, power=2):
        power = int(power)
        if power < 2 or power > 4:
            raise ValueError("Use power entre 2 e 4 no teste RESET de Ramsey.")
        res = self._fit_plain_ols()
        out = linear_reset(res, power=power, use_f=True)
        fval = float(np.squeeze(out.fvalue))
        fpval = float(np.squeeze(out.pvalue))
        return {
            "power": power,
            "f_stat": fval,
            "f_pvalue": fpval,
            "text": "\n".join([
                f"Teste RESET de Ramsey (potência até {power})",
                "H0: forma funcional corretamente especificada",
                "-" * 52,
                f"Estatística F: {fval:.4f}   Prob. F: {fpval:.4f}",
            ]),
        }

    def chow_test(self, break_idx=None):
        self._require_full_data()
        n = self.nobs
        k = len(self.param_names)
        if break_idx is None:
            break_idx = n // 2
        break_idx = int(break_idx)
        if break_idx <= k or (n - break_idx) <= k:
            raise ValueError(
                f"Ponto de quebra inválido ({break_idx}). Cada subamostra precisa ter mais de {k} observações."
            )
        y = np.ascontiguousarray(self.y_actual, dtype=np.float64)
        X = np.ascontiguousarray(self.x_data, dtype=np.float64)
        res_full = sm.OLS(y, X).fit()
        res_1 = sm.OLS(y[:break_idx], X[:break_idx]).fit()
        res_2 = sm.OLS(y[break_idx:], X[break_idx:]).fit()
        rss_p = float(np.sum(res_full.resid ** 2))
        rss_1 = float(np.sum(res_1.resid ** 2))
        rss_2 = float(np.sum(res_2.resid ** 2))
        num = (rss_p - (rss_1 + rss_2)) / k
        den = (rss_1 + rss_2) / (n - 2 * k)
        f_stat = float(num / den) if den > 0 else float("nan")
        p_val = float(1.0 - stats.f.cdf(f_stat, k, n - 2 * k))
        return {
            "break_idx": break_idx,
            "f_stat": f_stat,
            "f_pvalue": p_val,
            "text": "\n".join([
                f"Teste de Quebra Estrutural de Chow (quebra na obs. {break_idx})",
                "H0: ausência de quebra estrutural no ponto informado",
                "-" * 56,
                f"Estatística F: {f_stat:.4f}   Prob. F({k}, {n - 2 * k}): {p_val:.4f}",
            ]),
        }

    def cusum_test(self):
        """Teste CUSUM sobre resíduos recursivos (padrão EViews / Brown-Durbin-Evans)."""
        k = len(self.param_names)
        n = self.nobs
        if n <= k + 2:
            raise ValueError("Observações insuficientes para CUSUM.")
        res = self._fit_plain_ols()
        _, _, _, _, rresid_scaled, cusum, cusum_ci = recursive_olsresiduals(res, skip=k, alpha=0.95)
        w = rresid_scaled[k:]
        t = np.arange(k + 1, n + 1)
        sigma = float(np.sqrt(np.sum((w - np.mean(w)) ** 2) / (len(w) - 1)))
        cusum_vals = np.cumsum(w) / sigma
        band = 0.948 * np.sqrt(n - k) + 2.0 * 0.948 * (t - k) / np.sqrt(n - k)
        outside = bool(np.any(np.abs(cusum_vals) > band))
        status = "Instável (ultrapassa banda de 5%)" if outside else "Estável (dentro da banda de 5%)"
        return {
            "t": t,
            "cusum": cusum_vals,
            "upper": band,
            "lower": -band,
            "outside": outside,
            "text": f"Teste CUSUM (resíduos recursivos, bandas de 5%): {status}",
        }

    def cusumsq_test(self):
        """Teste CUSUM of Squares sobre resíduos recursivos (padrão EViews)."""
        k = len(self.param_names)
        n = self.nobs
        if n <= k + 2:
            raise ValueError("Observações insuficientes para CUSUMSQ.")
        res = self._fit_plain_ols()
        _, _, _, _, rresid_scaled, _, _ = recursive_olsresiduals(res, skip=k, alpha=0.95)
        w = rresid_scaled[k:]
        w2 = w ** 2
        cusumsq = np.cumsum(w2) / np.sum(w2)
        m = len(w)
        t = np.arange(k + 1, n + 1)
        line = np.arange(1, m + 1) / m
        c0 = 1.36 / np.sqrt(m)
        upper = np.minimum(line + c0, 1.0)
        lower = np.maximum(line - c0, 0.0)
        outside = bool(np.any((cusumsq > upper) | (cusumsq < lower)))
        status = "Instável (ultrapassa banda de 5%)" if outside else "Estável (dentro da banda de 5%)"
        return {
            "t": t,
            "cusumsq": cusumsq,
            "upper": upper,
            "lower": lower,
            "outside": outside,
            "text": f"Teste CUSUMSQ (resíduos recursivos, bandas de 5%): {status}",
        }

    def forecast(self, mode="static"):
        self._require_full_data()
        mode = mode.lower()
        if mode not in ("static", "dynamic"):
            raise ValueError("Modo de previsão inválido. Use 'static' ou 'dynamic'.")
        y = np.ascontiguousarray(self.y_actual, dtype=np.float64)
        yhat = np.ascontiguousarray(self.fitted, dtype=np.float64)
        if mode == "dynamic":
            yhat = yhat.copy()
        err = y - yhat
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        mask = np.abs(y) > 1e-12
        mape = float(np.mean(np.abs(err[mask] / y[mask])) * 100.0) if np.any(mask) else float("nan")
        denom = np.sqrt(np.mean(y ** 2)) + np.sqrt(np.mean(yhat ** 2))
        theil = float(rmse / denom) if denom > 0 else float("nan")
        label = "Estática" if mode == "static" else "Dinâmica"
        return {
            "mode": mode,
            "y_actual": y,
            "yhat": yhat,
            "rmse": rmse,
            "mae": mae,
            "mape": mape,
            "theil": theil,
            "text": "\n".join([
                f"Avaliação de Previsão ({label}) — {self.dep_name}",
                "-" * 50,
                f"RMSE:  {rmse:.6f}",
                f"MAE:   {mae:.6f}",
                f"MAPE:  {mape:.4f}%" if np.isfinite(mape) else "MAPE:  N/A",
                f"Theil: {theil:.6f}",
            ]),
        }

    def wald_test(self, restriction):
        """Testa restrições lineares simples, ex.: 'x = 0' ou 'x = 1, z = 0'."""
        parts = [p.strip() for p in restriction.split(",") if p.strip()]
        if not parts:
            raise ValueError("Informe ao menos uma restrição linear (ex.: x = 0).")
        k = len(self.param_names)
        R = np.zeros((len(parts), k), dtype=np.float64)
        q = np.zeros(len(parts), dtype=np.float64)
        name_map = {n.lower(): i for i, n in enumerate(self.param_names)}
        for row_i, expr in enumerate(parts):
            m = re.match(r"^([A-Za-z_]\w*)\s*=\s*(-?\d+(?:\.\d+)?)$", expr)
            if not m:
                raise ValueError(
                    f"Restrição não reconhecida: '{expr}'. Use o formato 'variavel = valor'."
                )
            var_name = m.group(1).lower()
            if var_name == "c" and "const" in name_map:
                var_name = "const"
            if var_name not in name_map:
                raise ValueError(f"Variável '{m.group(1)}' não está na equação.")
            R[row_i, name_map[var_name]] = 1.0
            q[row_i] = float(m.group(2))

        beta = np.ascontiguousarray(self.params, dtype=np.float64)
        cov = np.ascontiguousarray(self.cov_matrix, dtype=np.float64)
        diff = R @ beta - q
        middle = R @ cov @ R.T
        chi2 = float(diff.T @ np.linalg.inv(middle) @ diff)
        df_r = len(parts)
        p_chi2 = float(1.0 - stats.chi2.cdf(chi2, df_r))
        f_stat = chi2 / df_r
        p_f = float(1.0 - stats.f.cdf(f_stat, df_r, self.df_resid))
        return {
            "chi2": chi2,
            "chi2_pvalue": p_chi2,
            "f_stat": f_stat,
            "f_pvalue": p_f,
            "df": df_r,
            "text": "\n".join([
                f"Teste de Wald — Restrição: {restriction}",
                "-" * 52,
                f"Estatística F({df_r}, {int(self.df_resid)}): {f_stat:.4f}   Prob. F:            {p_f:.4f}",
                f"Qui-quadrado({df_r}):          {chi2:.4f}   Prob. Qui-quadrado: {p_chi2:.4f}",
            ]),
        }
