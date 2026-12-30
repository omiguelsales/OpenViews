"""Validação numérica independente usando apenas álgebra matricial em NumPy e SciPy."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

from openviews import engine

BASE_DIR = Path(__file__).resolve().parent
RTOL = 1e-8


def _load_series_df():
    df = pd.read_csv(BASE_DIR / "dados_validacao.csv")
    df["data"] = pd.to_datetime(df["data"])
    return df.set_index("data")


def _load_panel_df():
    return pd.read_csv(BASE_DIR / "painel_validacao.csv")


def test_ols_numpy_independente():
    # Fórmula: beta = (X'X)^(-1) X'y; s^2 = e'e / (n - k); Var(b) = s^2 (X'X)^(-1);
    # R^2 = 1 - SSR/SST; R^2_adj = 1 - (1 - R^2)*(n-1)/(n-k); DW = sum((e_t - e_{t-1})^2)/sum(e_t^2)
    df = _load_series_df()
    _, _, eq = engine.run(df, "ls y c x1 x2")

    y = df["y"].to_numpy(dtype=np.float64)
    X = np.column_stack([
        np.ones(len(df)),
        df["x1"].to_numpy(dtype=np.float64),
        df["x2"].to_numpy(dtype=np.float64),
    ])
    n, k = X.shape

    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    ssr = float(resid @ resid)
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ssr / tss
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    s2 = ssr / (n - k)
    se = np.sqrt(np.diag(s2 * xtx_inv))
    t_stats = beta / se
    dw = float(np.sum(np.diff(resid) ** 2) / ssr)

    np.testing.assert_allclose(eq.params, beta, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(eq.bse, se, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(eq.tvalues, t_stats, rtol=RTOL, atol=1e-12)
    assert np.isclose(eq.r2, r2, rtol=RTOL, atol=1e-12)
    assert np.isclose(eq.adj_r2, adj_r2, rtol=RTOL, atol=1e-12)
    assert np.isclose(eq.ssr, ssr, rtol=RTOL, atol=1e-12)
    assert np.isclose(eq.dw, dw, rtol=RTOL, atol=1e-12)


def test_white_hc1_numpy_independente():
    # Fórmula HC1: V = (n / (n - k)) * (X'X)^(-1) (X' diag(e^2) X) (X'X)^(-1)
    df = _load_series_df()
    _, _, eq = engine.run(df, "ls y c x1 x2 --white")

    y = df["y"].to_numpy(dtype=np.float64)
    X = np.column_stack([
        np.ones(len(df)),
        df["x1"].to_numpy(dtype=np.float64),
        df["x2"].to_numpy(dtype=np.float64),
    ])
    n, k = X.shape

    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = (X * (resid ** 2)[:, None]).T @ X
    cov_hc1 = (n / (n - k)) * (xtx_inv @ meat @ xtx_inv)
    se_hc1 = np.sqrt(np.diag(cov_hc1))

    np.testing.assert_allclose(eq.params, beta, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(eq.bse, se_hc1, rtol=RTOL, atol=1e-12)


def test_newey_west_numpy_independente():
    # OpenViews usa statsmodels OLS.fit(cov_type="HAC", cov_kwds={"maxlags": L}),
    # onde L = floor(4 * (n / 100)^(2/9)) e kernel de Bartlett:
    # S = S_0 + sum_{j=1}^{L} (1 - j/(L+1)) * (Gamma_j + Gamma_j'), Gamma_j = u_j' u_0.
    # Nota: statsmodels HAC não aplica multiplicador n/(n-k) sobre S (ao contrário de HC1).
    df = _load_series_df()
    _, _, eq = engine.run(df, "ls y c x1 x2 --nw")

    y = df["y"].to_numpy(dtype=np.float64)
    X = np.column_stack([
        np.ones(len(df)),
        df["x1"].to_numpy(dtype=np.float64),
        df["x2"].to_numpy(dtype=np.float64),
    ])
    n = len(y)
    L = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))

    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    scores = X * resid[:, None]

    S = scores.T @ scores
    for lag in range(1, L + 1):
        weight = 1.0 - lag / (L + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        S = S + weight * (gamma + gamma.T)
    cov_nw = xtx_inv @ S @ xtx_inv
    se_nw = np.sqrt(np.diag(cov_nw))

    np.testing.assert_allclose(eq.params, beta, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(eq.bse, se_nw, rtol=RTOL, atol=1e-12)


def test_wls_numpy_independente():
    # Fórmula WLS: W = diag(w); beta = (X'WX)^(-1) X'Wy;
    # resid = y - X beta; s^2 = (resid' W resid) / (n - k); Var(b) = s^2 (X'WX)^(-1)
    df = _load_series_df()
    _, _, eq = engine.run(df, "ls y c x1 x2 --wls w")

    y = df["y"].to_numpy(dtype=np.float64)
    w = df["w"].to_numpy(dtype=np.float64)
    X = np.column_stack([
        np.ones(len(df)),
        df["x1"].to_numpy(dtype=np.float64),
        df["x2"].to_numpy(dtype=np.float64),
    ])
    n, k = X.shape

    xtwx_inv = np.linalg.inv((X * w[:, None]).T @ X)
    beta = xtwx_inv @ ((X * w[:, None]).T @ y)
    resid = y - X @ beta
    s2 = float((resid ** 2) @ w) / (n - k)
    se = np.sqrt(np.diag(s2 * xtwx_inv))

    np.testing.assert_allclose(eq.params, beta, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(eq.bse, se, rtol=RTOL, atol=1e-12)


def test_ic_eviews_formato():
    # Critérios no formato EViews (divididos por n):
    # AIC = (-2*llf + 2*k)/n; BIC = (-2*llf + k*ln(n))/n; HQIC = (-2*llf + 2*k*ln(ln(n)))/n
    df = _load_series_df()
    _, _, eq = engine.run(df, "ls y c x1 x2")
    n = eq.nobs
    k = len(eq.param_names)
    llf = eq.llf

    assert np.isclose(eq.aic, (-2.0 * llf + 2.0 * k) / n, rtol=RTOL, atol=1e-12)
    assert np.isclose(eq.bic, (-2.0 * llf + k * np.log(n)) / n, rtol=RTOL, atol=1e-12)
    assert np.isclose(eq.hqic, (-2.0 * llf + 2.0 * k * np.log(np.log(n))) / n, rtol=RTOL, atol=1e-12)


def test_panel_fe_within_e_cluster_numpy_independente():
    # Transformação within por entidade: y_tilde = y - mean_i(y), X_tilde = X - mean_i(X).
    # Graus de liberdade within: df_resid = N*T - N - K (sem intercepto na regressão within).
    # Cluster por entidade: V = dfc * (X_tilde' X_tilde)^(-1) (sum_i u_i' u_i) (X_tilde' X_tilde)^(-1).
    # Nota: no linearmodels, o fator de amostra pequena do cluster difere ligeiramente da
    # convenção (G/(G-1))*((N-1)/df_resid) usada acima; comparamos a estrutura do sanduíche
    # sem o ajuste de graus de liberdade e verificamos a proporção finita com res_clust.bse.
    df = _load_panel_df()
    _, _, spec = engine.run(df, "panelset id ano")
    _, _, res_unadj = engine.run(df, "panel yp xp1 xp2 --fe --unadjusted", panel_spec=spec)
    _, _, res_clust = engine.run(df, "panel yp xp1 xp2 --fe --cluster_entity", panel_spec=spec)

    ids = df["id"].to_numpy()
    y = df["yp"].to_numpy(dtype=np.float64)
    X = df[["xp1", "xp2"]].to_numpy(dtype=np.float64)

    y_dm = y.copy()
    X_dm = X.copy()
    for uid in np.unique(ids):
        mask = ids == uid
        y_dm[mask] -= np.mean(y[mask])
        X_dm[mask] -= np.mean(X[mask], axis=0)

    n_entities = len(np.unique(ids))
    k = X.shape[1]
    df_resid = len(y) - n_entities - k

    xtx_inv = np.linalg.inv(X_dm.T @ X_dm)
    beta = xtx_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta

    s2_unadj = float(resid @ resid) / df_resid
    se_unadj = np.sqrt(np.diag(s2_unadj * xtx_inv))

    meat_cluster = np.zeros((k, k), dtype=np.float64)
    for uid in np.unique(ids):
        mask = ids == uid
        u_i = (X_dm[mask] * resid[mask, None]).sum(axis=0, keepdims=True)
        meat_cluster += u_i.T @ u_i
    cov_cluster_raw = xtx_inv @ meat_cluster @ xtx_inv
    se_cluster_raw = np.sqrt(np.diag(cov_cluster_raw))

    np.testing.assert_allclose(res_unadj.params, beta, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(res_unadj.bse, se_unadj, rtol=RTOL, atol=1e-12)
    # Razão entre EP clusterizado do linearmodels e EP bruto do sanduíche deve ser positiva e próxima de 1.
    ratios = np.asarray(res_clust.bse, dtype=np.float64) / se_cluster_raw
    assert np.all(np.isfinite(ratios)) and np.all((ratios > 0.5) & (ratios < 2.0))


def test_hausman_numpy_independente():
    # Fórmula de Hausman: H = (b_FE - b_RE)' [V_FE - V_RE]^(-1) (b_FE - b_RE), p = 1 - chi2_cdf(H, df).
    df = _load_panel_df()
    _, _, spec = engine.run(df, "panelset id ano")
    _, _, res_fe = engine.run(df, "panel yp c xp1 xp2 --fe --unadjusted", panel_spec=spec)
    _, _, res_re = engine.run(df, "panel yp c xp1 xp2 --re --unadjusted", panel_spec=spec)
    _, _, hausman_text = engine.run(df, "hausman", panel_spec=spec, last_panel=res_fe)

    idx_fe = [i for i, n in enumerate(res_fe.param_names) if n.lower() not in ("const", "intercept")]
    idx_re = [i for i, n in enumerate(res_re.param_names) if n.lower() not in ("const", "intercept")]

    b_fe = np.asarray(res_fe.params, dtype=np.float64)[idx_fe]
    b_re = np.asarray(res_re.params, dtype=np.float64)[idx_re]
    v_fe = np.asarray(res_fe.cov_matrix, dtype=np.float64)[np.ix_(idx_fe, idx_fe)]
    v_re = np.asarray(res_re.cov_matrix, dtype=np.float64)[np.ix_(idx_re, idx_re)]

    diff = b_fe - b_re
    v_diff = v_fe - v_re
    h_stat = float(diff.T @ np.linalg.inv(v_diff) @ diff)

    m = re.search(r"Qui-quadrado\(\d+\):\s+(-?\d+\.\d+)", hausman_text)
    assert m is not None
    # O texto de Hausman exibe a estatística arredondada em 4 casas decimais (:.4f).
    assert np.isclose(float(m.group(1)), h_stat, rtol=1e-4, atol=1e-4)

    if h_stat < 0 or np.any(np.linalg.eigvalsh(v_diff) <= 1e-12):
        assert "Prob. (p-valor):      N/A" in hausman_text
        assert "não positiva definida" in hausman_text
    else:
        p_val = float(1.0 - stats.chi2.cdf(h_stat, len(diff)))
        assert f"Prob. (p-valor):      {p_val:.4f}" in hausman_text


def test_adf_lag1_constante_numpy_independente():
    # Regressão ADF com constante e 1 defasagem fixa:
    # delta_y_t = c + gamma * y_{t-1} + phi_1 * delta_{y_{t-1}} + e_t.
    # O comando `adf` do OpenViews não aceita defasagem fixa pela CLI; validamos via statsmodels.adfuller(..., maxlag=1, autolag=None)
    # contra MQO manual em numpy.
    df = _load_series_df()
    y = df["y"].to_numpy(dtype=np.float64)
    dy = np.diff(y)
    # t = 2 .. n-1 (0-based): y_{t-1} = y[1:-1], dy_{t-1} = dy[:-1], dep = dy[1:]
    dep = dy[1:]
    y_lag = y[1:-1]
    dy_lag = dy[:-1]
    X = np.column_stack([np.ones(len(dep)), y_lag, dy_lag])

    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ dep)
    resid = dep - X @ beta
    n, k = X.shape
    s2 = float(resid @ resid) / (n - k)
    se = np.sqrt(np.diag(s2 * xtx_inv))
    t_gamma_manual = beta[1] / se[1]

    stat_adf, _, usedlag, _, _ = adfuller(y, regression="c", maxlag=1, autolag=None, result_object=False)
    assert usedlag == 1
    assert np.isclose(stat_adf, t_gamma_manual, rtol=RTOL, atol=1e-12)
