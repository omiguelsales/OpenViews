"""Comparação opcional contra referências geradas em R (tests/validation/referencias_R.csv)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from openviews import engine

BASE_DIR = Path(__file__).resolve().parent
REF_CSV = BASE_DIR / "referencias_R.csv"

# Tolerâncias maiores explicitamente justificadas por convenções de amostra pequena/GL.
TOLERANCIAS_ESPECIAIS = {
    # sandwich::NeweyWest(..., adjust=TRUE) aplica correção n/(n-k); statsmodels HAC não.
    ("newey_west", "se_(Intercept)"): 5e-2,
    ("newey_west", "se_x1"): 5e-2,
    ("newey_west", "se_x2"): 5e-2,
    # Convenção de GL/cluster entre linearmodels e plm::vcovHC.
    ("panel_fe", "se_cluster_xp1"): 5e-2,
    ("panel_fe", "se_cluster_xp2"): 5e-2,
}


def test_comparacao_referencias_R():
    if not REF_CSV.exists():
        pytest.skip(
            "Arquivo tests/validation/referencias_R.csv não encontrado. "
            "Gere com: Rscript validation/gerar_referencias.R"
        )

    ref = pd.read_csv(REF_CSV)
    df_s = pd.read_csv(BASE_DIR / "dados_validacao.csv")
    df_s["data"] = pd.to_datetime(df_s["data"])
    df_s = df_s.set_index("data")

    df_p = pd.read_csv(BASE_DIR / "painel_validacao.csv")
    _, _, spec = engine.run(df_p, "panelset id ano")

    _, _, eq_ols = engine.run(df_s, "ls y c x1 x2")
    _, _, eq_hc1 = engine.run(df_s, "ls y c x1 x2 --white")
    _, _, eq_nw = engine.run(df_s, "ls y c x1 x2 --nw")
    _, _, eq_wls = engine.run(df_s, "ls y c x1 x2 --wls w")
    _, _, res_fe = engine.run(df_p, "panel yp xp1 xp2 --fe --cluster_entity", panel_spec=spec)
    _, _, res_re = engine.run(df_p, "panel yp c xp1 xp2 --re --unadjusted", panel_spec=spec)

    mapa_ov = {
        ("ols", "coef_(Intercept)"): eq_ols.params[0],
        ("ols", "coef_x1"): eq_ols.params[1],
        ("ols", "coef_x2"): eq_ols.params[2],
        ("ols", "se_(Intercept)"): eq_ols.bse[0],
        ("ols", "se_x1"): eq_ols.bse[1],
        ("ols", "se_x2"): eq_ols.bse[2],
        ("ols", "r2"): eq_ols.r2,
        ("ols", "adj_r2"): eq_ols.adj_r2,
        ("white_hc1", "se_(Intercept)"): eq_hc1.bse[0],
        ("white_hc1", "se_x1"): eq_hc1.bse[1],
        ("white_hc1", "se_x2"): eq_hc1.bse[2],
        ("newey_west", "se_(Intercept)"): eq_nw.bse[0],
        ("newey_west", "se_x1"): eq_nw.bse[1],
        ("newey_west", "se_x2"): eq_nw.bse[2],
        ("wls", "coef_(Intercept)"): eq_wls.params[0],
        ("wls", "coef_x1"): eq_wls.params[1],
        ("wls", "coef_x2"): eq_wls.params[2],
        ("wls", "se_(Intercept)"): eq_wls.bse[0],
        ("wls", "se_x1"): eq_wls.bse[1],
        ("wls", "se_x2"): eq_wls.bse[2],
        ("panel_fe", "coef_xp1"): res_fe.params[0],
        ("panel_fe", "coef_xp2"): res_fe.params[1],
        ("panel_fe", "se_cluster_xp1"): res_fe.bse[0],
        ("panel_fe", "se_cluster_xp2"): res_fe.bse[1],
        ("panel_re", "coef_xp1"): res_re.params[1],
        ("panel_re", "coef_xp2"): res_re.params[2],
    }

    divergencias = []
    for _, row in ref.iterrows():
        chave = (str(row["caso"]), str(row["parametro"]))
        if chave not in mapa_ov:
            continue
        val_ov = float(mapa_ov[chave])
        val_r = float(row["valor"])
        rtol = TOLERANCIAS_ESPECIAIS.get(chave, 1e-6)
        if not np.isclose(val_ov, val_r, rtol=rtol, atol=1e-10):
            divergencias.append(f"{chave}: OpenViews={val_ov:.8g}, R={val_r:.8g} (rtol={rtol})")

    assert not divergencias, "Divergências encontradas:\n" + "\n".join(divergencias)
