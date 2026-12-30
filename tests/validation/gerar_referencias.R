# Script auxiliar de validação externa (NÃO roda no pytest).
# Uso: Rscript validation/gerar_referencias.R
# Lê tests/validation/dados_validacao.csv e tests/validation/painel_validacao.csv
# e grava tests/validation/referencias_R.csv no formato longo (caso, parametro, valor).

suppressPackageStartupMessages({
  library(sandwich)
  library(lmtest)
  library(plm)
  library(urca)
})

dados <- read.csv("tests/validation/dados_validacao.csv", stringsAsFactors = FALSE)
painel <- read.csv("tests/validation/painel_validacao.csv", stringsAsFactors = FALSE)

rows <- list()
add_row <- function(caso, parametro, valor) {
  rows[[length(rows) + 1L]] <<- data.frame(
    caso = caso,
    parametro = parametro,
    valor = as.numeric(valor),
    stringsAsFactors = FALSE
  )
}

# 1. MQO (lm com intercepto padrão)
m_ols <- lm(y ~ x1 + x2, data = dados)
coefs <- coef(m_ols)
se_ols <- sqrt(diag(vcov(m_ols)))
for (nm in names(coefs)) {
  add_row("ols", paste0("coef_", nm), coefs[[nm]])
  add_row("ols", paste0("se_", nm), se_ols[[nm]])
}
add_row("ols", "r2", summary(m_ols)$r.squared)
add_row("ols", "adj_r2", summary(m_ols)$adj.r.squared)

# 2. White HC1 (sandwich::vcovHC com type = "HC1")
vc_hc1 <- sandwich::vcovHC(m_ols, type = "HC1")
se_hc1 <- sqrt(diag(vc_hc1))
for (nm in names(coefs)) {
  add_row("white_hc1", paste0("se_", nm), se_hc1[[nm]])
}

# 3. Newey-West (sandwich::NeweyWest com lag = floor(4*(n/100)^(2/9)), prewhite = FALSE, adjust = TRUE)
# Nota: adjust = TRUE aplica correção de amostra pequena n/(n-k) no R; statsmodels HAC não aplica.
n_obs <- nrow(dados)
lag_nw <- max(1L, as.integer(floor(4 * (n_obs / 100)^(2 / 9))))
vc_nw <- sandwich::NeweyWest(m_ols, lag = lag_nw, prewhite = FALSE, adjust = TRUE)
se_nw <- sqrt(diag(vc_nw))
for (nm in names(coefs)) {
  add_row("newey_west", paste0("se_", nm), se_nw[[nm]])
}

# 4. WLS (lm com weights = w)
m_wls <- lm(y ~ x1 + x2, data = dados, weights = w)
coefs_wls <- coef(m_wls)
se_wls <- sqrt(diag(vcov(m_wls)))
for (nm in names(coefs_wls)) {
  add_row("wls", paste0("coef_", nm), coefs_wls[[nm]])
  add_row("wls", paste0("se_", nm), se_wls[[nm]])
}

# 5. Painel FE (within) e RE (random), com vcovHC clusterizado por id
pdata <- plm::pdata.frame(painel, index = c("id", "ano"))
m_fe <- plm::plm(yp ~ xp1 + xp2, data = pdata, model = "within")
m_re <- plm::plm(yp ~ xp1 + xp2, data = pdata, model = "random")
vc_fe_cl <- plm::vcovHC(m_fe, method = "arellano", type = "HC1", cluster = "group")
se_fe_cl <- sqrt(diag(vc_fe_cl))
for (nm in names(coef(m_fe))) {
  add_row("panel_fe", paste0("coef_", nm), coef(m_fe)[[nm]])
  add_row("panel_fe", paste0("se_cluster_", nm), se_fe_cl[[nm]])
}
for (nm in names(coef(m_re))) {
  add_row("panel_re", paste0("coef_", nm), coef(m_re)[[nm]])
}

# 6. Teste de Hausman (plm::phtest)
ht <- plm::phtest(m_fe, m_re)
add_row("hausman", "chisq", ht$statistic[[1]])
add_row("hausman", "pvalue", ht$p.value[[1]])

# 7. ADF via urca::ur.df (type = "drift", lags = 1, selectlags = "Fixed")
# Corresponde ao teste ADF com constante ("c") e 1 defasagem fixa.
adf_r <- urca::ur.df(dados$y, type = "drift", lags = 1, selectlags = "Fixed")
add_row("adf_lag1", "stat_tau2", adf_r@teststat[1, 1])

out <- do.call(rbind, rows)
write.csv(out, "tests/validation/referencias_R.csv", row.names = FALSE)
cat("Gravado tests/validation/referencias_R.csv com", nrow(out), "linhas.\n")
