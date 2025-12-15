library(MASS)
library(rstan)
library(loo)
library(bayesplot)
library(ggplot2)
library(dplyr)
library(mice)
library(statmod)
library(Matrix)
library(tidyr)

set.seed(1234)

## setting
mu <- c(3, 1, 2)  # (μ_Y, μ_X1, μ_X2)
sigma_Y  <- 2.2
sigma_X1 <- 1.5  
sigma_X2 <- 1.8
rho_YX1  <- 0.6
rho_YX2  <- 0.45
rho_X1X2 <- 0.2

Sigma <- matrix(c(
  sigma_Y^2,                 rho_YX1 * sigma_Y * sigma_X1, rho_YX2 * sigma_Y * sigma_X2,
  rho_YX1 * sigma_Y * sigma_X1, sigma_X1^2,                rho_X1X2 * sigma_X1 * sigma_X2,
  rho_YX2 * sigma_Y * sigma_X2, rho_X1X2 * sigma_X1 * sigma_X2, sigma_X2^2
), nrow = 3, byrow = TRUE)

## 
Sigma_YX <- Sigma[1, 2:3]           # Cov(Y, X1, X2)
Sigma_XX <- Sigma[2:3, 2:3]         # Cov(X1, X2)

Sigma_YX_mat <- matrix(Sigma_YX, nrow = 1)  # 1×2
Sigma_YX_t   <- t(Sigma_YX_mat)             # 2×1

beta_true   <- Sigma_YX_mat %*% solve(Sigma_XX)       # 1×2
sigma2_true <- Sigma[1, 1] - Sigma_YX_mat %*% solve(Sigma_XX) %*% Sigma_YX_t
beta0_true  <- mu[1] - beta_true %*% mu[2:3]
beta1_true  <- beta_true[1]
beta2_true  <- beta_true[2]
sigma_true  <- sqrt(sigma2_true)

cat(sprintf("True beta0 (Y~X1+X2) = %.4f\n", beta0_true))
cat(sprintf("True beta1          = %.4f\n", beta1_true))
cat(sprintf("True beta2          = %.4f\n", beta2_true))
cat(sprintf("True sigma          = %.4f\n\n", sigma_true))

## 2.trial data
N <- 1000
data_main <- mvrnorm(N, mu, Sigma)
df_main <- data.frame(
  Y  = data_main[, 1],
  X1 = data_main[, 2],
  X2 = data_main[, 3]
)

## 3.historical data 
## M ~ Bernoulli(logit^{-1}(α0 + α1 X2))
alpha_0 <- -1   
alpha_1 <-  0.5  

Nh_full <- 10000
data_hist_full <- mvrnorm(Nh_full, mu, Sigma)

df_hist_full <- data.frame(
  Y  = data_hist_full[, 1],
  X1 = data_hist_full[, 2],
  X2 = data_hist_full[, 3]
)

## missing / inclusion mechanism
logit_p <- alpha_0 + alpha_1 * df_hist_full$X2
p       <- 1 / (1 + exp(-logit_p))
M       <- rbinom(Nh_full, 1, p)

##
df_hist_biased_withX2 <- df_hist_full[M == 1, c("Y", "X1", "X2")]
df_hist_biased        <- df_hist_full[M == 1, c("Y", "X1")]

Nh <- 5000
if (nrow(df_hist_biased) > Nh) {
  df_hist_biased        <- df_hist_biased[1:Nh, ]
  df_hist_biased_withX2 <- df_hist_biased_withX2[1:Nh, ]
}

names(df_hist_biased) <- c("Yh", "X1h")

cat("Historical (biased) sample size:", nrow(df_hist_biased), "\n\n")

## 4.trial statistics
mu_X1_esti    <- mean(df_main$X1)                
mu_X2_esti    <- mean(df_main$X2)  
mu_Y_esti     <- mean(df_main$Y)
rho_X1X2_esti <- cor(df_main$X1, df_main$X2)  
sigma_X1_esti <- sd(df_main$X1)               
sigma_X2_esti <- sd(df_main$X2)

## 5. Gauss–Hermite
K <- 20
gh <- gauss.quad.prob(K, dist = "normal")  # nodes, weights for N(0,1)
z_nodes   <- gh$nodes
w_weights <- gh$weights

##
Sigma11     <- Sigma[1:2, 1:2]             # cov(Y, X1)
Sigma21     <- Sigma[3, 1:2, drop = FALSE] # cov(X2, (Y, X1)): 1x2
Sigma12     <- t(Sigma21)
Sigma22     <- Sigma[3, 3]

Sigma11_inv <- solve(Sigma11)

## var(X2 | Y, X1)
v_x2_cond  <- as.numeric(Sigma22 - Sigma21 %*% Sigma11_inv %*% Sigma12)
sd_x2_cond <- sqrt(v_x2_cond)

## m(y,x1) = μ_2 + β_cond %*% ((y,x1) - μ_{1:2})
beta_cond <- as.numeric(Sigma21 %*% Sigma11_inv)  # length 2

## m_i
Yh    <- df_hist_biased$Yh
X1h   <- df_hist_biased$X1h
Nh    <- length(Yh)

YX_cent <- cbind(Yh - mu[1], X1h - mu[2])   # Nh x 2
m_hist  <- mu[3] + as.numeric(YX_cent %*% beta_cond)

## GH E[pi(X2) | Yh, X1h]
m_mat  <- matrix(m_hist,   nrow = Nh, ncol = K)               # each row: m_i
z_mat  <- matrix(z_nodes,  nrow = Nh, ncol = K, byrow = TRUE) # each row: all nodes

x2_mat    <- m_mat + sd_x2_cond * z_mat                       # X2 = m_i + sd * z_k
theta_mat <- alpha_0 + alpha_1 * x2_mat                      
pi_mat    <- plogis(theta_mat)                              

## E[pi(X2) | Yh_i, X1h_i] ≈ sum_k w_k * pi(x2_{ik})
E_pi_vec <- as.numeric(pi_mat %*% w_weights)

summary(E_pi_vec)
cat("\nRange of E[pi(X2) | Yh,X1h]:", range(E_pi_vec), "\n\n")
w_hist_raw <- 1 / E_pi_vec
w_hist <- w_hist_raw / mean(w_hist_raw)

summary(w_hist)
cat("\nMean weight (should be 1):", mean(w_hist), "\n\n")

##    - trial:     lm(Y ~ X1)
##    - hist_unw:  lm(Yh ~ X1h)
##    - hist_w:    lm(Yh ~ X1h, weights = w_hist)

fit_trial_YX1    <- lm(Y  ~ X1, data = df_main)
fit_hist_unw_YX1 <- lm(Yh ~ X1h, data = df_hist_biased)
fit_hist_w_YX1   <- lm(Yh ~ X1h, data = df_hist_biased, weights = w_hist)

cat("Trial regression (Y ~ X1):\n")
print(summary(fit_trial_YX1))
cat("\nHistorical UNWEIGHTED regression (Yh ~ X1h):\n")
print(summary(fit_hist_unw_YX1))
cat("\nHistorical WEIGHTED regression (Yh ~ X1h, w):\n")
print(summary(fit_hist_w_YX1))

## ------------------------------------------------------------
coef_trial    <- coef(fit_trial_YX1)
coef_hist_unw <- coef(fit_hist_unw_YX1)
coef_hist_w   <- coef(fit_hist_w_YX1)

coef_comp <- rbind(
  trial        = c(beta0 = coef_trial[1],    beta1 = coef_trial[2]),
  hist_unw     = c(beta0 = coef_hist_unw[1], beta1 = coef_hist_unw[2]),
  hist_weight  = c(beta0 = coef_hist_w[1],   beta1 = coef_hist_w[2])
)

cat("\nCoefficient comparison (Y ~ X1):\n")
print(round(coef_comp, 4))

coef_diff <- sweep(coef_comp, 2, coef_comp["trial", ], FUN = "-")
cat("\nDifferences relative to trial:\n")
print(round(coef_diff, 4))

stan_data <- list(
  N = N,
  Y = df_main$Y,
  X1 = df_main$X1,
  X2 = df_main$X2,
  Nh = Nh,
  Yh = df_hist_biased$Yh,
  X1h = df_hist_biased$X1h,
  w_hist = as.vector(w_hist),
  alpha = 0.6,
  mu_X1 = mu_X1_esti,
  mu_X2 = mu_X2_esti,
  sigma_X1 = sigma_X1_esti,
  sigma_X2 = sigma_X2_esti,
  rho_X1X2 = rho_X1X2_esti
  #K = K,
  #z_nodes = z_nodes,
  #w_weights = w_weights,
  #xi0 = -1,
  #xi1 = 0.5
)

fit <- stan("12_8.stan",data = stan_data, iter = 2000, chains = 1)
print(fit, pars=c("beta0", "beta1", "beta2", "sigma"),digits= 7)
saveRDS(fit, file = "12_1.rds")
print(`12_1`, pars=c("beta0", "beta1", "beta2", "sigma"),digits= 7)