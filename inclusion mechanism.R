library(MASS)
library(rstan)
library(loo)
library(bayesplot)
library(ggplot2)
library(dplyr)
library(mice)
library(statmod)
library(Matrix)

set.seed(123)

# Set paras
#mu <- c(5, 2, 3)  # (μ_Y, μ_X1, μ_X2)
#sigma_Y <- 1.5
#sigma_X1 <- 2
#sigma_X2 <- 2.5
#rho_YX1 <- 0.5
#rho_YX2 <- 0.3
#rho_X1X2 <- 0.4

mu <- c(3, 1, 2)  # (μ_Y, μ_X1, μ_X2)
sigma_Y <- 2.2
sigma_X1 <- 1.5  
sigma_X2 <- 1.8
rho_YX1 <- 0.6
rho_YX2 <- 0.45
rho_X1X2 <- 0.2

# Sigma matrix
Sigma <- matrix(c(
  sigma_Y^2, rho_YX1 * sigma_Y * sigma_X1, rho_YX2 * sigma_Y * sigma_X2,
  rho_YX1 * sigma_Y * sigma_X1, sigma_X1^2, rho_X1X2 * sigma_X1 * sigma_X2,
  rho_YX2 * sigma_Y * sigma_X2, rho_X1X2 * sigma_X1 * sigma_X2, sigma_X2^2
), nrow=3, byrow=TRUE)

# Generate D
N <- 1000
data_main <- mvrnorm(N, mu, Sigma)
df_main <- data.frame(Y = data_main[,1], X1 = data_main[,2], X2 = data_main[,3])

# Generate Dh
#mu_hist <- mu[1:2]  
#Sigma_hist <- Sigma[1:2, 1:2]  
Nh <- 5000

data_hist <- mvrnorm(Nh, mu, Sigma)
df_hist<-data.frame(Yh = data_hist[,1], X1h = data_hist[,2])

# Generate Dh_shift
# ---- Missing mechanism parameters ----
alpha_0 <- -1   
alpha_1 <- 0.5  

# ---- Generate candidate full historical data ----
Nh_full <- 10000 

data_hist_full <- mvrnorm(Nh_full, mu, Sigma)
df_hist_full <- data.frame(Y = data_hist_full[,1],
                           X1 = data_hist_full[,2],
                           X2 = data_hist_full[,3])

# ---- Generate missing indicator ----
logit_p <- alpha_0 + alpha_1 * df_hist_full$X2
p <- 1 / (1 + exp(-logit_p))
M <- rbinom(Nh_full, 1, p)

# ---- Select observations where M = 1 ----
df_hist_biased <- df_hist_full[M == 1, c("Y", "X1")]
df_hist_biased_withX2 <- df_hist_full[M == 1, c("Y", "X1", "X2")]

Nh <- 5000
if(nrow(df_hist_biased) > Nh){
  df_hist_biased <- df_hist_biased[1:Nh, ]
}

names(df_hist_biased) <- c("Yh", "X1h")

#df_hist <-df_hist_biased

# Compute the statistics in D that we need to construct gamma
mu_X1_esti <- mean(df_main[, "X1"])                
mu_X2_esti <- mean(df_main[, "X2"])  
mu_Y_esti <- mean(df_main[,"Y"])
rho_X1X2_esti <- cor(df_main[, "X1"], df_main[, "X2"])  
sigma_X1_esti <- sd(df_main[, "X1"])               
sigma_X2_esti <- sd(df_main[, "X2"])

a0 <-0.6
alpha_h <- rep(a0, nrow(df_hist_biased))
dataforstan_S <- list(
  N = nrow(df_main),
  Y = df_main$Y,
  X1 = df_main$X1,
  X2 = df_main$X2,
  Nh = nrow(df_hist_biased),
  Yh = df_hist_biased$Yh,
  X1h = df_hist_biased$X1h,
  #alpha_h = alpha_h2,
  alpha_h = alpha_h,
  mu_X1 = mu_X1_esti,
  mu_X2 = mu_X2_esti,
  #mu_Y = mu_Y_esti,
  sigma_X1 = sigma_X1_esti,
  sigma_X2 = sigma_X2_esti,
  rho = rho_X1X2_esti
)

fit_S <- stan("power_S.stan",data = dataforstan_S, iter = 2000, chains = 1)
print(fit_S, pars=c("beta0", "beta1", "beta2", "sigma"),digits= 7)

dataforstan <- list(
  N = nrow(df_main),
  Y = df_main$Y,
  X1 = df_main$X1,
  X2 = df_main$X2,
  Nh = nrow(df_hist_biased),
  Yh = df_hist_biased$Yh,
  X1h = df_hist_biased$X1h,
  #alpha_h = alpha_h2,
  alpha = 0.5,
  mu_X1 = mu_X1_esti,
  mu_X2 = mu_X2_esti,
  mu_Y = mu_Y_esti,
  sigma_X1 = sigma_X1_esti,
  sigma_X2 = sigma_X2_esti,
  rho_X1X2 = rho_X1X2_esti,
  xi0=-1,
  xi1=0.5,
  eps= 1e-6 ###
)

K <- 30L
gh  <- statmod::gauss.quad(K, kind = "hermite")
gh_nodes   <- as.vector(gh$nodes)
gh_weights <- as.vector(gh$weights)
dataforstan_3 <- list(
  N = nrow(df_main),
  Y = df_main$Y,
  X1 = df_main$X1,
  X2 = df_main$X2,
  Nh = nrow(df_hist_biased),
  Yh = df_hist_biased$Yh,
  X1h = df_hist_biased$X1h,
  #alpha_h = alpha_h2,
  alphaY = 0.5,
  mu_X1 = mu_X1_esti,
  mu_X2 = mu_X2_esti,
  sigma_X1 = sigma_X1_esti,
  sigma_X2 = sigma_X2_esti,
  rho = rho_X1X2_esti,
  m0_beta2h = mu_X2_esti,
  s0_beta2h = sigma_X2_esti,
  K=K,
  gh_nodes = gh_nodes,
  gh_weights = gh_weights
)

fit_margin <- stan("power_marginbeta2.stan",data = dataforstan_3, iter = 2000, chains = 1)
print(fit_margin, pars=c("beta0", "beta1", "beta2", "sigma"),digits= 7)

K <- 30
gh <- statmod::gauss.quad.prob(K, dist="normal")
dataforstan1 <- list(
  N = nrow(df_main),
  Y = df_main$Y,
  X1 = df_main$X1,
  X2 = df_main$X2,
  Nh = nrow(df_hist_biased),
  Yh = df_hist_biased$Yh,
  X1h = df_hist_biased$X1h,
  #alpha_h = alpha_h2,
  alpha = 0.5,
  mu_X1 = mu_X1_esti,
  mu_X2 = mu_X2_esti,
  mu_Y = mu_Y_esti,
  sigma_X1 = sigma_X1_esti,
  sigma_X2 = sigma_X2_esti,
  rho_X1X2 = rho_X1X2_esti,
  xi0=-1,
  xi1=0.5,
  K=K,
  gh_nodes_std = as.vector(gh$nodes),
  gh_weights_std = as.vector(gh$weights),
  kappa = 0.5,
  use_ratio = 0 
)
fit_xi2not0 <- stan("power_IPW3.stan",data = dataforstan1, iter = 2000, chains = 1)
fit_standard <- stan("model_standard.stan", 
                     data = list(N = N, Y = df_main$Y, X1 = df_main$X1, X2 = df_main$X2),
                     iter = 2000, chains = 2)
#saveRDS(fit_xi2not0, file = "fit_xi2_03.rds")
print(fit_xi2not0, pars=c("beta0", "beta1", "beta2", "sigma"),digits= 7)
print(fit_standard, pars=c("beta0", "beta1", "beta2", "sigma"),digits= 7)
# computing real paras for comparison
Sigma_YY <- Sigma[1, 1]
Sigma_YX <- Sigma[1, 2:3]           # Cov(Y, X1, X2)
Sigma_XX <- Sigma[2:3, 2:3]         # Cov(X1, X2)

Sigma_YX_mat <- matrix(Sigma_YX, nrow = 1)  # 1×2
Sigma_YX_t <- t(Sigma_YX_mat)              # 2×1

beta_true <- Sigma_YX_mat %*% solve(Sigma_XX)       # 1×2
sigma2_true <- Sigma[1,1] - Sigma_YX_mat %*% solve(Sigma_XX) %*% Sigma_YX_t
beta0_true <- mu[1] - beta_true %*% mu[2:3]
beta1_true <- beta_true[1]
beta2_true <- beta_true[2]
sigma_true <- sqrt(sigma2_true)

cat(sprintf("True beta0 = %.4f\n", beta0_true))
cat(sprintf("True beta1 = %.4f\n", beta1_true))
cat(sprintf("True beta2 = %.4f\n", beta2_true))
cat(sprintf("True sigma = %.4f\n", sigma_true))

######## 1) pilot 
post <- rstan::extract(fit_xi2not0)
theta_hat <- c(mean(post$beta0), mean(post$beta1),
               mean(post$beta2), mean(post$sigma))

# GH 
gh_nodes   <- gh$nodes
gh_weights <- gh$weights

######## 2) 
compute_Qi <- function(theta_hat, Yh, X1h,
                       gh_nodes, gh_weights,
                       mu_X1, mu_X2, sigma_X1, sigma_X2, rho_X1X2,
                       xi0, xi1) {
  beta0 <- theta_hat[1]; beta1 <- theta_hat[2]
  beta2 <- theta_hat[3]; sigma <- theta_hat[4]
  Nh <- length(Yh); K <- length(gh_nodes)
  
  # ---- 
  s <- sum(gh_weights)
  if (abs(s - 1) < 1e-6) {
    w_norm <- gh_weights
  } else if (abs(s - sqrt(pi)) < 1e-6) {
    w_norm <- gh_weights / sqrt(pi)
  } else {
    w_norm <- gh_weights / s
  }
  
  # ---- 
  var_Y_full <- beta1^2 * sigma_X1^2 + beta2^2 * sigma_X2^2 +
    2 * beta1 * beta2 * rho_X1X2 * sigma_X1 * sigma_X2 + sigma^2
  mu_Y_model <- beta0 + beta1 * mu_X1 + beta2 * mu_X2
  
  Sigma_XX <- matrix(c(
    var_Y_full,
    beta1 * sigma_X1^2 + beta2 * rho_X1X2 * sigma_X1 * sigma_X2,
    beta1 * sigma_X1^2 + beta2 * rho_X1X2 * sigma_X1 * sigma_X2,
    sigma_X1^2
  ), 2, 2, byrow = TRUE)
  inv_Sigma_XX <- solve(Sigma_XX)
  
  Sigma_X2X <- c(
    beta1 * rho_X1X2 * sigma_X1 * sigma_X2 + beta2 * sigma_X2^2,
    rho_X1X2 * sigma_X1 * sigma_X2
  )
  
  coef_vec <- as.numeric(Sigma_X2X %*% inv_Sigma_XX)
  delta1 <- coef_vec[1]; delta2 <- coef_vec[2]
  delta0 <- mu_X2 - delta1 * mu_Y_model - delta2 * mu_X1
  
  v_post <- as.numeric(sigma_X2^2 - Sigma_X2X %*% inv_Sigma_XX %*% Sigma_X2X)
  v_post <- max(v_post, 1e-12)
  scale  <- sqrt(2 * v_post)
  
  Qmat <- matrix(0, Nh, 4)
  
  for (i in seq_len(Nh)) {
    m <- delta0 + delta1 * Yh[i] + delta2 * X1h[i]
    v <- v_post
    
    ##
    resid_bar <- Yh[i] - (beta0 + beta1 * X1h[i] + beta2 * m)
    T_b0 <- resid_bar
    T_b1 <- X1h[i] * resid_bar
    T_b2 <- Yh[i] * m - (beta0 + beta1 * X1h[i]) * m - beta2 * (m*m + v)
    
    ## 
    Es_sigma <- -1 / sigma + (resid_bar^2 + (beta2^2) * v) / (sigma^3)
    
    ## 
    Epi <- 0
    for (k in seq_len(K)) {
      x2k <- m + scale * gh_nodes[k]
      Epi <- Epi + w_norm[k] * plogis(xi0 + xi1 * x2k)
    }
    Epi <- max(Epi, 1e-8)
    
    Qmat[i, ] <- c(T_b0, T_b1, T_b2, Es_sigma) / Epi
  }
  Qmat
}

# 
Qmat <- compute_Qi(
  theta_hat,
  Yh = df_hist_biased$Yh,
  X1h = df_hist_biased$X1h,
  gh_nodes = gh_nodes,
  gh_weights = gh_weights,
  mu_X1 = mu_X1_esti, mu_X2 = mu_X2_esti,
  sigma_X1 = sigma_X1_esti, sigma_X2 = sigma_X2_esti, rho_X1X2 = rho_X1X2_esti,
  xi0 = -1, xi1 = 0.5
)

######## 3) 
B_hat <- stats::cov(Qmat)
eps <- 1e-6
B_hat_reg <- B_hat + eps * diag(ncol(B_hat))
R <- chol(B_hat_reg)             
R_inv <- solve(R)                

cat("B_hat_reg:\n"); print(B_hat_reg)
cat("R_inv:\n"); print(R_inv)

# 
Qtilde <- Qmat %*% R_inv
round(cov(Qtilde), 3)
colMeans(Qtilde)

######## 4) 
dataforstan2 <- list(
  N = nrow(df_main),
  Y = df_main$Y,
  X1 = df_main$X1,
  X2 = df_main$X2,
  Nh = nrow(df_hist_biased),
  Yh = df_hist_biased$Yh,
  X1h = df_hist_biased$X1h,
  alpha = 0.5,
  mu_X1 = mu_X1_esti,
  mu_X2 = mu_X2_esti,
  mu_Y  = mu_Y_esti,
  sigma_X1 = sigma_X1_esti,
  sigma_X2 = sigma_X2_esti,
  rho_X1X2 = rho_X1X2_esti,
  xi0 = -1,
  xi1 = 0.5,
  K = length(gh_nodes),
  gh_nodes_std   = as.vector(gh_nodes),
  gh_weights_std = as.vector(gh_weights),  
  R_inv = unname(R_inv),
  kappa = 0.5,
  use_ratio = 0
)


fit_xi2not0_final <- stan("power_IPW4.stan",data = dataforstan2, iter = 2000, chains = 1)
print(fit_xi2not0_final, pars=c("beta0", "beta1", "beta2", "sigma"),digits= 7)