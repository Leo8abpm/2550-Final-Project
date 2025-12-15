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

options(mc.cores = parallel::detectCores())
rstan_options(auto_write = TRUE)

set.seed(1234)

## 预编译 Stan 模型（只改这一行）
sm <- stan_model("12_8.stan")

## -----------------------------
## 1. 真值设定 + 协方差矩阵
## -----------------------------
mu <- c(3, 1, 2)  # (μ_Y, μ_X1, μ_X2)
sigma_Y  <- 2.2
sigma_X1 <- 1.5  
sigma_X2 <- 1.8
rho_YX1  <- 0.6
rho_YX2  <- 0.45
rho_X1X2 <- 0.2

Sigma <- matrix(c(
  sigma_Y^2,                   rho_YX1 * sigma_Y * sigma_X1, rho_YX2 * sigma_Y * sigma_X2,
  rho_YX1 * sigma_Y * sigma_X1, sigma_X1^2,                 rho_X1X2 * sigma_X1 * sigma_X2,
  rho_YX2 * sigma_Y * sigma_X2, rho_X1X2 * sigma_X1 * sigma_X2, sigma_X2^2
), nrow = 3, byrow = TRUE)

## inclusion 机制的“真值”
xi0_true <- -1    # α0
xi2_true <-  0.5  # α1 = ξ2（生成数据用）

## -----------------------------
## 2. 生成 trial data
## -----------------------------
N <- 1000
data_main <- mvrnorm(N, mu, Sigma)
df_main <- data.frame(
  Y  = data_main[, 1],
  X1 = data_main[, 2],
  X2 = data_main[, 3]
)

## -----------------------------
## 3. 生成 historical data + MNAR 机制
## -----------------------------
Nh_full <- 10000
data_hist_full <- mvrnorm(Nh_full, mu, Sigma)

df_hist_full <- data.frame(
  Y  = data_hist_full[, 1],
  X1 = data_hist_full[, 2],
  X2 = data_hist_full[, 3]
)

## M ~ Bernoulli(logit^{-1}(xi0_true + xi2_true * X2))
logit_p <- xi0_true + xi2_true * df_hist_full$X2
p       <- plogis(logit_p)
M       <- rbinom(Nh_full, 1, p)

df_hist_biased_withX2 <- df_hist_full[M == 1, c("Y", "X1", "X2")]
df_hist_biased        <- df_hist_full[M == 1, c("Y", "X1")]
names(df_hist_biased) <- c("Yh", "X1h")

Nh_target <- 5000
if (nrow(df_hist_biased) > Nh_target) {
  df_hist_biased        <- df_hist_biased[1:Nh_target, ]
  df_hist_biased_withX2 <- df_hist_biased_withX2[1:Nh_target, ]
}
Nh <- nrow(df_hist_biased)

cat("Historical (biased) sample size:", Nh, "\n\n")

## -----------------------------
## 4. 基于 trial 的样本矩估计
## -----------------------------
mu_X1_esti    <- mean(df_main$X1)                
mu_X2_esti    <- mean(df_main$X2)  
mu_Y_esti     <- mean(df_main$Y)
rho_X1X2_esti <- cor(df_main$X1, df_main$X2)  
sigma_X1_esti <- sd(df_main$X1)               
sigma_X2_esti <- sd(df_main$X2)

## -----------------------------
## 5. Gauss–Hermite 预计算
##    用来近似 E[π(X2)|Yh,X1h]
## -----------------------------
K <- 20
gh <- gauss.quad.prob(K, dist = "normal")  # nodes, weights for N(0,1)
z_nodes   <- gh$nodes
w_weights <- gh$weights

## 三元正态下 X2 | (Y,X1) 的条件分布参数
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

Yh    <- df_hist_biased$Yh
X1h   <- df_hist_biased$X1h

YX_cent <- cbind(Yh - mu[1], X1h - mu[2])   # Nh x 2
m_hist  <- mu[3] + as.numeric(YX_cent %*% beta_cond)  # Nh 维

## 把 m_i 和 GH 节点展开成 Nh x K 矩阵
m_mat  <- matrix(m_hist,   nrow = Nh, ncol = K)               # each row: m_i
z_mat  <- matrix(z_nodes,  nrow = Nh, ncol = K, byrow = TRUE) # each row: all nodes
x2_mat <- m_mat + sd_x2_cond * z_mat                          # X2 = m_i + sd * z_k

## -----------------------------
## 6. 给定“假定的” ξ2，计算 w_hist 的函数
## -----------------------------
compute_w_hist <- function(xi2_assumed, xi0_assumed = xi0_true) {
  # xi2_assumed: 分析时假定的 inclusion slope（敏感性参数）
  # xi0_assumed: 截距，先默认用真值，可以改成你想的值
  
  theta_mat <- xi0_assumed + xi2_assumed * x2_mat      # Nh x K
  pi_mat    <- plogis(theta_mat)                       # Nh x K
  
  # E[ pi(X2) | Yh, X1h ] ≈ sum_k w_k * pi(x2_{ik})
  E_pi_vec <- as.numeric(pi_mat %*% w_weights)         # Nh 维
  
  w_hist_raw <- 1 / E_pi_vec
  w_hist     <- w_hist_raw / mean(w_hist_raw)          # 归一化到均值 1
  return(w_hist)
}

## 先看一下基准（真值）下的权重情况
w_hist_base <- compute_w_hist(xi2_assumed = xi2_true)
cat("Range of E[1/pi(X2)]-based weights (baseline xi2_true):",
    range(w_hist_base), "\n\n")


## -----------------------------
## 7. 定义一个函数：给定 (xi2_assumed, alpha_power) 跑一次 Stan
## -----------------------------
run_one_fit <- function(xi2_assumed, alpha_power,
                        iter = 2000, chains = 1,
                        stan_file = "12_8.stan") {
  
  w_hist_sens <- compute_w_hist(xi2_assumed = xi2_assumed)
  
  stan_data <- list(
    N  = N,
    Y  = df_main$Y,
    X1 = df_main$X1,
    X2 = df_main$X2,
    
    Nh  = Nh,
    Yh  = df_hist_biased$Yh,
    X1h = df_hist_biased$X1h,
    
    w_hist = as.vector(w_hist_sens),
    alpha  = alpha_power,
    
    mu_X1    = mu_X1_esti,
    mu_X2    = mu_X2_esti,
    sigma_X1 = sigma_X1_esti,
    sigma_X2 = sigma_X2_esti,
    rho_X1X2 = rho_X1X2_esti
  )
  
  ## 这里用预编译好的 sm（只改这块）
  fit <- sampling(sm,
                  data   = stan_data,
                  iter   = iter,
                  chains = chains,
                  refresh = 0)
  
  summ <- summary(fit, pars = c("beta0", "beta1", "beta2", "sigma"))$summary
  
  out <- data.frame(
    xi2_assumed = xi2_assumed,
    alpha_power = alpha_power,
    beta0_mean  = summ["beta0", "mean"],
    beta1_mean  = summ["beta1", "mean"],
    beta2_mean  = summ["beta2", "mean"],
    sigma_mean  = summ["sigma", "mean"],
    beta0_sd    = summ["beta0", "sd"],
    beta1_sd    = summ["beta1", "sd"],
    beta2_sd    = summ["beta2", "sd"],
    sigma_sd    = summ["sigma", "sd"]
  )
  
  return(out)
}

## -----------------------------
## 8. 设定敏感性分析网格
##    - xi2_assumed: 分析时假定的 inclusion slope（敏感性参数）
##    - alpha_power: power prior 权重
## -----------------------------

xi2_grid    <- seq(0.1, 1.3, by = 0.2)    # 你可以按需要加宽/加细
alpha_grid  <- seq(0.1, 0.9, by = 0.2)

## 提醒：网格越细，Stan 拟合次数越多，耗时越长！
## 初次可以先用较粗的网格，或者 iter=1000, chains=1 先调试。

## -----------------------------
## 9. 循环跑 (xi2, alpha) 网格
## -----------------------------

results_list <- list()
idx <- 1

for (xi2_s in xi2_grid) {
  for (alpha_s in alpha_grid) {
    cat("Fitting model for xi2 =", xi2_s,
        ", alpha =", alpha_s, "...\n")
    
    res_ij <- run_one_fit(
      xi2_assumed = xi2_s,
      alpha_power = alpha_s,
      iter = 1500,      # 你可以改成 2000, 4000 等
      chains = 1,       # 想要更稳定可以改成 2 或 4
      stan_file = "12_8.stan"  # 这里虽然没用到，但保持不变
    )
    
    results_list[[idx]] <- res_ij
    idx <- idx + 1
  }
}

sens_res <- bind_rows(results_list)

saveRDS(sens_res, file = "sens_results_xi2_alpha.rds")

## -----------------------------
## 10. 图像展示：beta2 对 (xi2, alpha) 的敏感性
## -----------------------------

## (1) 热图：beta2_mean(xi2, alpha)
p_heat <- ggplot(sens_res,
                 aes(x = xi2_assumed,
                     y = alpha_power,
                     fill = beta2_mean)) +
  geom_tile() +
  labs(x = expression(hat(xi)[2] ~ "(assumed)"),
       y = expression(alpha ~ "(power)"),
       fill = expression(hat(beta)[2])) +
  scale_x_continuous(breaks = xi2_grid) +
  scale_y_continuous(breaks = alpha_grid) +
  theme_bw() +
  ggtitle(expression(paste("Sensitivity of ", hat(beta)[2],
                           " to ", xi[2], " and ", alpha)))

print(p_heat)

## (2) 线图：固定几个 alpha，看 beta2 随 xi2 变化
alpha_sel <- c(0.1, 0.5, 0.9)  # 选几条代表性的 alpha

p_line <- sens_res %>%
  filter(alpha_power %in% alpha_sel) %>%
  ggplot(aes(x = xi2_assumed,
             y = beta2_mean,
             color = factor(alpha_power),
             group = alpha_power)) +
  geom_line() +
  geom_point() +
  labs(x = expression(hat(xi)[2] ~ "(assumed)"),
       y = expression(hat(beta)[2]),
       color = expression(alpha)) +
  theme_bw() +
  ggtitle(expression(paste("Posterior mean of ", beta[2],
                           " under different ", alpha)))

print(p_line)
