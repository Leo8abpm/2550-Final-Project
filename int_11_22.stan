functions {

  // Log-likelihood for a single historical observation (y, x1)
  // with X2h integrated out using Gaussian quadrature.
  //
  //  L_i(y, x1) = ∫ p(y | x1, x2; β, σ)
  //                    * π(x2; ξ)
  //                    * p_T(x2 | x1) dx2
  //
  // where p_T(x2 | x1) is the conditional Normal distribution
  // implied by (X1, X2) in the trial data.
  //
  // Quadrature is performed on Z ~ N(0,1):
  //   X2 = m2 + s2 * Z
  //   E[g(Z)] ≈ sum_k w_k * g(z_k)
  //
  // Note: the inclusion mechanism π(x2) is *inside* the integral.
  // Importance sampling at the (Y, X1) level is implemented
  // in the model block via external weights w_hist.
  real log_hist_lik_one(
      real y, real x1,
      real beta0, real beta1, real beta2, real sigma,
      real xi0, real xi1,
      real mu_X1, real mu_X2,
      real sigma_X1, real sigma_X2,
      real rho,
      int K, vector z_nodes, vector w_weights) {

    // Conditional mean and variance of X2 | X1 = x1
    // under the trial joint Normal model.
    real m2 = mu_X2 + rho * sigma_X2 / sigma_X1 * (x1 - mu_X1);
    real v2 = square(sigma_X2) * (1 - square(rho));
    real s2 = sqrt(v2);

    vector[K] log_terms;

    for (k in 1:K) {
      real z  = z_nodes[k];
      real w  = w_weights[k];
      real x2 = m2 + s2 * z;

      // Outcome model Y | X1, X2
      real mu_y  = beta0 + beta1 * x1 + beta2 * x2;
      real log_y = normal_lpdf(y | mu_y, sigma);

      // Selection mechanism π(x2) = logistic(xi0 + xi1 * x2)
      real log_pi = bernoulli_logit_lpmf(1 | xi0 + xi1 * x2);

      // Gauss–Hermite weight enters as log(w)
      log_terms[k] = log(w) + log_y + log_pi;
    }

    // Numerically stable log-sum-exp:
    // log( sum_k w_k * p(y | x1, x2_k) * π(x2_k) )
    {
      real max_log = max(log_terms);
      real sum_exp = 0;
      for (k in 1:K)
        sum_exp += exp(log_terms[k] - max_log);
      return max_log + log(sum_exp);
    }
  }
}


data {
  // ---- Trial data ----
  int<lower=0> N;
  vector[N] Y;
  vector[N] X1;
  vector[N] X2;

  // ---- Historical data (X2h latent) ----
  int<lower=0> Nh;
  vector[Nh] Yh;
  vector[Nh] X1h;

  // ---- Importance-sampling weights for historical observations ----
  // Typically w_hist[i] ∝ 1 / E[π(X2) | Yh[i], X1h[i]],
  // computed in R via Gauss–Hermite or Monte Carlo,
  // and optionally rescaled to have mean 1.
  vector<lower=0>[Nh] w_hist;

  // ---- Single global power prior weight (0 ≤ alpha ≤ 1) ----
  real<lower=0, upper=1> alpha;

  // ---- Known moments of (X1, X2) from trial data ----
  real mu_X1;
  real mu_X2;
  real<lower=0> sigma_X1;
  real<lower=0> sigma_X2;
  real<lower=-1, upper=1> rho;

  // ---- Gaussian quadrature nodes for Z ~ N(0,1) ----
  int<lower=1> K;
  vector[K] z_nodes;
  vector[K] w_weights;

  // ---- Fixed selection mechanism parameters (sensitivity parameters) ----
  // π(x2) = logistic(xi0 + xi1 * x2)
  // These are NOT estimated, but supplied from R as known values.
  real xi0;
  real xi1;
}


parameters {
  // Regression model parameters for Y | X1, X2
  real beta0;
  real beta1;
  real beta2;
  real<lower=0> sigma;
}


model {

  // ---- Priors (modifiable) ----
  beta0 ~ normal(0, 10);
  beta1 ~ normal(0, 5);
  beta2 ~ normal(0, 5);
  sigma ~ student_t(3, 0, 2.5);

  // ---- Trial likelihood ----
  for (n in 1:N) {
    real mu_y = beta0 + beta1 * X1[n] + beta2 * X2[n];
    Y[n] ~ normal(mu_y, sigma);
  }

  // ---- Historical likelihood with integrated-out X2h
  //      and external IS weights w_hist ----
  for (i in 1:Nh) {
    target += alpha * w_hist[i] * log_hist_lik_one(
      Yh[i], X1h[i],
      beta0, beta1, beta2, sigma,
      xi0, xi1,
      mu_X1, mu_X2, sigma_X1, sigma_X2, rho,
      K, z_nodes, w_weights
    );
  }
}
