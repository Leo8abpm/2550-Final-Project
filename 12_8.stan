data {
  int<lower=0> N;             
  vector[N] Y;                
  vector[N] X1;               
  vector[N] X2;               

  int<lower=0> Nh;
  vector[Nh] Yh;  
  vector[Nh] X1h;
  
  vector<lower=0>[Nh] w_hist;
  real<lower=0, upper=1> alpha; 

  real mu_X1;
  real mu_X2;
  real<lower=0> sigma_X1;
  real<lower=0> sigma_X2;
  real<lower=-1, upper=1> rho_X1X2;
}

parameters {
  real beta0;
  real beta1;
  real beta2;
  real<lower=0> sigma;
}

transformed parameters {
  real gamma0 = beta0 + beta2 * mu_X2 - beta2 * rho_X1X2 * (sigma_X2 / sigma_X1) * mu_X1;
  real gamma1 = beta1 + beta2 * rho_X1X2 * (sigma_X2 / sigma_X1);

  real<lower=0> sigma_Y_given_X1h = sqrt(sigma^2 + beta2^2 * sigma_X2^2 * (1 - rho_X1X2^2));
}

model {
  
  beta0 ~ normal(0, 10);
  beta1 ~ normal(0, 10);
  beta2 ~ normal(0, 10);
  sigma ~ cauchy(0, 2);

  Y ~ normal(beta0 + beta1 * X1 + beta2 * X2, sigma);

  for (i in 1:Nh) {
    target += alpha * w_hist[i] *
      normal_lpdf(Yh[i] | gamma0 + gamma1 * X1h[i], sigma_Y_given_X1h);
  }
}

