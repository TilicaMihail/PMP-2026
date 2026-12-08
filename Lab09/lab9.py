import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az

rng = np.random.default_rng(42)

x = rng.uniform(0, 20, size=100)
noise = rng.normal(0, 1000, size=100)

y = 3000 + 500 * x + noise

plt.scatter(x, y)
plt.show()

with pm.Model() as model:

    alpha = pm.Normal("alpha", mu=0, sigma=10000)
    beta = pm.Normal("beta", mu=0, sigma=1000)
    sigma = pm.HalfNormal("sigma", sigma=3000)

    mu = alpha + beta * x

    y_obs = pm.Normal("y_obs", mu=mu,
                      sigma=sigma, observed=y)

    idata = pm.sample(draws=2000, tune=1000,
                      chains=4, cores=1,
                      target_accept=0.9,
                      random_seed=42)

print(az.summary(idata, hdi_prob=0.95))