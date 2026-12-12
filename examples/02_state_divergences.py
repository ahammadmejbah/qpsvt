"""Divergences between two quantum states when sigma is singular (no inverse is formed)."""
import qpsvt
from qpsvt import divergences as D

rho, sigma = qpsvt.datasets.random_state_pair(n=6, rank_rho=2, rank_sigma=4, seed=5, nested=True)
print("D_max(rho || sigma)      =", D.dmax(rho, sigma))
print("D_max(sigma || rho)      =", D.dmax(sigma, rho), "(supp sigma not inside supp rho)")
print("geometric Renyi, a = 1/2 =", D.geometric_renyi(rho, sigma, 0.5))

exact = D.geometric_renyi_quasi(rho, sigma, 0.5)
for d in (10, 40, 160):
    est = D.geometric_renyi_quasi(rho, sigma, 0.5, method="qsvt", degree=d)
    print(f"QSVT, degree {d:>3}: Q_1/2 = {est:.6f}   error {abs(est - exact):.2e}")
