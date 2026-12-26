"""U5　估計量的評比與 Cramér-Rao 下界的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u5_crlb.py
輸出：assets/fig/u5-eff.png（講義用的圖），並在終端機印出數值檢查。

四個實驗：
  1. 常態 N(μ, 4)，n = 25：X̄ 和中位數的變異數 vs CRLB（風格題 1）
  2. Poisson：零的比例估計 e^(−λ) 的變異數、效率（完整例題）
  3. 幾何分配：X̄ 估計 1/p 達到 CRLB（半完成例題 6.2）
  4. U(0, θ)：(n+1)/n X(n) 的變異數「低於」套公式算的下界（支撐集合依賴 θ，定理不適用）
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Heiti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

OUT = Path(__file__).resolve().parent.parent / "assets" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2027)
R = 200_000

fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))

# ---------- 實驗 1 ----------
print("實驗 1：N(μ = 10, σ² = 4)，n = 25")
X = rng.normal(10, 2, (R, 25))
m, md = X.mean(axis=1), np.median(X, axis=1)
print(f"  CRLB = σ²/n = {4 / 25:.4f}")
print(f"  Var(X̄) = {m.var():.4f}；Var(中位數) = {md.var():.4f}（大樣本近似 πσ²/(2n) = {np.pi * 4 / 50:.4f}）")
print(f"  eff(中位數, X̄) = {m.var() / md.var():.3f}（理論 2/π = {2 / np.pi:.3f}）")
bins = np.linspace(8.4, 11.6, 120)
ax[0].hist(m, bins=bins, density=True, histtype="step", lw=2, color="#2463a8", label="樣本平均")
ax[0].hist(md, bins=bins, density=True, histtype="step", lw=2, color="#c0392b", label="樣本中位數")
ax[0].set(title="N(10, 4)、n = 25 的兩個不偏估計量", xlabel="估計值", ylabel="密度")
ax[0].legend()

# ---------- 實驗 2 ----------
print("實驗 2：Poisson，n = 20，用零的比例估計 e^(−λ)")
n = 20
lams = np.array([0.25, 0.5, 1, 1.5, 2, 3])
sim_eff = []
for lam in lams:
    Xp = rng.poisson(lam, (R, n))
    T = np.mean(Xp == 0, axis=1)
    crlb = lam * np.exp(-2 * lam) / n
    v = T.var()
    sim_eff.append(crlb / v)
    print(f"  λ = {lam:<4g}：E[T] = {T.mean():.4f}（e^(−λ) = {np.exp(-lam):.4f}），Var(T) = {v:.5f}"
          f"（理論 {np.exp(-lam) * (1 - np.exp(-lam)) / n:.5f}），CRLB = {crlb:.5f}，效率 {crlb / v:.3f}"
          f"（理論 {lam * np.exp(-lam) / (1 - np.exp(-lam)):.3f}）")
lg = np.linspace(0.01, 3.2, 200)
ax[1].plot(lg, lg * np.exp(-lg) / (1 - np.exp(-lg)), color="#2463a8", lw=2, label="理論效率")
ax[1].plot(lams, sim_eff, "o", color="#c0392b", label="模擬（n = 20）")
ax[1].set(title="零的比例估計 P(X = 0) 的效率", xlabel="λ", ylabel="CRLB ÷ Var(T)", ylim=(0, 1.05))
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "u5-eff.png")
plt.close(fig)

# ---------- 實驗 3 ----------
print("實驗 3：幾何分配 p = 0.25，n = 15，X̄ 估計 1/p = 4")
p, n = 0.25, 15
G = rng.geometric(p, (R, n)).mean(axis=1)
print(f"  E[X̄] = {G.mean():.4f}，Var(X̄) = {G.var():.4f}，CRLB (1−p)/(np²) = {(1 - p) / (n * p * p):.4f}")

# ---------- 實驗 4 ----------
print("實驗 4：U(0, θ = 5)，n = 10")
th, n = 5.0, 10
U = rng.uniform(0, th, (R, n))
est = (n + 1) / n * U.max(axis=1)
print(f"  Var((n+1)/n X(n)) = {est.var():.4f}（理論 θ²/(n(n+2)) = {th**2 / (n * (n + 2)):.4f}）")
print(f"  套公式的「下界」θ²/n = {th**2 / n:.4f}：變異數更小，因為支撐集合依賴 θ，CRLB 不適用")

print(f"\n圖已存到 {OUT}")
