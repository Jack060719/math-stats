"""U9　概似比檢定的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u9_lrt.py
輸出：assets/fig/u9-wilks.png（講義用的圖），並在終端機印出數值檢查。

四個實驗：
  1. 完整例題：Λ 和 (1 + T²/(n−1))^(−n/2) 是否相等
  2. 常態平均數（σ 未知）：精確 t 檢定 vs Wilks 近似的型一錯誤率
  3. Poisson，n = 30：−2 ln Λ 的分配和 χ²₁ 比較（第 2 段的圖）
  4. 半完成例題和風格題的數字
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Heiti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

OUT = Path(__file__).resolve().parent.parent / "assets" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2027)
R = 200_000
chi1 = stats.chi2.isf(0.05, 1)


def lam_t(X, mu0):
    """回傳（Λ, T），X 的每一列是一組樣本。"""
    n = X.shape[1]
    m = X.mean(axis=1)
    s2h = ((X - m[:, None]) ** 2).mean(axis=1)
    s20 = ((X - mu0) ** 2).mean(axis=1)
    T = (m - mu0) / (np.sqrt(s2h * n / (n - 1)) / np.sqrt(n))
    return (s2h / s20) ** (n / 2), T


# ---------- 實驗 1 ----------
print("實驗 1：完整例題")
d = np.array([[10.4, 9.8, 10.9, 10.6, 10.2, 11.1]])
L, T = lam_t(d, 10)
print(f"  Λ = {L[0]:.5f}，T = {T[0]:.4f}，(1 + T²/5)^(−3) = {(1 + T[0] ** 2 / 5) ** -3:.5f}")
print(f"  t 檢定 p 值 {2 * stats.t.sf(abs(T[0]), 5):.4f}；Wilks：−2lnΛ = {-2 * np.log(L[0]):.3f}，p 值 {stats.chi2.sf(-2 * np.log(L[0]), 1):.4f}")
X = rng.normal(3, 2, (1000, 8))
L, T = lam_t(X, 3)
print(f"  隨機 1000 組 n = 8：|Λ − (1 + T²/7)^(−4)| 的最大值 {np.max(np.abs(L - (1 + T ** 2 / 7) ** -4)):.2e}")

# ---------- 實驗 2 ----------
print("實驗 2：H₀: μ = 0 成立，α = 0.05 的型一錯誤率")
for n in (6, 20, 50):
    X = rng.normal(0, 1, (R, n))
    L, T = lam_t(X, 0)
    exact = np.mean(np.abs(T) > stats.t.isf(0.025, n - 1))
    wilks = np.mean(-2 * np.log(L) > chi1)
    print(f"  n = {n:2d}：精確 t 檢定 {exact:.4f}，Wilks 近似 {wilks:.4f}")

# ---------- 實驗 3 ----------
print("實驗 3：Poisson，λ = 2，n = 30，−2 ln Λ 的分配")
n, lam0 = 30, 2.0
xb = rng.poisson(lam0, (R, n)).mean(axis=1)
with np.errstate(divide="ignore", invalid="ignore"):
    G = 2 * n * (np.where(xb > 0, xb * np.log(xb / lam0), 0) - (xb - lam0))
print(f"  P(−2lnΛ > 3.841) = {np.mean(G > chi1):.4f}（名目 0.05）")
print(f"  平均 {G.mean():.3f}（χ²₁ 的平均是 1），變異數 {G.var():.3f}（χ²₁ 是 2）")
fig, ax = plt.subplots(figsize=(8, 3.4))
g = np.linspace(0, 8, 400)
ecdf = np.searchsorted(np.sort(G), g, side="right") / len(G)
ax.step(g, ecdf, where="post", color="#2463a8", lw=1.4, label=r"模擬的 $-2\ln\Lambda$ 的累積分配")
ax.plot(g, stats.chi2.cdf(g, 1), color="#c0392b", lw=1.6, ls="--", label=r"$\chi^2_1$ 的累積分配")
ax.axvline(chi1, color="#999", lw=0.8)
ax.text(chi1 + 0.08, 0.3, "3.841", fontsize=9, color="#5f6670")
ax.set(xlabel=r"$-2\ln\Lambda$", ylabel="累積機率", ylim=(0, 1.02), title=r"Poisson（n = 30）在 $H_0$ 下的 $-2\ln\Lambda$")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "u9-wilks.png")
plt.close(fig)

# ---------- 實驗 4 ----------
print("實驗 4：例題的數字")
f = lambda u, n: 2 * n * (u - 1 - np.log(u))
print(f"  半完成例題 6.1：指數 n = 20，x̄ = 2.6，β₀ = 2：−2lnΛ = {f(1.3, 20):.3f}")
G2 = 60 * (2.6 * np.log(1.3) - 0.6)
print(f"  半完成例題 6.2：Poisson：−2lnΛ = {G2:.3f}，p 值 {stats.chi2.sf(G2, 1):.4f}；z = {0.6 / np.sqrt(2 / 30):.3f}")
G4 = 2 * (62 * np.log(1.24) + 38 * np.log(0.76))
print(f"  練習 4：硬幣 62/100：−2lnΛ = {G4:.3f}，p 值 {stats.chi2.sf(G4, 1):.4f}")
print(f"  風格題 1：指數 n = 25，x̄ = 2.9：−2lnΛ = {f(1.45, 25):.3f}")
# 指數 n = 20 的 Wilks 檢定實際水準
xbe = rng.exponential(2, (R, 20)).mean(axis=1)
print(f"  指數 n = 20 的 Wilks 檢定在 H₀ 下的拒絕率 {np.mean(f(xbe / 2, 20) > chi1):.4f}")

print(f"\n圖已存到 {OUT}")
