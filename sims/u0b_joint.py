"""U0-B　聯合、條件分配與多變數變換的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u0b_joint.py
輸出：assets/fig/u0b-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. f(x,y) = 3x，0 < y < x < 1：邊際、條件期望、共變異數（半完成例題 6.1）
  2. X ~ Gamma(2,β)、Y ~ Exp(β)：U = X+Y、V = X/(X+Y)（完整例題）
  3. 階層模型 N ~ Poisson(10)、X | N ~ Bin(N, 0.3)（半完成例題 6.2）
  4. W = X/Y，X、Y 獨立 Exp(1)（練習 6）
  5. 兩個獨立標準常態的極座標（練習 7）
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
N = 200_000
HIST = dict(density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3, label="模擬直方圖")
CURVE = dict(color="#c0392b", lw=2.2, label="推導出的 pdf")


def ks_line(name, sample, cdf):
    p = stats.kstest(sample, cdf).pvalue
    print(f"  {name:<34s} KS 檢定 p 值 = {p:.3f}  {'✓ 符合' if p > 1e-3 else '✗ 不符合，推導可能有錯'}")


# ---------- 實驗 1：f(x,y) = 3x 在三角形上 ----------
print("實驗 1：f(x,y) = 3x，0 < y < x < 1（半完成例題 6.1）")
X = rng.uniform(size=N) ** (1 / 3)          # f_X(x) = 3x²，用逆轉換：F_X(x) = x³
Y = rng.uniform(size=N) * X                 # Y | X ~ U(0, X)
ks_line("Y 的邊際 CDF = (3y − y³)/2", Y, lambda y: (3 * np.clip(y, 0, 1) - np.clip(y, 0, 1) ** 3) / 2)
print(f"  E[Y]：模擬 {Y.mean():.4f}，理論 0.3750；Cov：模擬 {np.cov(X, Y)[0, 1]:.5f}，理論 {3/160:.5f}")

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
k = 2500
ax[0].scatter(X[:k], Y[:k], s=3, color="#2463a8", alpha=0.45)
ax[0].plot([0, 1, 1, 0], [0, 1, 0, 0], color="#333", lw=1)
ax[0].plot([0.7, 0.7], [0, 0.7], color="#c0392b", lw=3, label="x = 0.7：y 只能在 (0, 0.7)")
ax[0].plot([0.4, 1], [0.4, 0.4], color="#1e8449", lw=3, label="y = 0.4：x 在 (0.4, 1)")
ax[0].set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="x", ylabel="y", aspect="equal", title="支撐集合 0 < y < x < 1（點越右邊越密）")
ax[0].legend(loc="upper left", fontsize=9)
ax[1].hist(Y, bins=60, **HIST)
ys = np.linspace(0, 1, 300)
ax[1].plot(ys, 1.5 * (1 - ys ** 2), **{**CURVE, "label": r"$f_Y(y)=\frac{3}{2}(1-y^2)$"})
ax[1].set(xlim=(0, 1), xlabel="y", title="把每條水平線段積分，得到 Y 的邊際 pdf")
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "u0b-region.png")
plt.close(fig)

# ---------- 實驗 2：Gamma 與指數的和與比例 ----------
beta = 1.5
print(f"實驗 2：U = X+Y、V = X/(X+Y)（完整例題，β = {beta}）")
Xg = rng.gamma(2, beta, N)
Ye = rng.exponential(beta, N)
U, V = Xg + Ye, Xg / (Xg + Ye)
ks_line(f"U ~ Gamma(3, {beta})", U, stats.gamma(3, scale=beta).cdf)
ks_line("V ~ Beta(2, 1)", V, stats.beta(2, 1).cdf)
print(f"  Corr(U, V)：模擬 {np.corrcoef(U, V)[0, 1]:.4f}，理論 0（獨立）")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
us = np.linspace(0, 16, 300)
ax[0].hist(U[U < 16], bins=70, **HIST)
ax[0].plot(us, stats.gamma(3, scale=beta).pdf(us), **{**CURVE, "label": "Gamma(3, β)"})
ax[0].set(xlabel="u", title="U = X + Y")
ax[0].legend(fontsize=9)
vs = np.linspace(0, 1, 200)
ax[1].hist(V, bins=50, **HIST)
ax[1].plot(vs, 2 * vs, **{**CURVE, "label": "2v（Beta(2,1)）"})
ax[1].set(xlabel="v", title="V = X / (X + Y)")
ax[1].legend(fontsize=9, loc="upper left")
ax[2].scatter(U[:3000], V[:3000], s=3, alpha=0.35, color="#2463a8")
ax[2].set(xlabel="u", ylabel="v", xlim=(0, 16), title=f"U 和 V：相關係數 {np.corrcoef(U, V)[0, 1]:.3f}")
fig.tight_layout()
fig.savefig(OUT / "u0b-gammabeta.png")
plt.close(fig)

# ---------- 實驗 3：階層模型 ----------
print("實驗 3：N ~ Poisson(10)，X | N ~ Bin(N, 0.3)（半完成例題 6.2）")
Nn = rng.poisson(10, N)
Xh = rng.binomial(Nn, 0.3)
print(f"  E[X]：模擬 {Xh.mean():.4f}，理論 3；Var(X)：模擬 {Xh.var():.4f}，理論 3")
ks = np.arange(0, 13)
emp = np.array([np.mean(Xh == j) for j in ks])
print(f"  P(X = k) 和 Poisson(3) 最大差距：{np.max(np.abs(emp - stats.poisson(3).pmf(ks))):.4f}")
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.bar(ks, emp, color="#9ab8d8", edgecolor="white", label="模擬的 P(X = k)")
ax.plot(ks, stats.poisson(3).pmf(ks), "o", color="#c0392b", label="Poisson(3)")
ax.set(xlabel="購買人數 k", ylabel="機率", title="來客 Poisson(10)，每人以 0.3 購買：購買人數是 Poisson(3)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u0b-hier.png")
plt.close(fig)

# ---------- 實驗 4：W = X/Y ----------
print("實驗 4：W = X/Y，X、Y 獨立 Exp(1)（練習 6）")
W = rng.exponential(1, N) / rng.exponential(1, N)
ks_line("W 的 CDF = w/(1+w)", W, lambda w: np.clip(w, 0, None) / (1 + np.clip(w, 0, None)))

# ---------- 實驗 5：極座標 ----------
print("實驗 5：極座標（練習 7）")
Z1, Z2 = rng.standard_normal(N), rng.standard_normal(N)
R2 = Z1 ** 2 + Z2 ** 2
Th = np.mod(np.arctan2(Z2, Z1), 2 * np.pi)
ks_line("R² ~ χ²₂", R2, stats.chi2(2).cdf)
ks_line("Θ ~ U(0, 2π)", Th, stats.uniform(0, 2 * np.pi).cdf)
print(f"  Corr(R, Θ)：模擬 {np.corrcoef(np.sqrt(R2), Th)[0, 1]:.4f}")

print(f"\n圖已存到 {OUT}")
