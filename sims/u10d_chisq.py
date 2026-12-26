"""U10-D　卡方檢定的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u10d_chisq.py
輸出：assets/fig/u10d-df.png（講義用的圖），並在終端機印出數值檢查。

四個實驗：
  1. Poisson 適合度檢定：估計 λ 後統計量的分配是 χ²(k−2) 不是 χ²(k−1)（第 2 段的圖）；對負二項資料的檢定力
  2. 期望次數太小：合併 vs 不合併的型一錯誤率
  3. 列聯表獨立性檢定的水準
  4. 例題的數字（用 scipy 核對）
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
R = 50_000


def pois_gof(X):
    """X 形狀 (R, n)。類別 0, 1, 2, 3, ≥4，λ 用 MLE，回傳 χ² 統計量。"""
    n = X.shape[1]
    lam = X.mean(axis=1)
    O = np.stack([(X == j).sum(1) for j in range(4)] + [(X >= 4).sum(1)], axis=1)
    p = np.stack([stats.poisson.pmf(j, lam) for j in range(4)], axis=1)
    p = np.column_stack([p, 1 - p.sum(1)])
    E = n * p
    return ((O - E) ** 2 / E).sum(1)


# ---------- 實驗 1 ----------
print("實驗 1：Poisson(λ = 2)，n = 100，5 類（0, 1, 2, 3, ≥4），λ 用資料估計")
C = pois_gof(rng.poisson(2, (R, 100)))
print(f"  統計量平均 {C.mean():.3f}（χ²₃ 平均 3，χ²₄ 平均 4）")
print(f"  用 df = 3 的拒絕率 {np.mean(C > stats.chi2.isf(0.05, 3)):.4f}；誤用 df = 4 的拒絕率 {np.mean(C > stats.chi2.isf(0.05, 4)):.4f}")
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(C, bins=np.linspace(0, 16, 65), density=True, color="#9ab8d8", edgecolor="white", label="模擬的 χ² 統計量")
g = np.linspace(0.05, 16, 300)
ax.plot(g, stats.chi2.pdf(g, 3), color="#c0392b", lw=2, label=r"$\chi^2_3$（k - 1 - m）")
ax.plot(g, stats.chi2.pdf(g, 4), color="#5f6670", lw=1.6, ls="--", label=r"$\chi^2_4$（k - 1，忘了減參數）")
ax.set(xlabel="χ² 統計量", ylabel="密度", title="估計 λ 後的 Poisson 適合度檢定統計量")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u10d-df.png")
plt.close(fig)
# 負二項：平均 2、變異數 4（r = 2, p = 0.5）
Xnb = rng.negative_binomial(2, 0.5, (R, 100))
print(f"  負二項（平均 {Xnb.mean():.2f}、變異數 {Xnb.var():.2f}）時的檢定力 {np.mean(pois_gof(Xnb) > stats.chi2.isf(0.05, 3)):.4f}")

# ---------- 實驗 2 ----------
print("實驗 2：機率 (0.45, 0.45, 0.06, 0.02, 0.02)，H₀ 成立；後三類合併成一類")
p0 = np.array([0.45, 0.45, 0.06, 0.02, 0.02])
for n in (40, 400):
    O = rng.multinomial(n, p0, 4 * R)
    E = n * p0
    raw = ((O - E) ** 2 / E).sum(1)
    Om = np.column_stack([O[:, :2], O[:, 2:].sum(1)])
    Em = np.append(E[:2], E[2:].sum())
    mer = ((Om - Em) ** 2 / Em).sum(1)
    r_raw = [np.mean(raw > stats.chi2.isf(a, 4)) for a in (0.05, 0.01)]
    r_mer = [np.mean(mer > stats.chi2.isf(a, 2)) for a in (0.05, 0.01)]
    print(f"  n = {n:3d}（最小期望 {E.min():.1f}）：不合併 α=0.05 → {r_raw[0]:.4f}、α=0.01 → {r_raw[1]:.4f}；"
          f"合併 α=0.05 → {r_mer[0]:.4f}、α=0.01 → {r_mer[1]:.4f}")

# ---------- 實驗 3 ----------
print("實驗 3：3 × 3 列聯表，兩變數獨立，n = 300")
pr, pc = np.array([0.3, 0.3, 0.4]), np.array([0.3, 0.4, 0.3])
rej = 0
R3 = 20_000
for _ in range(R3):
    T = rng.multinomial(300, np.outer(pr, pc).ravel()).reshape(3, 3)
    rej += stats.chi2_contingency(T, correction=False).pvalue < 0.05
print(f"  型一錯誤率 {rej / R3:.4f}（名目 0.05）")

# ---------- 實驗 4 ----------
print("實驗 4：例題")
Om = np.array([30, 36, 20, 14])
p = stats.poisson.pmf(np.arange(3), 1.22)
Em = 100 * np.append(p, 1 - p.sum())
chi = ((Om - Em) ** 2 / Em).sum()
print(f"  完整例題：E = {np.round(Em, 2)}，χ² = {chi:.3f}，p = {stats.chi2.sf(chi, 2):.4f}")
r = stats.chisquare([32, 25, 18, 45])
print(f"  半完成例題 6.1：χ² = {r.statistic:.3f}，p = {r.pvalue:.4f}")
r = stats.chi2_contingency([[180, 20], [140, 10], [150, 50]], correction=False)
print(f"  半完成例題 6.2：χ² = {r.statistic:.3f}，df = {r.dof}，p = {r.pvalue:.2e}")
r = stats.chi2_contingency([[54, 246], [36, 264]], correction=False)
print(f"  練習 6：χ² = {r.statistic:.4f}，z² = {2.058 ** 2:.4f}")
r = stats.chi2_contingency([[40, 35, 25], [30, 45, 25], [20, 30, 50]], correction=False)
print(f"  風格題 2：χ² = {r.statistic:.3f}，df = {r.dof}，p = {r.pvalue:.5f}")

print(f"\n圖已存到 {OUT}")
