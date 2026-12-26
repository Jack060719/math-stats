"""U7　假設檢定基礎的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u7_testing.py
輸出：assets/fig/u7-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. 完整例題：左尾 z 檢定的型一錯誤率、檢定力、樣本數（第 2 段的圖）
  2. p 值的分配：H₀ 成立時均勻，H₁ 成立時集中在 0（第 9 段的圖）
  3. t 檢定：常態母體的型一錯誤率；指數母體（偏斜）時的型一錯誤率
  4. 比例檢定：標準誤用 p₀ 和用 p̂ 的型一錯誤率比較（半完成例題 6.2）
  5. 二項的精確檢定、離散檢定的 α（練習 6、練習 9）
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
z05 = stats.norm.isf(0.05)

# ---------- 實驗 1 ----------
print("實驗 1：H₀: μ = 500 vs H₁: μ < 500，σ = 4，α = 0.05")


def power(mu, n):
    c = 500 - z05 * 4 / np.sqrt(n)
    return stats.norm.cdf((c - mu) / (4 / np.sqrt(n)))


for n in (16, 44):
    c = 500 - z05 * 4 / np.sqrt(n)
    for mu in (500, 498, 497):
        sim = np.mean(rng.normal(mu, 4 / np.sqrt(n), R) < c)  # 直接抽 X̄
        print(f"  n = {n}，μ = {mu}：拒絕率 模擬 {sim:.4f}，理論 {power(mu, n):.4f}")
fig, ax = plt.subplots(figsize=(8, 3.6))
mus = np.linspace(495, 501, 300)
for n, c in [(16, "#2463a8"), (44, "#c0392b")]:
    ax.plot(mus, power(mus, n), color=c, lw=2, label=f"n = {n}")
ax.axhline(0.05, color="#5f6670", ls=":", lw=1)
ax.axvline(500, color="#5f6670", ls=":", lw=1)
ax.axvline(498, color="#5f6670", ls="--", lw=0.8)
ax.text(500.05, 0.08, "α = 0.05", fontsize=9, color="#5f6670")
ax.set(xlabel="真正的 μ", ylabel=r"拒絕 $H_0$ 的機率", title="左尾 z 檢定的檢定力函數", ylim=(0, 1.02))
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u7-power.png")
plt.close(fig)

# ---------- 實驗 2 ----------
print("實驗 2：p 值的分配（右尾 z 檢定，n = 25，σ = 1）")
xb0 = rng.normal(0, 1 / 5, R)
xb1 = rng.normal(0.4, 1 / 5, R)
p0, p1 = stats.norm.sf(xb0 * 5), stats.norm.sf(xb1 * 5)
print(f"  H₀ 成立：P(p ≤ 0.05) = {np.mean(p0 <= 0.05):.4f}，P(p ≤ 0.5) = {np.mean(p0 <= 0.5):.4f}（均勻分配）")
print(f"  H₁（μ = 0.4）：P(p ≤ 0.05) = {np.mean(p1 <= 0.05):.4f}（檢定力，理論 {stats.norm.sf(z05 - 2):.4f}）")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
for a, pv, ttl in zip(ax, [p0, p1], [r"$H_0$ 成立", r"$H_1$ 成立（μ = 0.4）"]):
    a.hist(pv, bins=40, range=(0, 1), density=True, color="#9ab8d8", edgecolor="white")
    a.axvline(0.05, color="#c0392b", lw=1)
    a.set(title=f"{ttl}：p 值的分配", xlabel="p 值")
ax[0].set_ylabel("密度")
fig.tight_layout()
fig.savefig(OUT / "u7-pval.png")
plt.close(fig)

# ---------- 實驗 3 ----------
print("實驗 3：雙尾 t 檢定（n = 12，α = 0.05）的型一錯誤率")
for name, X, mu in [("常態", rng.normal(10, 1.2, (R, 12)), 10), ("指數（偏斜）", rng.exponential(10, (R, 12)), 10)]:
    t = (X.mean(axis=1) - mu) / (X.std(axis=1, ddof=1) / np.sqrt(12))
    print(f"  {name}：{np.mean(np.abs(t) > stats.t.isf(0.025, 11)):.4f}")
x = 10.6
t = (x - 10) / (1.2 / np.sqrt(12))
print(f"  半完成例題 6.1：t = {t:.3f}，雙尾 p 值 {2 * stats.t.sf(t, 11):.4f}")

# ---------- 實驗 4 ----------
print("實驗 4：比例的右尾檢定 H₀: p = 0.05，n = 200，α = 0.05")
ph = rng.binomial(200, 0.05, R) / 200
z_p0 = (ph - 0.05) / np.sqrt(0.05 * 0.95 / 200)
se_hat = np.sqrt(np.clip(ph * (1 - ph), 1e-12, None) / 200)
z_ph = (ph - 0.05) / se_hat
print(f"  標準誤用 p₀：型一錯誤率 {np.mean(z_p0 > z05):.4f}；用 p̂：{np.mean(z_ph > z05):.4f}")
z = (0.08 - 0.05) / np.sqrt(0.05 * 0.95 / 200)
print(f"  半完成例題 6.2：z = {z:.3f}，p 值 {stats.norm.sf(z):.4f}；精確的二項 p 值 P(X ≥ 16) = {stats.binom.sf(15, 200, 0.05):.4f}")

# ---------- 實驗 5 ----------
print("實驗 5：離散檢定")
print(f"  練習 6：P(X ≥ 5 | n = 20, p = 0.1) = {stats.binom.sf(4, 20, 0.1):.4f}")
for k in (4, 5):
    a = stats.binom.sf(k - 1, 10, 0.2)
    pw = stats.binom.sf(k - 1, 10, 0.5)
    sim = np.mean(rng.binomial(10, 0.2, R) >= k)
    print(f"  練習 9：X ≥ {k} 拒絕：α = {a:.4f}（模擬 {sim:.4f}），p = 0.5 的檢定力 {pw:.4f}")

print(f"\n圖已存到 {OUT}")
