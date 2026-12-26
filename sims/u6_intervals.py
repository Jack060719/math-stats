"""U6　區間估計的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u6_intervals.py
輸出：assets/fig/u6-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. 50 條 95% t 區間（第 2 段的圖），以及長期覆蓋率
  2. 常態 vs 指數母體：t 區間和 χ² 變異數區間的覆蓋率
  3. 比例的 Wald 區間：n = 20 時覆蓋率隨 p 的變化（第 9 段的圖）
  4. 指數的樞紐量區間、U(0, θ) 的區間（半完成例題 6.2、推導 4.3）
  5. 完整例題的數字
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


def t_cover(X, mu):
    n = X.shape[1]
    m, s = X.mean(axis=1), X.std(axis=1, ddof=1)
    h = stats.t.isf(0.025, n - 1) * s / np.sqrt(n)
    return np.mean((m - h <= mu) & (mu <= m + h))


def var_cover(X, var):
    n = X.shape[1]
    s2 = X.var(axis=1, ddof=1)
    lo = (n - 1) * s2 / stats.chi2.isf(0.025, n - 1)
    hi = (n - 1) * s2 / stats.chi2.isf(0.975, n - 1)
    return np.mean((lo <= var) & (var <= hi))


# ---------- 實驗 1 ----------
print("實驗 1：N(50, 3.5²)，n = 10 的 95% t 區間")
mu, sd, n = 50, 3.5, 10
X = rng.normal(mu, sd, (50, n))
m, s = X.mean(axis=1), X.std(axis=1, ddof=1)
h = stats.t.isf(0.025, n - 1) * s / np.sqrt(n)
hit = (m - h <= mu) & (mu <= m + h)
print(f"  圖上的 50 條區間有 {hit.sum()} 條蓋住 μ")
fig, ax = plt.subplots(figsize=(8, 4))
for i in range(50):
    c = "#2463a8" if hit[i] else "#c0392b"
    ax.plot([m[i] - h[i], m[i] + h[i]], [i, i], color=c, lw=2 if not hit[i] else 1.2)
    ax.plot(m[i], i, "o", color=c, ms=2.5)
ax.axvline(mu, color="k", lw=1)
ax.set(yticks=[], xlabel="區間", title=f"50 條 95% t 區間：{hit.sum()} 條蓋住 μ = 50")
fig.tight_layout()
fig.savefig(OUT / "u6-cover.png")
plt.close(fig)
print(f"  重複 {R} 次的覆蓋率：{t_cover(rng.normal(mu, sd, (R, n)), mu):.4f}（理論 0.95）")

# ---------- 實驗 2 ----------
print("實驗 2：n = 10，t 區間和 χ² 變異數區間的覆蓋率")
Xn = rng.normal(0, 2, (R, 10))
Xe = rng.exponential(2, (R, 10))
print(f"  常態母體：t 區間 {t_cover(Xn, 0):.4f}、變異數區間 {var_cover(Xn, 4):.4f}")
print(f"  指數母體：t 區間 {t_cover(Xe, 2):.4f}、變異數區間 {var_cover(Xe, 4):.4f}（都低於 0.95，變異數區間差很多）")

# ---------- 實驗 3 ----------
print("實驗 3：比例的 Wald 區間，n = 20")
n = 20
ps = np.linspace(0.01, 0.99, 197)
k = np.arange(n + 1)
cov = []
for p in ps:
    ph = k / n
    hw = 1.96 * np.sqrt(ph * (1 - ph) / n)
    inside = (ph - hw <= p) & (p <= ph + hw)
    cov.append(np.sum(stats.binom.pmf(k, n, p) * inside))  # 精確覆蓋率（對所有可能的 k 加總）
cov = np.array(cov)
for p0 in (0.05, 0.1, 0.3, 0.5):
    i = np.argmin(np.abs(ps - p0))
    print(f"  p = {p0}：精確覆蓋率 {cov[i]:.4f}")
sim = rng.binomial(n, 0.1, R) / n
hw = 1.96 * np.sqrt(sim * (1 - sim) / n)
print(f"  p = 0.1 的模擬覆蓋率 {np.mean((sim - hw <= 0.1) & (0.1 <= sim + hw)):.4f}（對照上面的精確值）")
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(ps, cov, color="#2463a8", lw=1.2)
ax.axhline(0.95, color="#c0392b", ls="--", lw=1)
ax.set(xlabel="真正的 p", ylabel="實際覆蓋率", ylim=(0, 1), title="Wald 區間（n = 20）的實際覆蓋率，紅線 = 0.95")
fig.tight_layout()
fig.savefig(OUT / "u6-wald.png")
plt.close(fig)

# ---------- 實驗 4 ----------
print("實驗 4：精確的樞紐量區間")
beta, n = 12.0, 5
S = rng.exponential(beta, (R, n)).sum(axis=1)
lo, hi = 2 * S / stats.chi2.isf(0.025, 2 * n), 2 * S / stats.chi2.isf(0.975, 2 * n)
print(f"  指數 β = 12、n = 5：覆蓋率 {np.mean((lo <= beta) & (beta <= hi)):.4f}（理論 0.95）")
print(f"  半完成例題 6.2：Σx = 60 → [{120 / stats.chi2.isf(0.025, 10):.2f}, {120 / stats.chi2.isf(0.975, 10):.2f}]")
th, n = 9.0, 8
M = rng.uniform(0, th, (R, n)).max(axis=1)
print(f"  U(0, 9)、n = 8：[X(n), X(n)/α^(1/n)] 的覆蓋率 {np.mean((M <= th) & (th <= M / 0.05 ** (1 / n))):.4f}（理論 0.95）")

# ---------- 實驗 5 ----------
print("實驗 5：完整例題")
d = np.array([48, 52, 55, 47, 50, 53, 49, 51, 56, 45])
m, s = d.mean(), d.std(ddof=1)
h = stats.t.isf(0.025, 9) * s / np.sqrt(10)
print(f"  x̄ = {m}、s = {s:.3f}；μ 的 95% 區間 [{m - h:.2f}, {m + h:.2f}]")
v_lo, v_hi = 9 * s * s / stats.chi2.isf(0.025, 9), 9 * s * s / stats.chi2.isf(0.975, 9)
print(f"  σ² 的區間 [{v_lo:.2f}, {v_hi:.2f}]，σ 的區間 [{np.sqrt(v_lo):.2f}, {np.sqrt(v_hi):.2f}]")
print(f"  邊際誤差 2 需要 n ≥ {(1.96 * s / 2) ** 2:.2f} → {int(np.ceil((1.96 * s / 2) ** 2))}")

print(f"\n圖已存到 {OUT}")
