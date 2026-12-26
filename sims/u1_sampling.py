"""U1　抽樣分配與敘述統計的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u1_sampling.py
輸出：assets/fig/u1-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. 停機時間資料的敘述統計和盒鬚圖（半完成例題 6.1、第 2 段的圖）
  2. 9S²/σ² ~ χ²₉：常態母體對、指數母體錯（定理 2(b)、完整例題 (b)(d)）
  3. t 統計量 ~ t₉，以及 P(|T| > 1.96)（定理 3、完整例題 (c)）
  4. E[S²] = σ²、E[S] < σ、Var(S²) = 2σ⁴/(n−1)（定理 1、練習 4）
  5. X̄ 和 S 的獨立性：常態 vs 指數（定理 2(c)），以及 F 分配（半完成例題 6.2）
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
R = 200_000  # 重複抽樣次數


def ks_line(name, sample, cdf):
    p = stats.kstest(sample, cdf).pvalue
    print(f"  {name:<36s} KS 檢定 p 值 = {p:.3f}  {'✓ 符合' if p > 1e-3 else '✗ 不符合'}")


# ---------- 實驗 1：敘述統計 ----------
print("實驗 1：停機時間資料（半完成例題 6.1）")
d = np.array([3, 5, 6, 6, 7, 8, 9, 10, 12, 13, 15, 42])
lo, hi = d[:6], d[6:]  # n = 12，切成兩半
q1, q3 = np.median(lo), np.median(hi)
iqr = q3 - q1
print(f"  平均 {d.mean():.3f}、中位數 {np.median(d)}、s = {d.std(ddof=1):.3f}")
print(f"  Q1 = {q1}、Q3 = {q3}、IQR = {iqr}、上界 = {q3 + 1.5 * iqr}；離群值：{d[d > q3 + 1.5 * iqr]}")
print(f"  拿掉 42：平均 {d[:-1].mean():.3f}、中位數 {np.median(d[:-1])}")
print(f"  （對照 numpy 預設的內插法：Q1 = {np.percentile(d, 25)}、Q3 = {np.percentile(d, 75)}，和講義的規則略有不同）")

fig, ax = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax[0].hist(d, bins=np.arange(0, 46, 3), color="#9ab8d8", edgecolor="white")
ax[0].axvline(d.mean(), color="#c0392b", lw=2, label=f"平均數 {d.mean():.2f}")
ax[0].axvline(np.median(d), color="#1e8449", lw=2, ls="--", label=f"中位數 {np.median(d)}")
ax[0].set(ylabel="次數", title="12 次停機時間（分鐘）")
ax[0].legend()
ax[1].bxp([{"med": np.median(d), "q1": q1, "q3": q3, "whislo": d.min(), "whishi": d[d <= q3 + 1.5 * iqr].max(),
            "fliers": d[d > q3 + 1.5 * iqr]}], vert=False, widths=0.6, showfliers=True)
ax[1].axvline(q3 + 1.5 * iqr, color="#5f6670", ls=":", lw=1)
ax[1].text(q3 + 1.5 * iqr + 0.5, 1.25, "Q3 + 1.5 IQR", fontsize=9, color="#5f6670")
ax[1].set(yticks=[], xlabel="分鐘")
fig.tight_layout()
fig.savefig(OUT / "u1-skew.png")
plt.close(fig)

# ---------- 實驗 2：(n−1)S²/σ² ----------
print("實驗 2：n = 10，9S²/σ² 是不是 χ²₉")
n = 10
crit = stats.chi2.isf(0.05, n - 1)
Xn = rng.normal(500, 4, (R, n))
Wn = (n - 1) * Xn.var(axis=1, ddof=1) / 16
Xe = rng.exponential(4, (R, n))  # 指數 β = 4：變異數也是 16
We = (n - 1) * Xe.var(axis=1, ddof=1) / 16
ks_line("常態母體 9S²/σ² ~ χ²₉", Wn[:20000], stats.chi2(n - 1).cdf)
ks_line("指數母體 9S²/σ² ~ χ²₉（應該不符合）", We[:20000], stats.chi2(n - 1).cdf)
print(f"  超過 χ²(0.05, 9) = {crit:.3f} 的比例：常態 {np.mean(Wn > crit):.4f}（理論 0.05）、指數 {np.mean(We > crit):.4f}")
S2n = Xn.var(axis=1, ddof=1)
print(f"  完整例題 (b)：P(S² > 30.08) 模擬 {np.mean(S2n > 30.08):.4f}（理論 0.05）")
print(f"  完整例題 (a)：P(X̄ > 502) 模擬 {np.mean(Xn.mean(axis=1) > 502):.4f}（理論 {stats.norm.sf(2 / (4 / np.sqrt(10))):.4f}）")

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
xs = np.linspace(0, 40, 400)
for a, W, name in zip(ax, [Wn, We], ["常態母體", "指數母體（變異數相同）"]):
    a.hist(W[W < 40], bins=100, density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3)
    a.plot(xs, stats.chi2(n - 1).pdf(xs), color="#c0392b", lw=2, label=r"$\chi^2_9$")
    a.axvline(crit, color="#5f6670", ls="--", lw=1)
    a.text(crit + 0.5, 0.09, f"超過 16.92：{np.mean(W > crit):.1%}", fontsize=9)
    a.set(title=f"{name}：9S²/σ²", xlabel="值", xlim=(0, 40))
    a.legend()
ax[0].set_ylabel("密度")
fig.tight_layout()
fig.savefig(OUT / "u1-s2.png")
plt.close(fig)

# ---------- 實驗 3：t 統計量 ----------
print("實驗 3：t 統計量")
T = (Xn.mean(axis=1) - 500) / (Xn.std(axis=1, ddof=1) / np.sqrt(n))
ks_line("(X̄ − μ)/(S/√n) ~ t₉", T[:20000], stats.t(n - 1).cdf)
print(f"  P(|T| ≤ 2.262)：模擬 {np.mean(np.abs(T) <= 2.262):.4f}（理論 0.95）")
print(f"  P(|T| > 1.96)：模擬 {np.mean(np.abs(T) > 1.96):.4f}（t₉ 理論 {2 * stats.t.sf(1.96, 9):.4f}，常態才是 0.05）")
print(f"  Var(T)：模擬 {T.var():.3f}（理論 9/7 = {9 / 7:.3f}）")

# ---------- 實驗 4：E[S²]、E[S]、Var(S²) ----------
print("實驗 4：E[S²]、E[S]、Var(S²)（σ = 4，n = 10）")
print(f"  E[S²]：模擬 {S2n.mean():.3f}（理論 16）；除以 n 的版本：{Xn.var(axis=1).mean():.3f}（理論 14.4）")
from math import lgamma, exp, sqrt
c4 = sqrt(2 / (n - 1)) * exp(lgamma(n / 2) - lgamma((n - 1) / 2))
print(f"  E[S]：模擬 {np.sqrt(S2n).mean():.4f}（理論 {4 * c4:.4f} = {c4:.4f}σ，比 σ = 4 小）")
print(f"  Var(S²)：模擬 {S2n.var():.2f}（理論 2σ⁴/9 = {2 * 256 / 9:.2f}）")

# ---------- 實驗 5：獨立性、F ----------
print("實驗 5：X̄ 和 S 的相關、F 分配")
rn = np.corrcoef(Xn.mean(axis=1), Xn.std(axis=1, ddof=1))[0, 1]
re = np.corrcoef(Xe.mean(axis=1), Xe.std(axis=1, ddof=1))[0, 1]
print(f"  corr(X̄, S)：常態 {rn:+.4f}（理論 0）、指數 {re:+.4f}（正相關，不獨立）")
A = rng.normal(0, 3, (R, 8)).var(axis=1, ddof=1)
B = rng.normal(0, 3, (R, 11)).var(axis=1, ddof=1)
Fr = A / B
ks_line("S₁²/S₂² ~ F(7, 10)", Fr[:20000], stats.f(7, 10).cdf)
print(f"  P(F > 3.14)：模擬 {np.mean(Fr > 3.14):.4f}（理論 0.05）；P(F < 0.275)：模擬 {np.mean(Fr < 0.275):.4f}（理論 0.05）")

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
k = 3000
for a, X, name, r in zip(ax, [Xn, Xe], ["常態母體", "指數母體"], [rn, re]):
    a.scatter(X[:k].mean(axis=1), X[:k].std(axis=1, ddof=1), s=3, alpha=0.35, color="#2463a8")
    a.set(title=f"{name}：corr = {r:+.2f}", xlabel=r"$\bar X$", ylabel="S")
fig.tight_layout()
fig.savefig(OUT / "u1-indep.png")
plt.close(fig)

print(f"\n圖已存到 {OUT}")
