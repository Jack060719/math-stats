"""U2　常用離散分配、大數法則與中央極限定理的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u2_limits.py
輸出：assets/fig/u2-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. CLT：指數母體的 X̄，n = 1, 5, 30（第 2 段的圖）
  2. Bin(400, 0.02) 的精確值、Poisson 近似、常態近似（完整例題）
  3. 大數法則：擲骰子的累積平均（第 9 段的圖）
  4. 超幾何 vs 二項、服務時間的 CLT（半完成例題 6.1、6.2）
  5. Chebyshev 的保守程度、12 個均勻亂數的和（練習 5、練習 9）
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

# ---------- 實驗 1：CLT ----------
print("實驗 1：指數母體（平均 1）的樣本平均")
fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
for a, n in zip(ax, [1, 5, 30]):
    xb = rng.exponential(1, (R, n)).mean(axis=1)
    sd = 1 / np.sqrt(n)
    print(f"  n = {n:>2}：平均 {xb.mean():.4f}（理論 1）、標準差 {xb.std():.4f}（理論 {sd:.4f}）、"
          f"P(X̄ > 1 + 2σ/√n) = {np.mean(xb > 1 + 2 * sd):.4f}（常態 0.0228）")
    a.hist(xb, bins=120, range=(0, 1 + 5 * sd), density=True, color="#9ab8d8", edgecolor="white", linewidth=0.2)
    xs = np.linspace(0.001, 1 + 5 * sd, 300)
    a.plot(xs, stats.norm(1, sd).pdf(xs), color="#c0392b", lw=2)
    a.set(title=f"n = {n}" + ("（母體本身）" if n == 1 else ""), xlabel=r"$\bar X$")
ax[0].set_ylabel("密度")
fig.tight_layout()
fig.savefig(OUT / "u2-clt.png")
plt.close(fig)

# ---------- 實驗 2：三種算法 ----------
print("實驗 2：X ~ Bin(400, 0.02)，P(X ≤ 5)")
b = stats.binom(400, 0.02)
exact = b.cdf(5)
pois = stats.poisson(8).cdf(5)
ncc = stats.norm.cdf((5.5 - 8) / 2.8)
nno = stats.norm.cdf((5 - 8) / 2.8)
sim = np.mean(rng.binomial(400, 0.02, R) <= 5)
print(f"  精確 {exact:.4f}、模擬 {sim:.4f}、Poisson {pois:.4f}、常態有校正 {ncc:.4f}、沒校正 {nno:.4f}")
print(f"  P(|X − 8| ≥ 6)：精確 {b.cdf(2) + b.sf(13):.4f}，Chebyshev 上界 {7.84 / 36:.4f}")
fig, ax = plt.subplots(figsize=(8, 3.6))
k = np.arange(0, 21)
ax.bar(k, b.pmf(k), width=1, color="#9ab8d8", edgecolor="white", label="Bin(400, 0.02)")
ax.plot(k, stats.poisson(8).pmf(k), "o", color="#1e8449", ms=5, label="Poisson(8)")
xs = np.linspace(-0.5, 20.5, 400)
ax.plot(xs, stats.norm(8, 2.8).pdf(xs), color="#c0392b", lw=2, label="N(8, 7.84)")
ax.axvline(5.5, color="#5f6670", ls="--", lw=1)
ax.text(5.3, 0.152, "5.5（連續性校正）", fontsize=9, color="#5f6670", ha="right")
ax.set(xlabel="不良品數 k", ylabel="機率", xticks=range(0, 21, 2), ylim=(0, 0.165))
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u2-approx.png")
plt.close(fig)

# ---------- 實驗 3：大數法則 ----------
print("實驗 3：擲骰子的累積平均")
N = 2000
fig, ax = plt.subplots(figsize=(8, 3.6))
n = np.arange(1, N + 1)
sd = np.sqrt(35 / 12)
for i in range(5):
    path = np.cumsum(rng.integers(1, 7, N)) / n
    ax.plot(n, path, lw=1)
    if i == 0:
        print(f"  一條路徑：n = 10 時 {path[9]:.3f}、n = 100 時 {path[99]:.3f}、n = 2000 時 {path[-1]:.3f}（μ = 3.5）")
ax.plot(n, 3.5 + 2 * sd / np.sqrt(n), "k--", lw=0.8)
ax.plot(n, 3.5 - 2 * sd / np.sqrt(n), "k--", lw=0.8)
ax.axhline(3.5, color="k", lw=0.8)
ax.set(xscale="log", ylim=(1.5, 5.5), xlabel="擲的次數 n（對數刻度）", ylabel="累積平均")
fig.tight_layout()
fig.savefig(OUT / "u2-lln.png")
plt.close(fig)
xb = rng.integers(1, 7, (R, 100)).mean(axis=1)
print(f"  n = 100 時 P(|X̄ − 3.5| ≥ 0.3)：模擬 {np.mean(np.abs(xb - 3.5) >= 0.3):.4f}，"
      f"Chebyshev 上界 {35 / 12 / 100 / 0.09:.4f}")

# ---------- 實驗 4：超幾何、服務時間 ----------
print("實驗 4：超幾何 vs 二項；服務時間（半完成例題）")
h = rng.hypergeometric(5, 45, 10, R)
print(f"  HG(50, 5, 10)：平均 {h.mean():.4f}（理論 1）、變異數 {h.var():.4f}（理論 {36 / 49:.4f}）、"
      f"P(X = 0) {np.mean(h == 0):.4f}（理論 {stats.hypergeom(50, 5, 10).pmf(0):.4f}；二項 0.3487）")
# 服務時間：Gamma(形狀 2.25, 尺度 4/3)，平均 3、標準差 2，右偏
shape, scale = 2.25, 4 / 3
T50 = rng.gamma(shape, scale, (R, 50)).sum(axis=1)
print(f"  服務時間（Gamma，平均 3、標準差 2）：P(T₅₀ > 160) 模擬 {np.mean(T50 > 160):.4f}，CLT {stats.norm.sf(10 / np.sqrt(200)):.4f}")
for n_ in (33, 34):
    Tn = rng.gamma(shape, scale, (R, n_)).sum(axis=1)
    print(f"  n = {n_}：P(T ≤ 120) 模擬 {np.mean(Tn <= 120):.4f}，CLT {stats.norm.cdf((120 - 3 * n_) / (2 * np.sqrt(n_))):.4f}")

# ---------- 實驗 5：Chebyshev、均勻和 ----------
print("實驗 5：Chebyshev 的保守程度；12 個均勻的和")
for name, x in [("常態", rng.normal(50, 5, R)), ("均勻", rng.uniform(50 - 5 * np.sqrt(3), 50 + 5 * np.sqrt(3), R)),
                ("指數平移", 45 + rng.exponential(5, R))]:
    print(f"  {name}（平均 50、標準差 5）：P(40 < X < 60) = {np.mean((x > 40) & (x < 60)):.4f}（Chebyshev 下界 0.75）")
S = rng.uniform(size=(R, 12)).sum(axis=1)
print(f"  P(S > 8)：模擬 {np.mean(S > 8):.4f}，CLT {stats.norm.sf(2):.4f}")

print(f"\n圖已存到 {OUT}")
