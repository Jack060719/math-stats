"""U10-C　迴歸分析的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u10c_regression.py
輸出：assets/fig/u10c-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. 完整例題的數字，信賴帶和預測帶（第 2 段的圖）
  2. b₁ 的分配：平均、變異數 σ²/Sxx、t 統計量
  3. 信賴區間和預測區間的覆蓋率
  4. 加入純雜訊變數時 R² 和調整後 R² 的變化
  5. 三種殘差圖（第 3 段的圖）；半完成例題 6.2 的兩條線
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
R = 100_000

# ---------- 實驗 1 ----------
print("實驗 1：完整例題")
x = np.arange(1, 7, dtype=float)
y = np.array([3, 5, 6, 9, 10, 13], float)
n = len(x)
xb = x.mean()
Sxx = ((x - xb) ** 2).sum()
fit = stats.linregress(x, y)
b0, b1 = fit.intercept, fit.slope
s = np.sqrt(((y - b0 - b1 * x) ** 2).sum() / (n - 2))
tc = stats.t.isf(0.025, n - 2)
print(f"  b₀ = {b0:.4f}，b₁ = {b1:.4f}，SE(b₁) = {fit.stderr:.4f}，t = {b1 / fit.stderr:.3f}，r = {fit.rvalue:.4f}，R² = {fit.rvalue ** 2:.4f}")
x0 = 4
y0 = b0 + b1 * x0
hm = tc * s * np.sqrt(1 / n + (x0 - xb) ** 2 / Sxx)
hp = tc * s * np.sqrt(1 + 1 / n + (x0 - xb) ** 2 / Sxx)
print(f"  x₀ = 4：ŷ = {y0:.3f}，信賴區間 [{y0 - hm:.2f}, {y0 + hm:.2f}]，預測區間 [{y0 - hp:.2f}, {y0 + hp:.2f}]")
g = np.linspace(0.5, 6.5, 200)
yg = b0 + b1 * g
cm = tc * s * np.sqrt(1 / n + (g - xb) ** 2 / Sxx)
cp = tc * s * np.sqrt(1 + 1 / n + (g - xb) ** 2 / Sxx)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.fill_between(g, yg - cp, yg + cp, color="#f3d3cf", label="95% 預測帶")
ax.fill_between(g, yg - cm, yg + cm, color="#9ab8d8", label="95% 信賴帶（平均反應）")
ax.plot(g, yg, color="#2463a8", lw=2, label=rf"$\hat y$ = {b0:.3f} + {b1:.3f}x")
ax.plot(x, y, "o", color="#1f2a36", ms=6)
ax.axvline(xb, color="#5f6670", ls=":", lw=1)
ax.set(xlabel="廣告費 x（萬元）", ylabel="銷售量 y（百件）", title="完整例題：迴歸線、信賴帶和預測帶")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "u10c-fit.png")
plt.close(fig)

# ---------- 實驗 2 ----------
print("實驗 2：b₁ 的分配（真正的 β₀ = 1、β₁ = 2、σ = 0.6，x 同完整例題）")
Y = 1 + 2 * x + rng.normal(0, 0.6, (R, n))
Yb = Y.mean(axis=1)
B1 = ((x - xb) * (Y - Yb[:, None])).sum(axis=1) / Sxx
B0 = Yb - B1 * xb
res = Y - B0[:, None] - B1[:, None] * x
S = np.sqrt((res ** 2).sum(axis=1) / (n - 2))
T = (B1 - 2) / (S / np.sqrt(Sxx))
print(f"  E[b₁] ≈ {B1.mean():.4f}（2），Var(b₁) ≈ {B1.var():.5f}（σ²/Sxx = {0.36 / Sxx:.5f}）")
print(f"  Var(b₀) ≈ {B0.var():.5f}（公式 {0.36 * (1 / n + xb ** 2 / Sxx):.5f}）；corr(Ȳ, b₁) ≈ {np.corrcoef(Yb, B1)[0, 1]:.4f}")
print(f"  P(|T| > t₀.₀₂₅,₄) ≈ {np.mean(np.abs(T) > tc):.4f}（0.05）")

# ---------- 實驗 3 ----------
print("實驗 3：x₀ = 4 的覆蓋率")
Ey0 = 1 + 2 * x0
Ynew = Ey0 + rng.normal(0, 0.6, R)
yh = B0 + B1 * x0
hm = tc * S * np.sqrt(1 / n + (x0 - xb) ** 2 / Sxx)
hp = tc * S * np.sqrt(1 + 1 / n + (x0 - xb) ** 2 / Sxx)
print(f"  信賴區間蓋住 E[Y|x₀]：{np.mean(np.abs(yh - Ey0) <= hm):.4f}")
print(f"  預測區間蓋住新的 Y₀：{np.mean(np.abs(yh - Ynew) <= hp):.4f}")
print(f"  錯用信賴區間去蓋新的 Y₀：{np.mean(np.abs(yh - Ynew) <= hm):.4f}")

# ---------- 實驗 4 ----------
print("實驗 4：n = 20，y 只和 x₁ 有關，再加一個純雜訊變數 x₂")
n2, R2 = 20, 20_000
r2a, r2b, adja, adjb = [], [], [], []
for _ in range(R2):
    X1 = rng.uniform(0, 10, n2)
    X2 = rng.normal(size=n2)
    yy = 3 + 0.5 * X1 + rng.normal(0, 2, n2)
    sst = ((yy - yy.mean()) ** 2).sum()
    for cols, r2l, adjl in [((X1,), r2a, adja), ((X1, X2), r2b, adjb)]:
        A = np.column_stack((np.ones(n2),) + cols)
        beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
        sse = ((yy - A @ beta) ** 2).sum()
        k = len(cols)
        r2l.append(1 - sse / sst)
        adjl.append(1 - (sse / (n2 - k - 1)) / (sst / (n2 - 1)))
r2a, r2b, adja, adjb = map(np.array, (r2a, r2b, adja, adjb))
print(f"  R²：{r2a.mean():.4f} → {r2b.mean():.4f}（變大的比例 {np.mean(r2b >= r2a - 1e-12):.4f}）")
print(f"  調整後 R²：{adja.mean():.4f} → {adjb.mean():.4f}（變小的比例 {np.mean(adjb < adja):.4f}）")

# ---------- 實驗 5 ----------
print("實驗 5：殘差圖；半完成例題 6.2")
xx = rng.uniform(0, 10, 80)
cases = [
    ("沒問題", 2 + 1.5 * xx + rng.normal(0, 1.5, 80)),
    ("彎曲（關係不是線性）", 2 + 0.3 * (xx - 5) ** 2 + xx + rng.normal(0, 1, 80)),
    ("喇叭形（變異數不等）", 2 + 1.5 * xx + rng.normal(0, 0.25 + 0.4 * xx, 80)),
]
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
for a, (ttl, yy) in zip(ax, cases):
    f = stats.linregress(xx, yy)
    fv = f.intercept + f.slope * xx
    a.plot(fv, yy - fv, "o", ms=3.5, color="#2463a8", alpha=0.75)
    a.axhline(0, color="#c0392b", lw=1)
    a.set(title=ttl, xlabel=r"配適值 $\hat y$")
ax[0].set_ylabel("殘差")
fig.tight_layout()
fig.savefig(OUT / "u10c-resid.png")
plt.close(fig)
for D, name in [(0, "日班"), (1, "夜班")]:
    print(f"  {name}：ŷ = {52 - 4 * D:.0f} + {1.8 + 0.9 * D:.1f}x；x = 10 時 {52 - 4 * D + (1.8 + 0.9 * D) * 10:.0f}")
print(f"  交互作用 t = {0.9 / 0.4:.2f}，雙尾 p = {2 * stats.t.sf(2.25, 36):.4f}")

print(f"\n圖已存到 {OUT}")
