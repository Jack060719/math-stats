"""U10-B　變異數分析的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u10b_anova.py
輸出：assets/fig/u10b-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. 完整例題：ANOVA 表、Tukey、LSD、Bonferroni（第 2 段的點圖）
  2. F 檢定在 H₀ 下的水準；H₁ 下 E[MSTr] 的公式
  3. 5 組全部兩兩比較的整體錯誤率：LSD vs Bonferroni vs Tukey
  4. 集區設計 vs 單因子分析的檢定力
  5. 交互作用圖（第 3 段的圖）和半完成例題 6.2 的數字
"""
from itertools import combinations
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


def anova_arr(Y):
    """Y 形狀 (R, k, n)：回傳 (MSTr, MSE)。"""
    R_, k, n = Y.shape
    gm = Y.mean(axis=(1, 2))
    mi = Y.mean(axis=2)
    sstr = n * ((mi - gm[:, None]) ** 2).sum(axis=1)
    sse = ((Y - mi[..., None]) ** 2).sum(axis=(1, 2))
    return sstr / (k - 1), sse / (k * n - k)


# ---------- 實驗 1 ----------
print("實驗 1：完整例題")
G = {"A": [23, 25, 21, 24, 22], "B": [27, 29, 26, 28, 30], "C": [24, 26, 25, 27, 23]}
Y = np.array(list(G.values()), float)
mstr, mse = anova_arr(Y[None])
F = mstr[0] / mse[0]
print(f"  MSTr = {mstr[0]:.3f}，MSE = {mse[0]:.3f}，F = {F:.3f}，p = {stats.f.sf(F, 2, 12):.4f}（scipy f_oneway：{stats.f_oneway(*Y).statistic:.3f}）")
hsd = stats.studentized_range.isf(0.05, 3, 12) * np.sqrt(mse[0] / 5)
lsd = stats.t.isf(0.025, 12) * np.sqrt(2 * mse[0] / 5)
bon = stats.t.isf(0.05 / 6, 12) * np.sqrt(2 * mse[0] / 5)
print(f"  臨界差距：LSD {lsd:.3f}、Tukey {hsd:.3f}、Bonferroni {bon:.3f}")
tk = stats.tukey_hsd(*Y)
for (i, a), (j, b) in combinations(enumerate(G), 2):
    print(f"  {b} − {a} = {Y[j].mean() - Y[i].mean():+.0f}，scipy Tukey p = {tk.pvalue[i, j]:.4f}")
fig, ax = plt.subplots(figsize=(8, 3.4))
gm = Y.mean()
for i, (name, ys) in enumerate(G.items()):
    jit = np.linspace(-0.12, 0.12, len(ys))
    ax.plot(i + jit, ys, "o", color="#2463a8", ms=6, alpha=0.8)
    ax.hlines(np.mean(ys), i - 0.3, i + 0.3, color="#c0392b", lw=2)
    ax.vlines(i + 0.33, gm, np.mean(ys), color="#c0392b", lw=1, ls="--")
ax.axhline(gm, color="#5f6670", lw=1, ls=":")
ax.text(2.42, gm + 0.15, "總平均", fontsize=9, color="#5f6670")
ax.set_xticks(range(3), [f"觸媒 {k}" for k in G])
ax.set(ylabel="產率 (%)", xlim=(-0.5, 2.7), title="三種觸媒的產率：紅線 = 組平均，虛線 = 和總平均的差距")
fig.tight_layout()
fig.savefig(OUT / "u10b-anova.png")
plt.close(fig)

# ---------- 實驗 2 ----------
print("實驗 2：k = 4、n = 6、σ = 2")
Y0 = rng.normal(10, 2, (R, 4, 6))
m0, e0 = anova_arr(Y0)
print(f"  H₀ 成立：拒絕率 {np.mean(m0 / e0 > stats.f.isf(0.05, 3, 20)):.4f}，E[MSE] ≈ {e0.mean():.3f}（σ² = 4）")
mu = np.array([10, 11, 12, 13.0])
Y1 = rng.normal(mu[None, :, None], 2, (4 * R, 4, 6))  # E[MSTr] 的模擬誤差較大，多抽一些
m1, e1 = anova_arr(Y1)
theo = 4 + 6 * ((mu - mu.mean()) ** 2).sum() / 3
print(f"  μ = (10, 11, 12, 13)：E[MSTr] 模擬 {m1.mean():.3f}，公式 {theo:.3f}；檢定力 {np.mean(m1 / e1 > stats.f.isf(0.05, 3, 20)):.4f}")

# ---------- 實驗 3 ----------
print("實驗 3：5 組各 6 個，H₀ 全部成立，做全部 10 對比較的整體錯誤率")
k, n = 5, 6
Y0 = rng.normal(0, 1, (R, k, n))
mi = Y0.mean(axis=2)
_, e0 = anova_arr(Y0)
dmax = mi.max(axis=1) - mi.min(axis=1)  # 最大差距：任何方法只要它顯著就算犯錯
se = np.sqrt(2 * e0 / n)
df = k * n - k
lsd_any = dmax > stats.t.isf(0.025, df) * se
bon_any = dmax > stats.t.isf(0.025 / 10, df) * se
tuk_any = dmax > stats.studentized_range.isf(0.05, k, df) * np.sqrt(e0 / n)
Fsig = anova_arr(Y0)[0] / e0 > stats.f.isf(0.05, k - 1, df)
print(f"  LSD（不保護）{lsd_any.mean():.4f}、LSD（先過 F 檢定）{(lsd_any & Fsig).mean():.4f}、Bonferroni {bon_any.mean():.4f}、Tukey {tuk_any.mean():.4f}")

# ---------- 實驗 4 ----------
print("實驗 4：3 個處理（效果 0, 1.5, 0.5）、4 個集區（集區效果 SD = 2）、誤差 SD = 0.7")
tau = np.array([0, 1.5, 0.5])
blk = rng.normal(0, 2, (R, 1, 4))
Yb = 12 + tau[None, :, None] + blk + rng.normal(0, 0.7, (R, 3, 4))
gm = Yb.mean(axis=(1, 2))
sstr = 4 * ((Yb.mean(2) - gm[:, None]) ** 2).sum(1)
ssb = 3 * ((Yb.mean(1) - gm[:, None]) ** 2).sum(1)
sst = ((Yb - gm[:, None, None]) ** 2).sum((1, 2))
sse = sst - sstr - ssb
F_rcbd = (sstr / 2) / (sse / 6)
F_crd = (sstr / 2) / ((sse + ssb) / 9)
print(f"  檢定力：RCBD {np.mean(F_rcbd > stats.f.isf(0.05, 2, 6)):.4f}，忽略集區的單因子 {np.mean(F_crd > stats.f.isf(0.05, 2, 9)):.4f}")

# ---------- 實驗 5 ----------
print("實驗 5：半完成例題 6.2")
Yr = np.array([[10, 12, 15, 11], [13, 15, 17, 15], [12, 12, 16, 13]], float)
gm = Yr.mean()
sst = ((Yr - gm) ** 2).sum(); sstr = 4 * ((Yr.mean(1) - gm) ** 2).sum(); ssb = 3 * ((Yr.mean(0) - gm) ** 2).sum()
sse = sst - sstr - ssb
print(f"  SST = {sst:.3f}，SSTr = {sstr:.3f}，SSB = {ssb:.3f}，SSE = {sse:.3f}")
print(f"  RCBD F = {(sstr / 2) / (sse / 6):.2f}（p = {stats.f.sf((sstr / 2) / (sse / 6), 2, 6):.4f}）；忽略集區 F = {(sstr / 2) / ((sse + ssb) / 9):.2f}（p = {stats.f.sf((sstr / 2) / ((sse + ssb) / 9), 2, 9):.4f}）")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
for a, (b1, b2), ttl in zip(ax, [((20, 25), (28, 33)), ((20, 25), (30, 15))], ["沒有交互作用", "有交互作用"]):
    a.plot([0, 1], b1, "o-", color="#2463a8", lw=2, label="B1")
    a.plot([0, 1], b2, "s--", color="#c0392b", lw=2, label="B2")
    a.set_xticks([0, 1], ["A1", "A2"])
    a.set(title=ttl, xlim=(-0.3, 1.3))
    a.legend()
ax[0].set_ylabel("格平均")
fig.tight_layout()
fig.savefig(OUT / "u10b-interaction.png")
plt.close(fig)

print(f"\n圖已存到 {OUT}")
