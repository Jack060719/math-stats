"""U4　充分統計量的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u4_sufficiency.py
輸出：assets/fig/u4-cond.png（講義用的圖），並在終端機印出數值檢查。

三個實驗：
  1. Poisson，n = 3：給定 T = ΣX = 6，X₁ 的條件分配在 λ = 1 和 λ = 4 時都是 Bin(6, 1/3)（推導 4.1）
  2. Bernoulli，n = 6：給定 T = 3，每一種 0/1 排列的機率都是 1/C(6,3) = 1/20（回想 4）
  3. 對照：不充分的統計量。Poisson 給定 X₁ = 0，X₂ = 0 的機率依賴 λ（練習 6）
"""
from math import comb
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
R = 1_000_000

# ---------- 實驗 1 ----------
print("實驗 1：Poisson，n = 3，給定 T = 6 時 X₁ 的條件分配")
k = np.arange(7)
theory = stats.binom(6, 1 / 3).pmf(k)
fig, ax = plt.subplots(figsize=(8, 3.4))
for j, (lam, c) in enumerate([(1.0, "#2463a8"), (4.0, "#c0392b")]):
    X = rng.poisson(lam, (R, 3))
    sel = X[X.sum(axis=1) == 6, 0]
    freq = np.array([np.mean(sel == i) for i in k])
    print(f"  λ = {lam:g}：符合條件的樣本 {sel.size} 個；條件機率 " + " ".join(f"{f:.3f}" for f in freq))
    ax.bar(k + (j - 0.5) * 0.35, freq, width=0.35, color=c, alpha=0.75, label=f"模擬，λ = {lam:g}")
print("  理論 Bin(6, 1/3)：      " + " ".join(f"{f:.3f}" for f in theory))
ax.plot(k, theory, "ko", ms=5, label="Bin(6, 1/3)")
ax.set(xlabel=r"$X_1$ 的值（給定 $X_1 + X_2 + X_3 = 6$）", ylabel="條件機率")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u4-cond.png")
plt.close(fig)

# ---------- 實驗 2 ----------
print("實驗 2：Bernoulli，n = 6，給定 T = 3，各種排列的條件機率")
for p in (0.2, 0.7):
    X = (rng.uniform(size=(R, 6)) < p).astype(int)
    sel = X[X.sum(axis=1) == 3]
    codes = sel @ (2 ** np.arange(6))
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / counts.sum()
    print(f"  p = {p}：出現 {probs.size} 種排列（理論 {comb(6, 3)} 種），條件機率最小 {probs.min():.4f}、"
          f"最大 {probs.max():.4f}（理論都是 {1 / comb(6, 3):.4f}）")

# ---------- 實驗 3 ----------
print("實驗 3：對照組。給定 X₁ = 0（不充分），P(X₂ = 0 | X₁ = 0)")
for lam in (1.0, 4.0):
    X = rng.poisson(lam, (R, 2))
    sel = X[X[:, 0] == 0, 1]
    print(f"  λ = {lam:g}：模擬 {np.mean(sel == 0):.4f}，理論 e^(−λ) = {np.exp(-lam):.4f}（依賴 λ，所以 X₁ 不充分）")

print(f"\n圖已存到 {OUT}")
