"""U8　Neyman-Pearson 引理的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u8_np.py
輸出：assets/fig/u8-np.png（講義用的圖），並在終端機印出數值檢查。

四個實驗：
  1. 常態平均數的最強力檢定（半完成例題 6.1）：水準和檢定力
  2. 指數母體（完整例題）：N-P 檢定 vs 用最大值、最小值的同水準檢定（第 2 段的圖）
  3. Poisson（半完成例題 6.2）：離散檢定的實際水準和檢定力
  4. 風格題 1：Rayleigh 型密度的最強力檢定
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

# ---------- 實驗 1 ----------
print("實驗 1：N(μ, 1)，n = 9，拒絕 x̄ ≥ 0.548")
c = stats.norm.isf(0.05) / 3
for mu in (0, 1):
    xb = rng.normal(mu, 1, (R, 9)).mean(axis=1)
    print(f"  μ = {mu}：拒絕率 {np.mean(xb >= c):.4f}")
print(f"  理論：水準 0.05，檢定力 {stats.norm.cdf(3 - stats.norm.isf(0.05)):.4f}")

# ---------- 實驗 2 ----------
print("實驗 2：Exp(β)，n = 5，H₀: β = 2，三種水準 0.05 的檢定")
n = 5
c_sum = stats.chi2.isf(0.05, 10)
# 最大值：P(X(n) ≥ a | β=2) = 1 − (1 − e^{−a/2})^5 = 0.05
a_max = -2 * np.log(1 - 0.95 ** (1 / n))
# 最小值 ~ Exp(2/5)：P(X(1) ≥ b) = e^{−5b/2} = 0.05
b_min = -2 / n * np.log(0.05)
X0 = rng.exponential(2, (R, n))
print(f"  β = 2 的拒絕率：總和 {np.mean(X0.sum(1) >= c_sum):.4f}、最大值 {np.mean(X0.max(1) >= a_max):.4f}、最小值 {np.mean(X0.min(1) >= b_min):.4f}")
med0 = np.median(X0, axis=1)
c_med = np.quantile(med0, 0.95)
betas = np.linspace(2, 10, 33)
p_sum = stats.chi2.sf(2 * c_sum / betas, 10)
p_max = 1 - (1 - np.exp(-a_max / betas)) ** n
p_min = np.exp(-n * b_min / betas)
X4 = rng.exponential(4, (R, n))
print(f"  β = 4 的檢定力：總和 模擬 {np.mean(X4.sum(1) >= c_sum):.4f}（理論 {stats.chi2.sf(c_sum / 2, 10):.4f}）、"
      f"最大值 {np.mean(X4.max(1) >= a_max):.4f}、最小值 {np.mean(X4.min(1) >= b_min):.4f}、中位數 {np.mean(np.median(X4, 1) >= c_med):.4f}")
print(f"  β = 6 的檢定力（總和）：{stats.chi2.sf(c_sum / 3, 10):.4f}")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(betas, p_sum, color="#2463a8", lw=2.2, label=r"$\sum X_i$（N-P 檢定）")
ax.plot(betas, p_max, color="#c0392b", lw=1.6, ls="--", label=r"最大值 $X_{(n)}$")
ax.plot(betas, p_min, color="#5f6670", lw=1.6, ls=":", label=r"最小值 $X_{(1)}$")
ax.axhline(0.05, color="#999", lw=0.8)
ax.set(xlabel="真正的 β", ylabel="檢定力", ylim=(0, 1), title=r"指數母體 n = 5，$H_0$: β = 2，三個水準 0.05 的檢定")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "u8-np.png")
plt.close(fig)

# ---------- 實驗 3 ----------
print("實驗 3：Poisson，n = 5，拒絕 Σx ≥ 10")
for lam in (1, 2):
    S = rng.poisson(lam, (R, 5)).sum(axis=1)
    print(f"  λ = {lam}：拒絕率 模擬 {np.mean(S >= 10):.4f}，理論 {stats.poisson.sf(9, 5 * lam):.4f}")

# ---------- 實驗 4 ----------
print("實驗 4：f(x; θ) = 2x/θ² · exp(−x²/θ²)，n = 5，拒絕 Σx² ≥ 9.153")
c4 = c_sum / 2
for th in (1, 2):
    E = rng.exponential(th ** 2, (R, 5))  # X² ~ Exp(θ²)
    X = np.sqrt(E)
    print(f"  θ = {th}：拒絕率 {np.mean((X ** 2).sum(1) >= c4):.4f}")
print(f"  理論：水準 0.05，θ = 2 的檢定力 {stats.chi2.sf(c4 / 2, 10):.4f}")
# 確認 X² 的確是 Exp(θ²)：直接從 f 抽樣（逆 CDF：F(x) = 1 − exp(−x²/θ²)）
U = rng.uniform(size=R)
Xinv = 2 * np.sqrt(-np.log(1 - U))
print(f"  從 f 直接抽樣（θ = 2）：E[X²] = {np.mean(Xinv ** 2):.3f}（理論 θ² = 4）")

print(f"\n圖已存到 {OUT}")
