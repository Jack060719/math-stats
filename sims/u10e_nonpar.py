"""U10-E　無母數檢定的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u10e_nonpar.py
輸出：assets/fig/u10e-power.png（講義用的圖），並在終端機印出數值檢查。

三個實驗：
  1. 配對資料 n = 15：t、Wilcoxon、符號檢定在常態和重尾資料下的檢定力（第 2 段的圖）
  2. H₀ 成立時三種檢定的水準
  3. 例題的數字（用 scipy 核對），以及 W⁺ 的平均和變異數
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
R = 20_000
n = 15


def rates(D):
    """D 形狀 (R, n)。回傳三種單尾 5% 檢定（H₁：中心 > 0）的拒絕率。"""
    t = stats.ttest_1samp(D, 0, axis=1, alternative="greater").pvalue < 0.05
    w = stats.wilcoxon(D, axis=1, alternative="greater").pvalue < 0.05
    s = stats.binom.sf((D > 0).sum(1) - 1, n, 0.5) < 0.05
    return t.mean(), w.mean(), s.mean()


# ---------- 實驗 1 ----------
print("實驗 1：配對差 n = 15，中心位移 0.5")
normal = rng.normal(0.5, 1, (R, n))
heavy = 0.5 + rng.standard_t(2, (R, n))  # 自由度 2 的 t：重尾，偶爾有極端值
res = {"常態": rates(normal), "重尾（t，自由度 2）": rates(heavy)}
for k, v in res.items():
    print(f"  {k}：t 檢定 {v[0]:.4f}，Wilcoxon {v[1]:.4f}，符號檢定 {v[2]:.4f}")
fig, ax = plt.subplots(figsize=(8, 3.4))
w = 0.26
names = ["t 檢定", "Wilcoxon 符號等級", "符號檢定"]
colors = ["#2463a8", "#c0392b", "#9aa3ad"]
for j in range(3):
    ax.bar(np.arange(2) + (j - 1) * w, [v[j] for v in res.values()], w, color=colors[j], label=names[j])
ax.set_xticks(range(2), list(res.keys()))
ax.set(ylabel="檢定力", ylim=(0, 1), title="配對資料 n = 15、單尾 α = 0.05 的檢定力")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u10e-power.png")
plt.close(fig)

# ---------- 實驗 2 ----------
print("實驗 2：H₀ 成立（中心 0）的拒絕率")
for name, D in [("常態", rng.normal(0, 1, (R, n))), ("重尾", rng.standard_t(2, (R, n)))]:
    v = rates(D)
    print(f"  {name}：t {v[0]:.4f}，Wilcoxon {v[1]:.4f}，符號 {v[2]:.4f}（符號檢定離散，實際水準 {stats.binom.sf(11, 15, 0.5):.4f}）")

# ---------- 實驗 3 ----------
print("實驗 3：例題")
d = np.array([1.2, -0.4, 2.1, 0.8, -0.3, 1.5, 0.9, 2.4, -1.1, 1.8])
print(f"  完整例題：符號檢定 p = {stats.binom.sf(6, 10, 0.5):.4f}；Wilcoxon W⁺ = {stats.wilcoxon(d, alternative='greater').statistic:.0f}，"
      f"p = {stats.wilcoxon(d, alternative='greater').pvalue:.4f}；配對 t p = {stats.ttest_1samp(d, 0, alternative='greater').pvalue:.4f}")
A = [12, 15, 18, 20, 23]; B = [9, 10, 11, 13, 14, 16]
r = stats.mannwhitneyu(A, B, alternative="greater", method="exact")
print(f"  半完成例題：U_A = {r.statistic:.0f}，精確 p = {r.pvalue:.4f}")
# W⁺ 的分配：H₀ 下每個等級的符號各半
m = 10
signs = rng.integers(0, 2, (200_000, m))
Wp = (signs * np.arange(1, m + 1)).sum(1)
print(f"  n = 10 的 W⁺：平均 {Wp.mean():.3f}（{m * (m + 1) / 4}），變異數 {Wp.var():.3f}（{m * (m + 1) * (2 * m + 1) / 24}），P(W⁻ ≤ 8) ≈ {np.mean(55 - Wp <= 8):.4f}")

print(f"\n圖已存到 {OUT}")
