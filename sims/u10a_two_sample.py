"""U10-A　兩母體推論的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u10a_two_sample.py
輸出：assets/fig/u10a-welch.png（講義用的圖），並在終端機印出數值檢查。

四個實驗：
  1. 合併 t vs Welch t：樣本數不等、變異數不等時的型一錯誤率（第 2 段的圖）
  2. 配對 vs 獨立：前後測相關時的檢定力
  3. F 檢定：常態 vs 非常態母體的型一錯誤率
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
R = 100_000


def rej_rates(n1, n2, ratio):
    """σ₁²/σ₂² = ratio，H₀ 成立，回傳（合併 t, Welch t）的拒絕率。"""
    X = rng.normal(0, np.sqrt(ratio), (R, n1))
    Y = rng.normal(0, 1, (R, n2))
    pool = stats.ttest_ind(X, Y, axis=1).pvalue
    welch = stats.ttest_ind(X, Y, axis=1, equal_var=False).pvalue
    return np.mean(pool < 0.05), np.mean(welch < 0.05)


# ---------- 實驗 1 ----------
print("實驗 1：H₀ 成立，α = 0.05 的型一錯誤率（n₁ = 5，n₂ = 20）")
ratios = [1 / 9, 1 / 4, 1 / 2, 1, 2, 4, 9]
res = [rej_rates(5, 20, r) for r in ratios]
for r, (p, w) in zip(ratios, res):
    print(f"  σ₁²/σ₂² = {r:5.3f}：合併 t {p:.4f}，Welch t {w:.4f}")
p, w = rej_rates(12, 12, 9)
print(f"  n₁ = n₂ = 12、σ₁²/σ₂² = 9：合併 t {p:.4f}，Welch t {w:.4f}")
fig, ax = plt.subplots(figsize=(8, 3.6))
xs = np.log2(ratios)
ax.plot(xs, [r[0] for r in res], "o-", color="#c0392b", lw=1.8, label="合併 t（假設變異數相等）")
ax.plot(xs, [r[1] for r in res], "s-", color="#2463a8", lw=1.8, label="Welch t")
ax.axhline(0.05, color="#5f6670", ls=":", lw=1)
ax.set_xticks(xs, ["1/9", "1/4", "1/2", "1", "2", "4", "9"])
ax.set(xlabel=r"變異數比 $\sigma_1^2/\sigma_2^2$（第 1 組只有 5 個，第 2 組 20 個）", ylabel="實際型一錯誤率",
       title=r"$H_0$ 成立時的拒絕率（名目 α = 0.05）")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u10a-welch.png")
plt.close(fig)

# ---------- 實驗 2 ----------
print("實驗 2：前後測 σ = 10、相關 0.8、真正差距 3，n = 20，單尾 α = 0.05")
cov = 100 * np.array([[1, 0.8], [0.8, 1]])
Z = rng.multivariate_normal([3, 0], cov, size=(R, 20))
B, A = Z[..., 0], Z[..., 1]
D = B - A
tp = D.mean(1) / (D.std(1, ddof=1) / np.sqrt(20))
paired = np.mean(tp > stats.t.isf(0.05, 19))
ind = np.mean(stats.ttest_ind(B, A, axis=1, alternative="greater").pvalue < 0.05)
print(f"  配對 t 的檢定力 {paired:.4f}；錯用獨立 t 的檢定力 {ind:.4f}")
print(f"  配對 SE 理論 {np.sqrt(40 / 20):.3f}，模擬 SD(D̄) {D.mean(1).std():.3f}；獨立 SE 理論 {np.sqrt(10):.3f}")

# ---------- 實驗 3 ----------
print("實驗 3：F 檢定（雙尾 α = 0.05，n₁ = n₂ = 10）在 H₀ 下的拒絕率")
lo, hi = stats.f.ppf(0.025, 9, 9), stats.f.isf(0.025, 9, 9)
for name, gen in [("常態", lambda: rng.normal(0, 1, (R, 10))), ("指數", lambda: rng.exponential(1, (R, 10)))]:
    F = gen().var(1, ddof=1) / gen().var(1, ddof=1)
    print(f"  {name}：{np.mean((F < lo) | (F > hi)):.4f}")

# ---------- 實驗 4 ----------
print("實驗 4：例題")
A_ = np.array([12.3, 11.8, 12.6, 12.1, 12.4, 11.9])
B_ = np.array([11.6, 11.9, 11.2, 11.8, 11.5, 12.0, 11.4])
r = stats.ttest_ind(A_, B_)
rw = stats.ttest_ind(A_, B_, equal_var=False)
print(f"  完整例題：F = {A_.var(ddof=1) / B_.var(ddof=1):.3f}；合併 t = {r.statistic:.3f}，p = {r.pvalue:.4f}；Welch t = {rw.statistic:.3f}，df = {rw.df:.1f}，p = {rw.pvalue:.4f}")
bef = np.array([82, 75, 90, 68, 77, 85, 73, 80])
aft = np.array([78, 73, 85, 67, 72, 83, 70, 77])
rp = stats.ttest_rel(bef, aft, alternative="greater")
ri = stats.ttest_ind(bef, aft, alternative="greater")
print(f"  半完成例題 6.1：配對 t = {rp.statistic:.3f}，p = {rp.pvalue:.5f}；錯用獨立 t = {ri.statistic:.3f}，p = {ri.pvalue:.4f}")
p1, p2, pp = 0.18, 0.12, 0.15
z = (p1 - p2) / np.sqrt(pp * (1 - pp) * 2 / 300)
print(f"  半完成例題 6.2：z = {z:.3f}，p = {2 * stats.norm.sf(z):.4f}")
# 用模擬核對兩比例 z 檢定在 H₀ 下的水準（p = 0.15，各 300）
x1 = rng.binomial(300, 0.15, R); x2 = rng.binomial(300, 0.15, R)
pph = (x1 + x2) / 600
zz = (x1 - x2) / 300 / np.sqrt(pph * (1 - pph) * 2 / 300)
print(f"  兩比例 z 檢定在 H₀ 下的拒絕率 {np.mean(np.abs(zz) > 1.96):.4f}")

print(f"\n圖已存到 {OUT}")
