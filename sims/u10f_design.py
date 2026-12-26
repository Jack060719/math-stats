"""U10-F　研究設計、報表判讀與管制圖的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u10f_design.py
輸出：assets/fig/u10f-*.png（講義用的圖），並在終端機印出數值檢查。

四個實驗：
  1. x̄ 管制圖：ARL₀、偏移 1σ 時的 ARL₁；d₂ 常數；示意圖（第 2 段的圖）
  2. 兩組 95% CI 稍微重疊、但 t 檢定顯著的頻率；誤差線圖（第 9 段的圖）
  3. Simpson 悖論的數字
  4. 完整例題和風格題 2 的數字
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


def run_length(delta, n, R=20_000, maxlen=5000):
    """製程平均偏移 delta·σ，子群大小 n，3σ 界限：回傳平均連串長度。"""
    lens = np.empty(R)
    p = stats.norm.sf(3 - delta * np.sqrt(n)) + stats.norm.cdf(-3 - delta * np.sqrt(n))
    # 每一組獨立，連串長度是幾何分配；直接逐組模擬 X̄ 以核對
    for r in range(R):
        k = 0
        while k < maxlen:
            k += 1
            z = rng.normal(delta * np.sqrt(n), 1)  # (X̄ − μ₀)/(σ/√n)
            if abs(z) > 3:
                break
        lens[r] = k
    return lens.mean(), 1 / p


# ---------- 實驗 1 ----------
print("實驗 1：x̄ 管制圖（3σ 界限）")
sim0 = rng.geometric(2 * stats.norm.sf(3), 200_000).mean()
print(f"  製程穩定：ARL₀ 模擬 {sim0:.1f}，理論 {1 / (2 * stats.norm.sf(3)):.1f}")
for n in (5, 10):
    s, t = run_length(1.0, n)
    print(f"  n = {n:2d}、偏移 1σ：ARL₁ 模擬 {s:.2f}，理論 {t:.2f}")
for n in (4, 5):
    X = rng.normal(0, 1, (200_000, n))
    print(f"  n = {n}：E[R]/σ ≈ {np.ptp(X, axis=1).mean():.3f}（d₂ 表值 {dict([(4, 2.059), (5, 2.326)])[n]}），A₂ = 3/(d₂√n) = {3 / (np.ptp(X, axis=1).mean() * np.sqrt(n)):.3f}")
# 示意圖：前 15 組穩定，之後平均上移 1σ
mu0, sig, n = 50.0, 1.76, 5
g = np.concatenate([rng.normal(mu0, sig, (15, n)), rng.normal(mu0 + sig, sig, (10, n))])
xb = g.mean(axis=1)
ucl, lcl = mu0 + 3 * sig / np.sqrt(n), mu0 - 3 * sig / np.sqrt(n)
out = (xb > ucl) | (xb < lcl)
print(f"  示意圖：超出界限的組別 {[int(i) + 1 for i in np.where(out)[0]]}；第 16–25 組在中心線以上的有 {int((xb[15:] > mu0).sum())} 組")
fig, ax = plt.subplots(figsize=(8, 3.4))
k = np.arange(1, 26)
ax.plot(k, xb, "o-", color="#2463a8", ms=4, lw=1)
ax.plot(k[out], xb[out], "o", color="#c0392b", ms=8)
for y, lab in [(ucl, "UCL"), (mu0, "CL"), (lcl, "LCL")]:
    ax.axhline(y, color="#5f6670" if lab == "CL" else "#c0392b", ls="-" if lab == "CL" else "--", lw=1)
    ax.text(25.6, y, lab, va="center", fontsize=9)
ax.axvline(15.5, color="#999", ls=":", lw=1)
ax.text(15.7, lcl + 0.2, "平均上移 1σ", fontsize=9, color="#5f6670")
ax.set(xlabel="組別", ylabel=r"$\bar x$", xlim=(0, 27), title=r"$\bar x$ 管制圖（n = 5）")
fig.tight_layout()
fig.savefig(OUT / "u10f-xbar.png")
plt.close(fig)

# ---------- 實驗 2 ----------
print("實驗 2：兩組各 25 個、σ = 10、真正差距 6")
R = 50_000
A = rng.normal(50, 10, (R, 25)); B = rng.normal(56, 10, (R, 25))
ma, mb = A.mean(1), B.mean(1)
sa, sb = A.std(1, ddof=1), B.std(1, ddof=1)
tc = stats.t.isf(0.025, 24)
overlap = (ma + tc * sa / 5) > (mb - tc * sb / 5)
sig_t = stats.ttest_ind(A, B, axis=1).pvalue < 0.05
print(f"  t 檢定顯著的比例 {sig_t.mean():.4f}；其中 95% CI 仍然重疊的比例 {np.mean(overlap[sig_t]):.4f}")
print(f"  「CI 重疊就不顯著」這條錯誤規則的實際水準（H₀ 成立時）：", end="")
A0 = rng.normal(50, 10, (R, 25)); B0 = rng.normal(50, 10, (R, 25))
nov = (A0.mean(1) + tc * A0.std(1, ddof=1) / 5) < (B0.mean(1) - tc * B0.std(1, ddof=1) / 5)
nov |= (B0.mean(1) + tc * B0.std(1, ddof=1) / 5) < (A0.mean(1) - tc * A0.std(1, ddof=1) / 5)
print(f"{nov.mean():.4f}（遠小於 0.05，太保守）")
# 找一組「CI 重疊但顯著」的樣本畫圖
idx = np.where(overlap & sig_t)[0][0]
a, b = A[idx], B[idx]
p = stats.ttest_ind(a, b).pvalue
print(f"  圖用的樣本：平均 {a.mean():.2f}、{b.mean():.2f}；SD {a.std(ddof=1):.2f}、{b.std(ddof=1):.2f}；t 檢定 p = {p:.4f}")
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
for axi, (lab, f) in zip(ax, [("±1 SD", lambda v: v.std(ddof=1)), ("±1 SE", lambda v: v.std(ddof=1) / 5),
                               ("95% CI", lambda v: tc * v.std(ddof=1) / 5)]):
    axi.errorbar([0, 1], [a.mean(), b.mean()], yerr=[f(a), f(b)], fmt="o", color="#2463a8", capsize=8, lw=2)
    axi.set_xticks([0, 1], ["組 1", "組 2"])
    axi.set(title=f"誤差線 = {lab}", xlim=(-0.6, 1.6))
ax[0].set_ylabel("平均")
fig.suptitle(f"同一份資料，三種誤差線（t 檢定 p = {p:.3f}）", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "u10f-errorbars.png")
plt.close(fig)

# ---------- 實驗 3 ----------
print("實驗 3：Simpson 悖論")
tab = {"A": [(90, 100), (120, 200)], "B": [(170, 200), (50, 100)]}
for m, rows in tab.items():
    s = [x / n for x, n in rows]
    tot = sum(x for x, _ in rows) / sum(n for _, n in rows)
    print(f"  機器 {m}：簡單 {s[0]:.0%}、困難 {s[1]:.0%}、合併 {tot:.1%}")

# ---------- 實驗 4 ----------
print("實驗 4：例題")
print(f"  完整例題：UCL = {50.2 + 0.577 * 4.1:.3f}，LCL = {50.2 - 0.577 * 4.1:.3f}，σ̂ = {4.1 / 2.326:.3f}")
print(f"  風格題 2：界限 {100 - 6}、{100 + 6}；μ = 104 時超出機率 {stats.norm.sf(1) + stats.norm.cdf(-5):.4f}；連續 8 點在上方 {0.5 ** 8:.4f}")

print(f"\n圖已存到 {OUT}")
