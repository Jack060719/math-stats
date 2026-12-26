"""U0-C　動差生成函數與順序統計量的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u0c_mgf_order.py
輸出：assets/fig/u0c-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. 5 個 U(0,1) 排序後，第 k 小 ~ Beta(k, 6 − k)（第 2 段的圖、推導 4.4）
  2. 三個 Exp(6) 元件：串聯、2-out-of-3、並聯（完整例題）
  3. MGF：樣本平均 e^{tX} 和理論 MGF；三個 Exp(2) 的和 ~ Gamma(3, 2)（推導 4.3、風格題 2）
  4. 4 個 U(0,1) 的全距 ~ Beta(3, 2)（半完成例題 6.2）
  5. 2-out-of-3 系統可靠度、Poisson 條件分配（練習 6、練習 3）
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
N = 200_000
COLORS = ["#2463a8", "#1e8449", "#c0392b", "#8e44ad", "#d35400"]


def ks_line(name, sample, cdf):
    p = stats.kstest(sample, cdf).pvalue
    print(f"  {name:<34s} KS 檢定 p 值 = {p:.3f}  {'✓ 符合' if p > 1e-3 else '✗ 不符合，推導可能有錯'}")


# ---------- 實驗 1：均勻分配的順序統計量 ----------
print("實驗 1：5 個 U(0,1) 的順序統計量")
S = np.sort(rng.uniform(size=(N, 5)), axis=1)
fig, ax = plt.subplots(figsize=(8, 3.8))
xs = np.linspace(0, 1, 300)
for k in range(1, 6):
    ks_line(f"X({k}) ~ Beta({k}, {6 - k})", S[:, k - 1], stats.beta(k, 6 - k).cdf)
    ax.hist(S[:, k - 1], bins=80, density=True, color=COLORS[k - 1], alpha=0.25)
    ax.plot(xs, stats.beta(k, 6 - k).pdf(xs), color=COLORS[k - 1], lw=2, label=f"X({k}) ~ Beta({k},{6 - k})")
ax.set(xlim=(0, 1), ylim=(0, 6.2), xlabel="y", ylabel="密度", title="5 個均勻亂數排序後：直方圖（淡色）和 Beta pdf（實線）")
ax.legend(fontsize=9, ncol=5, loc="upper center")
fig.tight_layout()
fig.savefig(OUT / "u0c-order.png")
plt.close(fig)

# ---------- 實驗 2：三個指數元件的系統 ----------
print("實驗 2：三個 Exp(6) 元件（完整例題）")
L = np.sort(rng.exponential(6, size=(N, 3)), axis=1)
ser, two, par = L[:, 0], L[:, 1], L[:, 2]
ks_line("串聯 X(1) ~ Exp(2)", ser, stats.expon(scale=2).cdf)
ks_line("2-of-3 X(2) 的 CDF", two, lambda y: 1 - 3 * np.exp(-np.clip(y, 0, None) / 3) + 2 * np.exp(-np.clip(y, 0, None) / 2))
ks_line("並聯 X(3) 的 CDF = (1−e^{−y/6})³", par, lambda y: (1 - np.exp(-np.clip(y, 0, None) / 6)) ** 3)
print(f"  平均壽命：串聯 {ser.mean():.3f}（理論 2）、2-of-3 {two.mean():.3f}（理論 5）、並聯 {par.mean():.3f}（理論 11）")
print(f"  P(並聯 > 10)：模擬 {np.mean(par > 10):.4f}，理論 {1 - (1 - np.exp(-10 / 6)) ** 3:.4f}")

fig, ax = plt.subplots(figsize=(8, 3.8))
ys = np.linspace(0.01, 40, 400)
pdfs = [np.exp(-ys / 2) / 2, np.exp(-ys / 3) - np.exp(-ys / 2), 3 * (1 - np.exp(-ys / 6)) ** 2 * np.exp(-ys / 6) / 6]
for data, pdf, name, m, c in zip([ser, two, par], pdfs, ["串聯 X(1)", "2-out-of-3 X(2)", "並聯 X(3)"], [2, 5, 11], COLORS[:3]):
    ax.hist(data[data < 40], bins=120, density=True, color=c, alpha=0.22)
    ax.plot(ys, pdf, color=c, lw=2, label=f"{name}，平均 {m} 年")
    ax.axvline(m, color=c, ls="--", lw=1)
ax.set(xlim=(0, 40), ylim=(0, 0.5), xlabel="系統壽命（年）", ylabel="密度", title="三個 Exp(平均 6 年) 元件組成的系統")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u0c-system.png")
plt.close(fig)

# ---------- 實驗 3：MGF ----------
print("實驗 3：MGF 與指數和")
G = rng.gamma(3, 2, N)
ts = np.linspace(-0.6, 0.42, 60)
emp = np.array([np.mean(np.exp(t * G)) for t in ts])
theo = (1 - 2 * ts) ** -3.0
for t0 in (-0.5, 0.1, 0.2):
    print(f"  M({t0:+.1f})：樣本平均 e^(tX) = {np.mean(np.exp(t0 * G)):.4f}，理論 (1−2t)^(−3) = {(1 - 2 * t0) ** -3:.4f}")
T3 = rng.exponential(2, size=(N, 3)).sum(axis=1)
ks_line("三個 Exp(2) 的和 ~ Gamma(3, 2)", T3, stats.gamma(3, scale=2).cdf)
print(f"  P(和 > 8)：模擬 {np.mean(T3 > 8):.4f}，理論 13e^(−4) = {13 * np.exp(-4):.4f}")
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
ax[0].plot(ts, emp, "o", ms=3, color="#2463a8", label=r"樣本平均 $e^{tX}$")
ax[0].plot(ts, theo, color="#c0392b", lw=2, label=r"$(1-2t)^{-3}$")
ax[0].axvline(0.5, color="#5f6670", ls="--", lw=1)
ax[0].text(0.43, 2, "t = 1/β\nMGF 發散", fontsize=9, color="#5f6670", ha="right")
ax[0].set(xlabel="t", ylim=(0, 30), title="X ~ Gamma(3, 2) 的 MGF")
ax[0].legend()
xs = np.linspace(0, 30, 300)
ax[1].hist(T3[T3 < 30], bins=80, density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3, label="三個 Exp(2) 的和")
ax[1].plot(xs, stats.gamma(3, scale=2).pdf(xs), color="#c0392b", lw=2, label="Gamma(3, 2)")
ax[1].set(xlabel="總時間", title=r"MGF 相乘：$[(1-2t)^{-1}]^3$ = Gamma(3, 2)")
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "u0c-mgf.png")
plt.close(fig)

# ---------- 實驗 4：全距 ----------
print("實驗 4：4 個 U(0,1) 的全距（半完成例題 6.2）")
S4 = np.sort(rng.uniform(size=(N, 4)), axis=1)
R = S4[:, 3] - S4[:, 0]
ks_line("R ~ Beta(3, 2)", R, stats.beta(3, 2).cdf)
print(f"  E[R]：模擬 {R.mean():.4f}，理論 0.6；P(R > 1/2)：模擬 {np.mean(R > 0.5):.4f}，理論 0.6875")

# ---------- 實驗 5：系統可靠度、Poisson 條件分配 ----------
print("實驗 5：2-out-of-3 可靠度、Poisson 條件分配（練習 6、練習 3）")
works = rng.uniform(size=(N, 3)) < 0.9
print(f"  2-out-of-3 可靠度：模擬 {np.mean(works.sum(axis=1) >= 2):.4f}，理論 0.972")
Xp, Yp = rng.poisson(2, N), rng.poisson(3, N)
keep = Xp[(Xp + Yp) == 4]
print(f"  P(X = 1 | X + Y = 4)：模擬 {np.mean(keep == 1):.4f}，理論 0.3456（{keep.size} 個樣本）")

print(f"\n圖已存到 {OUT}")
