"""U0-A　變數變換的模擬驗證

用亂數把講義裡推導出來的結論「做出來」，再和理論 pdf 疊在一起比較。
需要：numpy、scipy、matplotlib
執行：python sims/u0a_transform.py
輸出：assets/fig/u0a-*.png（講義用的圖），並在終端機印出數值檢查。

四個實驗：
  1. 為什麼要乘 |h'(y)|：Y = -ln X 把 (0,1) 拉長成 (0,∞)，密度跟著被攤薄
  2. 完整例題：X ~ U(-1, 2)，Y = X²（非一對一，要分段）
  3. Z² ~ χ²₁（推導 2）
  4. 機率積分轉換與逆轉換抽樣（推導 3、練習 7）
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # 不開視窗，直接存檔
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
HIST = dict(bins=80, density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3, label="模擬直方圖")
CURVE = dict(color="#c0392b", lw=2.2, label="推導出的 pdf")


def ks_line(name, sample, cdf):
    """KS 檢定：p 值很小（例如 < 0.001）代表模擬結果和推導不合"""
    p = stats.kstest(sample, cdf).pvalue
    print(f"  {name:<34s} KS 檢定 p 值 = {p:.3f}  {'✓ 符合' if p > 1e-3 else '✗ 不符合，推導可能有錯'}")


# ---------- 實驗 1：為什麼要乘 |h'(y)| ----------
print("實驗 1：Y = -ln X，X ~ U(0,1)")
X = rng.uniform(size=N)
Y = -np.log(X)
ks_line("Y ~ Exp(1)", Y, stats.expon.cdf)

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
xs = np.linspace(0.005, 1, 400)
ax[0].plot(xs, -np.log(xs), color="#2463a8", lw=2)
for x0, col in [(0.05, "#c0392b"), (0.5, "#1e8449")]:
    dx = 0.05
    y_hi, y_lo = -np.log(x0), -np.log(x0 + dx)
    ax[0].axvspan(x0, x0 + dx, color=col, alpha=0.25)
    ax[0].axhspan(y_lo, y_hi, color=col, alpha=0.25)
    ax[0].annotate(f"寬 {dx} → 高 {y_hi - y_lo:.2f}", (x0 + dx, y_lo), xytext=(x0 + 0.17, y_lo + 0.55),
                   color=col, fontsize=10, arrowprops=dict(arrowstyle="->", color=col))
ax[0].set(xlim=(0, 1), ylim=(0, 4.2), xlabel="x", ylabel=r"$y=-\ln x$",
          title="同樣寬 0.05 的區間，靠近 0 的被拉長很多")
ax[1].hist(Y[Y < 6], **HIST)
ys = np.linspace(0, 6, 300)
ax[1].plot(ys, np.exp(-ys), **CURVE)
ax[1].set(xlim=(0, 6), xlabel="y", title="機率不變，區間被拉長，密度就變小")
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "u0a-stretch.png")
plt.close(fig)

# ---------- 實驗 2：完整例題 X ~ U(-1, 2)，Y = X² ----------
print("實驗 2：完整例題 Y = X²，X ~ U(-1, 2)")
Y2 = rng.uniform(-1, 2, N) ** 2


def f_example(y):
    y = np.asarray(y, float)
    return np.where((y > 0) & (y < 1), 1 / (3 * np.sqrt(np.clip(y, 1e-12, None))),
                    np.where((y >= 1) & (y < 4), 1 / (6 * np.sqrt(np.clip(y, 1e-12, None))), 0.0))


def F_example(y):
    y = np.clip(np.asarray(y, float), 0, 4)
    return np.where(y < 1, 2 * np.sqrt(y) / 3, (np.sqrt(y) + 1) / 3)


ks_line("Y 的 CDF 符合分段公式", Y2, F_example)
print(f"  P(Y > 1)：模擬 {np.mean(Y2 > 1):.4f}，理論 1/3 = {1/3:.4f}")

fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.hist(Y2, bins=np.linspace(0, 4, 81), density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3, label="模擬直方圖")
y_a, y_b = np.linspace(0.02, 0.999, 300), np.linspace(1.001, 4, 300)
ax.plot(y_a, f_example(y_a), color="#c0392b", lw=2.2, label="推導出的 pdf")
ax.plot(y_b, f_example(y_b), color="#c0392b", lw=2.2)
ax.axvline(1, color="#5f6670", ls="--", lw=1)
ax.text(0.35, 1.25, "兩個分支\n(-√y 和 +√y)", ha="center", fontsize=10)
ax.text(2.5, 0.42, "只剩 +√y 一個分支", ha="center", fontsize=10)
ax.text(1.04, 1.6, "y = 1 密度跳一半", fontsize=10, color="#5f6670")
ax.set(xlim=(0, 4), ylim=(0, 2), xlabel="y", ylabel="密度", title="Y = X²，X ~ U(-1, 2)")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "u0a-example.png")
plt.close(fig)

# ---------- 實驗 3：Z² ~ χ²₁ ----------
print("實驗 3：Z² ~ χ²₁")
Z2 = rng.standard_normal(N) ** 2
ks_line("Z² ~ χ²₁ = Gamma(1/2, 2)", Z2, stats.chi2(1).cdf)
print(f"  E[Z²]：模擬 {Z2.mean():.4f}，理論 1；Var(Z²)：模擬 {Z2.var():.4f}，理論 2")
fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.hist(Z2[Z2 < 6], bins=np.linspace(0, 6, 91), density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3, label="模擬直方圖")
ys = np.linspace(0.02, 6, 400)
ax.plot(ys, stats.chi2(1).pdf(ys), **CURVE)
ax.set(xlim=(0, 6), ylim=(0, 2.2), xlabel="y", ylabel="密度", title=r"Z² 的分布和 $\chi^2_1$ 的 pdf（在 0 附近趨近無限大）")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u0a-chi2.png")
plt.close(fig)

# ---------- 實驗 4：機率積分轉換、逆轉換抽樣 ----------
print("實驗 4：機率積分轉換與逆轉換抽樣")
G = rng.gamma(shape=3, scale=2, size=N)          # 隨便一個連續分配
Ug = stats.gamma(3, scale=2).cdf(G)              # F(X)
ks_line("F(X) ~ U(0,1)，X ~ Gamma(3, 2)", Ug, stats.uniform.cdf)
theta = 3.0
Xinv = np.sqrt(-theta * np.log(1 - rng.uniform(size=N)))   # 練習 7
ks_line("√(−θ ln(1−U)) 的 CDF = 1 − e^{−x²/θ}", Xinv, lambda v: 1 - np.exp(-np.clip(v, 0, None) ** 2 / theta))

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
ax[0].hist(Ug, bins=40, density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3, label="F(X) 的直方圖")
ax[0].axhline(1, **{**CURVE, "label": "U(0,1) 的 pdf"})
ax[0].set(ylim=(0, 1.4), xlabel="u", title="X ~ Gamma(3, 2)，F(X) 變成均勻")
ax[0].legend(loc="lower center")
xs = np.linspace(0, 6, 300)
ax[1].hist(Xinv, bins=80, density=True, color="#9ab8d8", edgecolor="white", linewidth=0.3, label=r"$X=\sqrt{-\theta\ln(1-U)}$")
ax[1].plot(xs, 2 * xs / theta * np.exp(-xs ** 2 / theta), **{**CURVE, "label": r"$(2x/\theta)\,e^{-x^2/\theta}$"})
ax[1].set(xlim=(0, 6), xlabel="x", title="逆轉換：用均勻亂數造出指定分配（θ = 3）")
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "u0a-pit.png")
plt.close(fig)

print(f"\n圖已存到 {OUT}")
