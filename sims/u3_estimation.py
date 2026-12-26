"""U3　點估計的模擬驗證

需要：numpy、scipy、matplotlib
執行：python sims/u3_estimation.py
輸出：assets/fig/u3-*.png（講義用的圖），並在終端機印出數值檢查。

五個實驗：
  1. U(0, θ)：2X̄、X(n)、(n+1)/n X(n) 的偏誤和 MSE（推導 4.3）
  2. f(x) = θx^(θ−1)：動差估計 vs MLE，以及 MLE 的偏誤 nθ/(n−1)（完整例題）
  3. Poisson：λ̂ = X̄ 不偏，e^(−λ̂) 有偏誤（半完成例題 6.1）
  4. 平移指數：X(1) 的偏誤 1/n（半完成例題 6.2）
  5. 常態 σ² 的 MLE 偏誤；概似函數圖（推導 4.2、第 2 段的圖）
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Heiti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

OUT = Path(__file__).resolve().parent.parent / "assets" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2027)
R = 200_000


def report(name, est, theta, bias_th=None, mse_th=None):
    b, m = est.mean() - theta, np.mean((est - theta) ** 2)
    s = f"  {name:<22s} 偏誤 {b:+.4f}"
    if bias_th is not None:
        s += f"（理論 {bias_th:+.4f}）"
    s += f"  MSE {m:.4f}"
    if mse_th is not None:
        s += f"（理論 {mse_th:.4f}）"
    print(s)
    return m


# ---------- 實驗 1：U(0, θ) ----------
th, n = 10.0, 10
print(f"實驗 1：U(0, {th:g})，n = {n}")
X = rng.uniform(0, th, (R, n))
mom, mle = 2 * X.mean(axis=1), X.max(axis=1)
unb = (n + 1) / n * mle
report("2X̄", mom, th, 0, th**2 / (3 * n))
report("X(n)（MLE）", mle, th, -th / (n + 1), 2 * th**2 / ((n + 1) * (n + 2)))
report("(n+1)/n X(n)", unb, th, 0, th**2 / (n * (n + 2)))
fig, ax = plt.subplots(figsize=(8, 3.6))
bins = np.linspace(4, 16, 150)
for est, name, c in [(mom, r"$2\bar X$（動差法）", "#2463a8"), (mle, "X(n)（MLE）", "#c0392b"), (unb, "(n+1)/n·X(n)", "#1e8449")]:
    ax.hist(est, bins=bins, density=True, histtype="step", lw=2, color=c, label=name)
ax.axvline(th, color="k", ls="--", lw=1)
ax.set(xlabel="估計值", ylabel="密度", title="U(0, 10)、n = 10：三個估計量的抽樣分配（真值 10）")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "u3-unif.png")
plt.close(fig)

# ---------- 實驗 2：θx^(θ−1) ----------
print("實驗 2：f(x) = θx^(θ−1)，θ = 2")
th = 2.0
for n in (5, 50):
    U = rng.uniform(size=(R, n))
    Xb = U ** (1 / th)  # 反函數法：F(x) = x^θ
    xb = Xb.mean(axis=1)
    mom = xb / (1 - xb)
    mle = -n / np.log(Xb).sum(axis=1)
    print(f"  n = {n}")
    m1 = report("動差法 X̄/(1−X̄)", mom, th)
    m2 = report("MLE −n/Σln X", mle, th, th / (n - 1))
    report("不偏版 −(n−1)/Σln X", (n - 1) / n * mle, th, 0)
    print(f"    MSE 比值 動差/MLE = {m1 / m2:.3f}")

data = np.array([0.35, 0.62, 0.78, 0.85, 0.94])
sl = np.log(data).sum()
print(f"  完整例題資料：x̄ = {data.mean():.3f}，動差估計 {data.mean() / (1 - data.mean()):.3f}，"
      f"Σln x = {sl:.4f}，MLE {-5 / sl:.3f}，不偏版 {-4 / sl:.3f}，P(X > 1/2) 的 MLE {1 - 0.5 ** (-5 / sl):.3f}")
thg = np.linspace(0.3, 7, 400)
L = thg ** 5 * np.exp((thg - 1) * sl)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4))
ax[0].plot(thg, L, color="#2463a8", lw=2)
ax[1].plot(thg, np.log(L), color="#2463a8", lw=2)
for a, ttl in zip(ax, ["概似函數 L(θ)", r"對數概似 $\ell(\theta) = \ln L(\theta)$"]):
    a.axvline(-5 / sl, color="#c0392b", ls="--", lw=1)
    a.set(xlabel="θ", title=ttl)
ax[0].text(-5 / sl + 0.15, L.max() * 0.15, rf"$\hat\theta$ = {-5 / sl:.2f}", color="#c0392b")
fig.tight_layout()
fig.savefig(OUT / "u3-lik.png")
plt.close(fig)

# ---------- 實驗 3：Poisson ----------
print("實驗 3：Poisson(λ = 3)，e^(−λ̂) 的偏誤")
for n in (5, 100):
    lam_hat = rng.poisson(3, (R, n)).mean(axis=1)
    exact = np.exp(-n * 3 * (1 - np.exp(-1 / n)))
    print(f"  n = {n:>3}：E[λ̂] = {lam_hat.mean():.4f}（理論 3）；E[e^(−λ̂)] = {np.exp(-lam_hat).mean():.4f}"
          f"（精確 {exact:.4f}），e^(−3) = {np.exp(-3):.4f}，偏誤 {np.exp(-lam_hat).mean() - np.exp(-3):+.4f}")
print(f"  半完成例題資料：λ̂ = {47 / 40:.3f}，e^(−λ̂) = {np.exp(-47 / 40):.4f}，觀察比例 {12 / 40:.3f}")

# ---------- 實驗 4：平移指數 ----------
print("實驗 4：平移指數 θ = 2.4，n = 5")
th, n = 2.4, 5
X = th + rng.exponential(1, (R, n))
report("X(1)（MLE）", X.min(axis=1), th, 1 / n, 2 / n**2)
mom = X.mean(axis=1) - 1
report("X̄ − 1（動差法）", mom, th, 0, 1 / n)
print(f"  動差估計大於最小觀察值（不可能的 θ）的比例：{np.mean(mom > X.min(axis=1)):.4f}")

# ---------- 實驗 5：常態 σ² ----------
print("實驗 5：N(0, 4)，n = 5 的 σ² 估計")
X = rng.normal(0, 2, (R, 5))
report("MLE（除以 n）", X.var(axis=1), 4.0, -4 / 5, None)
report("S²（除以 n−1）", X.var(axis=1, ddof=1), 4.0, 0, 2 * 16 / 4)

print(f"\n圖已存到 {OUT}")
