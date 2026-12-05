import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import gamma

# ==============================================================================
# 1. טעינת נתונים וכיול אנרגיה
# ==============================================================================
if not os.path.exists('Tl204_44gain.txt'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(script_dir, 'Tl204_44gain.txt')):
        os.chdir(script_dir)

def load_spectrum(filename):
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [line.strip() for line in f.readlines()]
    data_idx = lines.index('DATA:')
    counts = np.array([int(x) for x in lines[data_idx + 2:] if x != ''], dtype=float)
    return np.arange(len(counts), dtype=float), counts

ch, ba52 = load_spectrum('ba133_good_52gain.txt')
_,  am52 = load_spectrum('am241_good_first_try_52gain.txt')
_,  tl44 = load_spectrum('Tl204_44gain.txt')

# כיול לינאריות המגבר (Pulser = 0.1)
G_vals   = np.array([42.5, 43.0, 44.5, 46.0, 47.5])
ch_gain  = np.array([931.0, 1098.0, 1610.0, 2047.0, 2456.0])
err_gain = np.array([49.73, 43.18, 75.19, 84.98, 102.42])
popt_gain, pcov_gain = np.polyfit(G_vals, ch_gain, 1, w=1.0/err_gain, cov=True)
perr_gain = np.sqrt(np.diag(pcov_gain))

def gain_resp(G): return popt_gain[0] * G + popt_gain[1]
def gain_resp_err(G): return np.sqrt((G * perr_gain[0])**2 + perr_gain[1]**2 + 2.0 * G * pcov_gain[0, 1])

R52, dR52 = gain_resp(52.0), gain_resp_err(52.0)
R44, dR44 = gain_resp(44.0), gain_resp_err(44.0)
scale_52_to_44 = R52 / R44
dscale_52_to_44 = scale_52_to_44 * np.sqrt((dR52/R52)**2 + (dR44/R44)**2)

# התאמת פיקי כיול ב-Gain=52
def gauss_lin(x, A, mu, sigma, m, c):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2) + m * x + c

peak_specs = [
    (am52, 59.5409,  (420, 610),   [400, 500, 45, -1.0, 600]),
    (ba52, 80.9979,  (600, 800),   [2400, 690, 45, -18.0, 17000]),
    (ba52, 302.8508, (2460, 2780), [16, 2610, 50, -0.04, 120]),
    (ba52, 356.0129, (2880, 3210), [36, 3070, 65, -0.01, 40]),
    (ba52, 383.8485, (3210, 3450), [3, 3315, 35, -0.01, 35]),
]
E_cal, mu_cal, dmu_cal = [], [], []
for spec, E_true, (lo, hi), p0 in peak_specs:
    popt, pcov = curve_fit(gauss_lin, ch[lo:hi], spec[lo:hi], p0=p0,
                           sigma=np.sqrt(np.maximum(spec[lo:hi], 1.0)), absolute_sigma=True)
    E_cal.append(E_true)
    mu_cal.append(popt[1])
    dmu_cal.append(np.sqrt(pcov[1, 1]))

popt_E52, pcov_E52 = np.polyfit(mu_cal, E_cal, 1, w=1.0/np.array(dmu_cal), cov=True)
perr_E52 = np.sqrt(np.diag(pcov_E52))
a52, b52 = popt_E52
da52, db52 = perr_E52

a44 = a52 * scale_52_to_44
da44 = a44 * np.sqrt((da52/a52)**2 + (dscale_52_to_44/scale_52_to_44)**2)
b44, db44 = b52, db52

# ==============================================================================
# 2. הגדרת 3 פונקציות פרמי ופקטור הצורה של First-Forbidden Unique (2- -> 0+)
# ==============================================================================
m_e = 510.99895        # מסת אלקטרון [keV/c^2]
alpha = 1.0 / 137.035999
Z_daughter = 82        # גרעין הבת Pb-204
A_nucleus = 204
Q_lit = 763.7          # ערך ספרותי [keV]

T_tl = a44 * ch + b44
bg_mean = np.mean(tl44[2700:3800])
bg_err  = np.std(tl44[2700:3800]) / np.sqrt(len(tl44[2700:3800]))
N_net   = np.maximum(tl44 - bg_mean, 0.0)
dN_tl   = np.sqrt(np.maximum(tl44, 1.0) + bg_err**2)

E_tl = T_tl + m_e
p_tl = np.sqrt(np.maximum(E_tl**2 - m_e**2, 1e-6))

# פקטור צורה למעבר First-Forbidden Unique (Delta I = 2, Delta pi = yes):
# S_1(T_e) = p_e^2 + q_nu^2
q_nu = np.maximum(Q_lit - T_tl, 0.0)
S1_unique = p_tl**2 + q_nu**2

def fermi_no_coulomb(T):
    return np.ones_like(T, dtype=float)

def fermi_classical(T, Z=82):
    T_s = np.maximum(T, 1.0)
    E = T_s + m_e
    p = np.sqrt(E**2 - m_e**2)
    beta = p / E
    eta = alpha * Z / beta
    return (2.0 * np.pi * eta) / (1.0 - np.exp(-2.0 * np.pi * eta))

def fermi_relativistic(T, Z=82, A=204):
    T_s = np.maximum(T, 1.0)
    E = T_s + m_e
    p = np.sqrt(E**2 - m_e**2)
    beta = p / E
    eta = alpha * Z / beta
    S = np.sqrt(1.0 - (alpha * Z)**2)
    R_red = (1.2 * (A**(1.0/3.0))) / 386.159
    gamma_sq = np.abs(gamma(S + 1j * eta))**2
    return (2.0 * (1.0 + S) * ((2.0 * (p / m_e) * R_red)**(2.0 * (S - 1.0)))
            * np.exp(np.pi * eta) * gamma_sq / (gamma(2.0 * S + 1.0)**2))

fermi_models = [
    ("No Coulomb ($F = 1$)",            fermi_no_coulomb(T_tl),                        "#1f77b4", "--"),
    ("Classical Coulomb ($F_{class}$)", fermi_classical(T_tl, Z_daughter),             "#ff7f0e", "-."),
    ("Relativistic Dirac ($F_{rel}$)",  fermi_relativistic(T_tl, Z_daughter, A_nucleus), "#d62728", "-"),
]

# ==============================================================================
# 3. חישוב גרפי קורי והתאמה לינארית בחלון הנקי [500, 720] keV
# ==============================================================================
win_lo, win_hi = 500.0, 720.0
fit_mask = (T_tl >= win_lo) & (T_tl <= win_hi) & (N_net > 10)
dof = np.sum(fit_mask) - 2
idx_norm = np.argmin(np.abs(T_tl - win_lo))

results = []
print(f"=== השוואת 3 פונקציות פרמי עבור First-Forbidden Unique (חלון {int(win_lo)}-{int(win_hi)} keV) ===")
for label, F_val, color, ls in fermi_models:
    K = np.sqrt(N_net / (F_val * p_tl * E_tl * S1_unique))
    dK = np.where(N_net > 0, 0.5 * K * (dN_tl / np.maximum(N_net, 1.0)), np.inf)
    
    popt, pcov = np.polyfit(T_tl[fit_mask], K[fit_mask], 1, w=1.0/dK[fit_mask], cov=True)
    perr = np.sqrt(np.diag(pcov))
    
    m_k, c_k = popt
    T_max = -c_k / m_k
    dT_stat = T_max * np.sqrt((perr[1]/c_k)**2 + (perr[0]/m_k)**2 - 2.0*pcov[0,1]/(m_k*c_k))
    ch_end = (T_max - b44) / a44
    dT_sys = np.sqrt((ch_end * da44)**2 + db44**2)
    dT_tot = np.sqrt(dT_stat**2 + dT_sys**2)
    
    K_pred = np.polyval(popt, T_tl[fit_mask])
    chi2_red = np.sum(((K[fit_mask] - K_pred) / dK[fit_mask])**2) / dof
    r2 = 1.0 - np.sum((K[fit_mask] - K_pred)**2) / np.sum((K[fit_mask] - np.mean(K[fit_mask]))**2)
    
    results.append({
        "label": label, "F": F_val, "K": K, "dK": dK, "popt": popt,
        "T_max": T_max, "dT_stat": dT_stat, "dT_sys": dT_sys, "dT_tot": dT_tot,
        "chi2_red": chi2_red, "r2": r2, "color": color, "ls": ls,
        "norm": K[idx_norm]
    })
    print(f"{label:34s} | T_max = {T_max:6.2f} +- {dT_stat:4.2f} (stat) +- {dT_sys:5.2f} (sys) [tot: {dT_tot:5.2f}] | chi2/ndf = {chi2_red:6.2f} | R^2 = {r2:.5f}")

# ==============================================================================
# 4. הפקת גרף השוואה מרובע (4 פאנלים)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

# פאנל 1: פונקציות פרמי עצמן
T_grid = np.linspace(50, 820, 400)
axes[0, 0].plot(T_grid, fermi_no_coulomb(T_grid), color="#1f77b4", ls="--", lw=2, label="No Coulomb: $F = 1$")
axes[0, 0].plot(T_grid, fermi_classical(T_grid, 82), color="#ff7f0e", ls="-.", lw=2, label="Classical: $F_{class} = 2\\pi\\eta / (1 - e^{-2\\pi\\eta})$")
axes[0, 0].plot(T_grid, fermi_relativistic(T_grid, 82, 204), color="#d62728", ls="-", lw=2, label="Relativistic Dirac: $F_{rel}(Z'=82, E)$")
axes[0, 0].axvspan(win_lo, win_hi, color="yellow", alpha=0.18, label=f"Kurie Fit Window [{int(win_lo)}–{int(win_hi)} keV]")
axes[0, 0].set_title("1. Fermi Function $F(Z'=82, T_e)$ Comparison")
axes[0, 0].set_xlabel("Electron Kinetic Energy $T_e$ [keV]")
axes[0, 0].set_ylabel("Fermi Factor $F(Z', T_e)$")
axes[0, 0].legend(fontsize=9)
axes[0, 0].grid(True, alpha=0.3)

# פאנל 2: גרפי קורי מתוקני-צורה מנורמלים ב-500 keV + התאמות לינאריות
T_line = np.linspace(430, 785, 200)
for res in results:
    norm = res["norm"]
    axes[0, 1].plot(T_tl[250:2550], res["K"][250:2550] / norm, ".", color=res["color"], ms=1.8, alpha=0.35)
    axes[0, 1].plot(T_line, np.polyval(res["popt"], T_line) / norm, color=res["color"], ls=res["ls"], lw=2.2,
                    label=f"{res['label']}\n   $T_{{max}}={res['T_max']:.1f}$ keV ($\\chi^2/\\nu={res['chi2_red']:.1f}$)")
axes[0, 1].axvspan(win_lo, win_hi, color="yellow", alpha=0.18)
axes[0, 1].set_xlim(250, 820)
axes[0, 1].set_ylim(0, 1.8)
axes[0, 1].set_title("2. 1st-Forbidden Unique Kurie Plots $K_{1U}(T_e)/K_{1U}(500\\,\\mathrm{keV})$")
axes[0, 1].set_xlabel("Electron Kinetic Energy $T_e$ [keV]")
axes[0, 1].set_ylabel("Normalized $K_{1U}(T_e) = \\sqrt{N / (F \\cdot p \\cdot E \\cdot S_1)}$")
axes[0, 1].legend(fontsize=8.5, loc="upper right")
axes[0, 1].grid(True, alpha=0.3)

# פאנל 3: שאריות ההתאמה (Residuals)
for res in results:
    norm = res["norm"]
    resid = (res["K"][1200:2450] - np.polyval(res["popt"], T_tl[1200:2450])) / norm
    axes[1, 0].plot(T_tl[1200:2450], resid * 100.0, ".", color=res["color"], ms=2.4, alpha=0.6, label=res["label"])
axes[1, 0].axhline(0, color="black", lw=1.2)
axes[1, 0].axvspan(win_lo, win_hi, color="yellow", alpha=0.18, label=f"Fit Window [{int(win_lo)}–{int(win_hi)} keV]")
axes[1, 0].set_xlim(400, 770)
axes[1, 0].set_ylim(-6, 8)
axes[1, 0].set_title("3. Linearity Check: Fit Residuals $(K_{data} - K_{fit}) / K(500\\,\\mathrm{keV})$ [%]")
axes[1, 0].set_xlabel("Electron Kinetic Energy $T_e$ [keV]")
axes[1, 0].set_ylabel("Relative Residual [%]")
axes[1, 0].legend(fontsize=8.5, loc="upper right")
axes[1, 0].grid(True, alpha=0.3)

# פאנל 4: השוואת אנרגיות הקצה T_max מול הערך הספרותי Q_beta = 763.7 keV
y_pos = np.arange(len(results))
for i, res in enumerate(results):
    axes[1, 1].errorbar(res["T_max"], i, xerr=res["dT_tot"], fmt="o", color=res["color"],
                        ecolor=res["color"], elinewidth=2, capsize=5, alpha=0.45,
                        label="Total Error (stat + sys)" if i == 2 else "")
    axes[1, 1].errorbar(res["T_max"], i, xerr=res["dT_stat"], fmt="o", color=res["color"],
                        ecolor="black", elinewidth=2.5, capsize=4, markersize=8,
                        label="Stat Error only" if i == 2 else "")
    axes[1, 1].text(res["T_max"], i + 0.17, f"{res['T_max']:.2f} ± {res['dT_stat']:.2f} (stat) keV",
                    ha="center", fontsize=9, fontweight="bold", color=res["color"],
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

axes[1, 1].axvline(Q_lit, color="green", ls="--", lw=1.8, label="Literature $Q_\\beta(^{204}\\mathrm{Tl}) = 763.7$ keV")
axes[1, 1].set_yticks(y_pos)
axes[1, 1].set_yticklabels([r["label"] for r in results], fontsize=9.5)
axes[1, 1].set_ylim(-0.6, 2.7)
axes[1, 1].set_xlim(735, 790)
axes[1, 1].set_title("4. Extracted Endpoint $T_{max}$ (1st-Forbidden Unique)")
axes[1, 1].set_xlabel("Extracted Endpoint Energy $T_{max}$ [keV]")
axes[1, 1].legend(fontsize=8.5, loc="lower right")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fermi_first_forbidden_comparison.png", dpi=150)
plt.show()