import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import gamma
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

# ==============================================================================
# 0. הגדרת תיקיית העבודה (מוודא שהקבצים יימצאו גם אם מריצים מתיקיית-אב ב-VSCode)
# ==============================================================================
if not os.path.exists('Tl204_44gain.txt'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(script_dir, 'Tl204_44gain.txt')):
        os.chdir(script_dir)

# ==============================================================================
# 1. פונקציות טעינת נתונים מקובצי ה-MCA ומקובץ הכיול הלינארי
# ==============================================================================
def load_spectrum(filename):
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [line.strip() for line in f.readlines()]
    data_idx = lines.index('DATA:')
    counts = np.array([int(x) for x in lines[data_idx + 2:] if x != ''], dtype=float)
    channels = np.arange(len(counts), dtype=float)
    return channels, counts

def load_linearity_tables(docx_filename='מדידות הכיול הלינארי.docx'):
    try:
        import docx
        if os.path.exists(docx_filename):
            doc = docx.Document(docx_filename)
            t0 = [[c.text.strip() for c in r.cells] for r in doc.tables[0].rows[1:]]
            t1 = [[c.text.strip() for c in r.cells] for r in doc.tables[1].rows[1:]]
            V_p  = np.array([float(row[0]) for row in t0])
            ch_p = np.array([float(row[1]) for row in t0])
            er_p = np.array([float(row[2]) for row in t0])
            G_v  = np.array([float(row[0]) for row in t1])
            ch_g = np.array([float(row[1]) for row in t1])
            er_g = np.array([float(row[2]) for row in t1])
            return V_p, ch_p, er_p, G_v, ch_g, er_g
    except Exception:
        pass

    # ערכי גיבוי זהים לטבלאות שבקובץ "מדידות הכיול הלינארי.docx"
    V_p  = np.array([0.05, 0.10, 0.15, 0.20])
    ch_p = np.array([877.0, 1748.0, 2593.0, 3542.0])
    er_p = np.array([83.0, 80.0, 90.6, 88.71])

    G_v  = np.array([42.5, 43.0, 44.5, 46.0, 47.5])
    ch_g = np.array([931.0, 1098.0, 1610.0, 2047.0, 2456.0])
    er_g = np.array([49.73, 43.18, 75.19, 84.98, 102.42])
    return V_p, ch_p, er_p, G_v, ch_g, er_g

ch, ba52 = load_spectrum('ba133_good_52gain.txt')
_,  am52 = load_spectrum('am241_good_first_try_52gain.txt')
_,  cs43 = load_spectrum('cs137_weird_43gain.txt')
_,  tl44 = load_spectrum('Tl204_44gain.txt')

V_pulser, ch_pulser, err_pulser, G_vals, ch_gain, err_gain = load_linearity_tables()

# ==============================================================================
# 2. גרף 1: סקירה כללית של כל ארבעת הספקטרומים בסקאלה לוגריתמית
# ==============================================================================
fig1, axes1 = plt.subplots(2, 2, figsize=(15, 10))
spectra_info = [
    (axes1[0, 0], ba52, 'Ba-133 (Gain 52)'),
    (axes1[0, 1], am52, 'Am-241 (Gain 52)'),
    (axes1[1, 0], cs43, 'Cs-137 (Gain 43 - weird)'),
    (axes1[1, 1], tl44, 'Tl-204 (Gain 44)'),
]
for ax, spec, title in spectra_info:
    ax.plot(ch, spec, color='black', lw=0.8)
    ax.set_title(title)
    ax.set_xlabel('MCA Channel')
    ax.set_ylabel('Counts')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('all_spectra_overview.png', dpi=150)

# ==============================================================================
# 3. כיול לינאריות MCA ולינאריות המגבר (Gain)
# ==============================================================================
# התאמה לינארית ל-MCA (Gain קבוע = 45)
popt_mca, pcov_mca = np.polyfit(V_pulser, ch_pulser, 1, w=1.0/err_pulser, cov=True)
perr_mca = np.sqrt(np.diag(pcov_mca))

# התאמה לינארית למגבר (Pulser קבוע = 0.1)
popt_gain, pcov_gain = np.polyfit(G_vals, ch_gain, 1, w=1.0/err_gain, cov=True)
perr_gain = np.sqrt(np.diag(pcov_gain))

def gain_response(G):
    return popt_gain[0] * G + popt_gain[1]

def gain_response_err(G):
    return np.sqrt((G * perr_gain[0])**2 + perr_gain[1]**2 + 2.0 * G * pcov_gain[0, 1])

R52, dR52 = gain_response(52.0), gain_response_err(52.0)
R44, dR44 = gain_response(44.0), gain_response_err(44.0)
R43, dR43 = gain_response(43.0), gain_response_err(43.0)

scale_52_to_44 = R52 / R44
dscale_52_to_44 = scale_52_to_44 * np.sqrt((dR52/R52)**2 + (dR44/R44)**2)
scale_52_to_43 = R52 / R43

print("=== 1. תוצאות כיול לינאריות MCA והגבר ===")
print(f"MCA Linearity (Gain=45)   : Ch = ({popt_mca[0]:.2f} +- {perr_mca[0]:.2f}) * V_p + ({popt_mca[1]:.2f} +- {perr_mca[1]:.2f})")
print(f"Gain Linearity (Pulser=0.1): Ch = ({popt_gain[0]:.2f} +- {perr_gain[0]:.2f}) * G + ({popt_gain[1]:.2f} +- {perr_gain[1]:.2f})")
print(f"Scale factor (Gain 52 -> 44): {scale_52_to_44:.4f} +- {dscale_52_to_44:.4f}")
print(f"Scale factor (Gain 52 -> 43): {scale_52_to_43:.4f}")

# ==============================================================================
# 4. התאמת גאוסיאן + רקע לינארי לפיקים של Am-241 ו-Ba-133 (ב-Gain = 52)
# ==============================================================================
def gauss_lin(x, A, mu, sigma, m, c):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2) + m * x + c

peak_specs = [
    ("Am-241 (59.54 keV)",  am52, 59.5409,  (420, 610),   [400, 500, 45, -1.0, 600]),
    ("Ba-133 (81.00 keV)",  ba52, 80.9979,  (600, 800),   [2400, 690, 45, -18.0, 17000]),
    ("Ba-133 (302.85 keV)", ba52, 302.8508, (2460, 2780), [16, 2610, 50, -0.04, 120]),
    ("Ba-133 (356.01 keV)", ba52, 356.0129, (2880, 3210), [36, 3070, 65, -0.01, 40]),
    ("Ba-133 (383.85 keV)", ba52, 383.8485, (3210, 3450), [3, 3315, 35, -0.01, 35]),
]

E_cal, mu_cal, dmu_cal, sig_cal = [], [], [], []
fit_curves = {}

print("\n=== 2. התאמת פיקים לכיול אנרגיה (Gain = 52) ===")
for label, spec, E_true, (lo, hi), p0 in peak_specs:
    x_win = ch[lo:hi]
    y_win = spec[lo:hi]
    popt, pcov = curve_fit(
        gauss_lin, x_win, y_win, p0=p0,
        sigma=np.sqrt(np.maximum(y_win, 1.0)), absolute_sigma=True
    )
    perr = np.sqrt(np.diag(pcov))
    E_cal.append(E_true)
    mu_cal.append(popt[1])
    dmu_cal.append(perr[1])
    sig_cal.append(abs(popt[2]))
    fit_curves[label] = (x_win, gauss_lin(x_win, *popt), popt[1])
    print(f"{label:20s}: E = {E_true:8.4f} keV | mu = {popt[1]:7.2f} +- {perr[1]:4.2f} ch | sigma = {abs(popt[2]):5.2f} +- {perr[2]:4.2f} ch")

# גרף 2: זום על אזורי הפיקים של Am-241 ו-Ba-133 עם עקומות ההתאמה
fig2, axes2 = plt.subplots(2, 3, figsize=(16, 9))
zoom_panels = [
    (axes2[0, 0], am52, 380, 620,   'Am-241: ~59.54 keV peak (Gain 52)',  ["Am-241 (59.54 keV)"], False),
    (axes2[0, 1], ba52, 200, 900,   'Ba-133: Low Energy 200-900 (Gain 52)', [], True),
    (axes2[0, 2], ba52, 580, 820,   'Ba-133: ~81.0 keV peak (Gain 52)',   ["Ba-133 (81.00 keV)"], False),
    (axes2[1, 0], ba52, 1400, 2000, 'Ba-133: 1400-2000 (Gain 52)',         [], False),
    (axes2[1, 1], ba52, 2400, 2850, 'Ba-133: ~302.85 keV peak (Gain 52)', ["Ba-133 (302.85 keV)"], False),
    (axes2[1, 2], ba52, 2850, 3500, 'Ba-133: ~356.01 & 383.85 keV (Gain 52)', ["Ba-133 (356.01 keV)", "Ba-133 (383.85 keV)"], False),
]
for ax, spec, c_lo, c_hi, title, keys, is_log in zoom_panels:
    ax.plot(ch[c_lo:c_hi], spec[c_lo:c_hi], 'k.-', ms=2.5, lw=0.8, label='Data')
    for k in keys:
        xw, yw, mu_v = fit_curves[k]
        ax.plot(xw, yw, 'r-', lw=2, label=f'Fit ($\\mu={mu_v:.1f}$)')
    if is_log:
        ax.set_yscale('log')
    ax.set_title(title)
    ax.set_xlabel('Channel')
    ax.set_ylabel('Counts')
    if keys:
        ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('calibration_peaks_zoom.png', dpi=150)

# התאמה לינארית E(ch) = a52 * ch + b52
E_cal = np.array(E_cal)
mu_cal = np.array(mu_cal)
dmu_cal = np.array(dmu_cal)

popt_E52, pcov_E52 = np.polyfit(mu_cal, E_cal, 1, w=1.0/dmu_cal, cov=True)
perr_E52 = np.sqrt(np.diag(pcov_E52))
a52, b52 = popt_E52
da52, db52 = perr_E52

# המרת הכיול ל-Gain = 44 (עבור Tl-204) ול-Gain = 43 (עבור Cs-137)
a44 = a52 * scale_52_to_44
da44 = a44 * np.sqrt((da52/a52)**2 + (dscale_52_to_44/scale_52_to_44)**2)
b44, db44 = b52, db52

a43 = a52 * scale_52_to_43
b43 = b52

sigma_E_keV = np.mean(np.array(sig_cal) * a52)

print("\n=== 3. משוואות כיול אנרגיה והתאמה ל-Cs-137 ===")
print(f"Gain = 52: E(ch) = ({a52:.6f} +- {da52:.6f}) * ch + ({b52:.2f} +- {db52:.2f}) keV")
print(f"Gain = 44: E(ch) = ({a44:.5f} +- {da44:.5f}) * ch + ({b44:.2f} +- {db44:.2f}) keV")
print(f"Gain = 43: E(ch) = {a43:.5f} * ch + {b43:.2f} keV")
print(f"Average detector resolution sigma_E: {sigma_E_keV:.2f} keV")
print(f"  -> Cs-137 Compton edge (477.3 keV) expected at ch = {(477.3 - b43)/a43:.1f}")
print(f"  -> Cs-137 Beta-1 endpoint (514.0 keV) expected at ch = {(514.0 - b43)/a43:.1f}")
print(f"  -> Cs-137 K-conversion e- (624.2 keV) expected at ch = {(624.2 - b43)/a43:.1f}")
print(f"  -> Cs-137 Beta-2 endpoint (1175.6 keV) expected at ch = {(1175.6 - b43)/a43:.1f}")

# ==============================================================================
# 5. פונקציית פרמי היחסותית, גרף קורי, וניתוח נקודת הקצה של Tl-204
# ==============================================================================
m_e = 510.99895        # מסת מנוחה של אלקטרון [keV/c^2]
alpha = 1.0 / 137.035999
Z_daughter = 82        # גרעין הבת Pb-204
A_nucleus = 204

def fermi_function(T, Z=82, A=204):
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

T_tl = a44 * ch + b44
bg_mean = np.mean(tl44[2700:3800])
bg_err  = np.std(tl44[2700:3800]) / np.sqrt(len(tl44[2700:3800]))
N_net   = np.maximum(tl44 - bg_mean, 0.0)

E_tl = T_tl + m_e
p_tl = np.sqrt(np.maximum(E_tl**2 - m_e**2, 1e-6))
F_tl = fermi_function(T_tl, Z=Z_daughter, A=A_nucleus)

# א. משתנה קורי סטנדרטי (Allowed Kurie)
K_tl  = np.sqrt(N_net / (F_tl * p_tl * E_tl))
dN_tl = np.sqrt(np.maximum(tl44, 1.0) + bg_err**2)
dK_tl = np.where(N_net > 0, 0.5 * K_tl * (dN_tl / np.maximum(N_net, 1.0)), np.inf)

fit_mask = (T_tl >= 400.0) & (T_tl <= 720.0) & (N_net > 10)
popt_kurie, pcov_kurie = np.polyfit(
    T_tl[fit_mask], K_tl[fit_mask], 1, w=1.0/dK_tl[fit_mask], cov=True
)
perr_kurie = np.sqrt(np.diag(pcov_kurie))

m_k, c_k = popt_kurie
T_max = -c_k / m_k
dT_stat = T_max * np.sqrt((perr_kurie[1]/c_k)**2 + (perr_kurie[0]/m_k)**2
                          - 2.0 * pcov_kurie[0, 1] / (m_k * c_k))
ch_end = (T_max - b44) / a44
dT_sys = np.sqrt((ch_end * da44)**2 + db44**2)
dT_tot = np.sqrt(dT_stat**2 + dT_sys**2)

# ב. משתנה קורי עם תיקון צורה למעבר אסור-ראשון ייחודי (First-Forbidden Unique, 2- -> 0+)
T0_lit = 763.7
S1_val = p_tl**2 + (T0_lit - T_tl)**2
K_unique = np.sqrt(N_net / (F_tl * p_tl * E_tl * S1_val))
popt_unique = np.polyfit(T_tl[fit_mask], K_unique[fit_mask], 1)
T_max_unique = -popt_unique[1] / popt_unique[0]

# ג. התאמה לא-לינארית עם קונבולוציית רזולוציית גלאי באזור הקצה [550, 850] keV
def spectrum_model(T_grid, C, T0, m_nu, sigma_res):
    T_fine = np.linspace(100.0, 950.0, 2000)
    dT = T_fine[1] - T_fine[0]
    E_f = T_fine + m_e
    p_f = np.sqrt(np.maximum(E_f**2 - m_e**2, 1e-6))
    F_f = fermi_function(T_fine, Z=Z_daughter, A=A_nucleus)
    diff = np.maximum(T0 - T_fine, 0.0)
    neutrino_term = np.sqrt(np.maximum(diff**2 - m_nu**2, 0.0))
    spec_ideal = C * F_f * p_f * E_f * diff * neutrino_term
    spec_conv = gaussian_filter1d(spec_ideal, sigma=max(sigma_res / dT, 0.5))
    return np.interp(T_grid, T_fine, spec_conv)

ep_mask = (T_tl >= 550.0) & (T_tl <= 850.0)
popt_nl, pcov_nl = curve_fit(
    spectrum_model, T_tl[ep_mask], N_net[ep_mask],
    p0=[3.5e-5, 768.0, 0.0, 12.0],
    bounds=([0.0, 720.0, 0.0, 1.0], [1.0, 820.0, 100.0, 40.0]),
    sigma=dN_tl[ep_mask], absolute_sigma=True
)
perr_nl = np.sqrt(np.diag(pcov_nl))

print("\n=== 4. תוצאות סופיות עבור Tl-204 ומסת הניוטרינו ===")
print(f"Background mean (ch 2700-3800)  : {bg_mean:.2f} counts/ch")
print(f"Standard Kurie Endpoint T_max   : {T_max:.2f} +- {dT_stat:.2f} (stat) +- {dT_sys:.2f} (sys) keV")
print(f"Total uncertainty dT_max        : {T_max:.2f} +- {dT_tot:.2f} keV (Literature Q_beta = 763.7 keV)")
print(f"1st-Forbidden Unique Endpoint   : {T_max_unique:.2f} keV")
print(f"Convolved Endpoint Fit T0       : {popt_nl[1]:.2f} +- {perr_nl[1]:.2f} keV (sigma_res = {popt_nl[3]:.2f} keV)")
print(f"1-sigma Upper Bound on m_nu     : <= {dT_tot:.2f} keV/c^2")

# ==============================================================================
# 6. גרף 3: השוואה בין גרף קורי רגיל לגרף קורי מתוקן-צורה (2- -> 0+)
# ==============================================================================
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5.5))
T_line = np.linspace(350, 800, 200)

axes3[0].plot(T_tl[200:2650], K_tl[200:2650], 'k.', ms=1.5, alpha=0.6, label='Data (Allowed Kurie)')
axes3[0].plot(T_line, np.polyval(popt_kurie, T_line), 'r-', lw=2, label=f'Linear Fit ($T_{{max}}$ = {T_max:.1f} keV)')
axes3[0].set_xlim(100, 850)
axes3[0].set_ylim(0, np.max(K_tl[300:2400])*1.15)
axes3[0].set_xlabel('Electron Kinetic Energy $T_e$ [keV]')
axes3[0].set_ylabel('$K(T_e) = \\sqrt{N / (F \\cdot p \\cdot E)}$')
axes3[0].set_title('Standard Kurie Plot ($^{204}$Tl, Gain=44)')
axes3[0].legend()
axes3[0].grid(True, alpha=0.3)

axes3[1].plot(T_tl[200:2650], K_unique[200:2650], 'k.', ms=1.5, alpha=0.6, label='Data (1st-Forbidden Unique $S_1$)')
axes3[1].plot(T_line, np.polyval(popt_unique, T_line), 'b-', lw=2, label=f'Linear Fit ($T_{{max}}$ = {T_max_unique:.1f} keV)')
axes3[1].set_xlim(100, 850)
axes3[1].set_ylim(0, np.max(K_unique[300:2400])*1.15)
axes3[1].set_xlabel('Electron Kinetic Energy $T_e$ [keV]')
axes3[1].set_ylabel('$K_{unique}(T_e) = \\sqrt{N / (F \\cdot p \\cdot E \\cdot S_1)}$')
axes3[1].set_title('Shape-Corrected Kurie Plot ($^{204}$Tl, $2^- \\to 0^+$)')
axes3[1].legend()
axes3[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kurie_comparison.png', dpi=150)

# ==============================================================================
# 7. גרף 4: לוח 4 הגרפים המסכם של הניסוי (neutrino_lab_full_analysis.png)
# ==============================================================================
fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10))

# פאנל 1: לינאריות המגבר
axes4[0, 0].errorbar(G_vals, ch_gain, yerr=err_gain, fmt='ko', capsize=4, label='Measured (Pulser = 0.1)')
G_grid = np.linspace(42, 53, 100)
axes4[0, 0].plot(G_grid, np.polyval(popt_gain, G_grid), 'b-', label=f'Fit: Ch = {popt_gain[0]:.1f}G {popt_gain[1]:.0f}')
axes4[0, 0].scatter([44, 52], np.polyval(popt_gain, [44, 52]), color='red', zorder=5, label='Operating Gains (44 & 52)')
axes4[0, 0].set_title('1. Amplifier Gain Linearity Calibration')
axes4[0, 0].set_xlabel('Amplifier Gain Setting')
axes4[0, 0].set_ylabel('MCA Peak Channel')
axes4[0, 0].legend()
axes4[0, 0].grid(True, alpha=0.3)

# פאנל 2: כיול אנרגיה ב-Gain 52
axes4[0, 1].errorbar(mu_cal, E_cal, xerr=dmu_cal, fmt='ro', capsize=4, label='Am-241 & Ba-133 Peaks')
ch_grid = np.linspace(0, 3600, 100)
axes4[0, 1].plot(ch_grid, np.polyval(popt_E52, ch_grid), 'k-', label=f'E = {a52:.5f}·Ch + {b52:.2f} keV')
axes4[0, 1].set_title('2. Energy Calibration Curve (Gain = 52)')
axes4[0, 1].set_xlabel('Centroid Channel')
axes4[0, 1].set_ylabel('Photon Energy [keV]')
axes4[0, 1].legend()
axes4[0, 1].grid(True, alpha=0.3)

# פאנל 3: ספקטרום האנרגיה של Tl-204
axes4[1, 0].plot(T_tl[180:2900], N_net[180:2900], 'k-', lw=0.8, label='Tl-204 Net Spectrum (Gain 44)')
axes4[1, 0].axvline(T_max, color='r', ls='--', lw=1.5, label=f'Extracted $T_{{max}}$ = {T_max:.1f} keV')
axes4[1, 0].axvline(763.7, color='g', ls=':', lw=1.5, label='Literature $Q_\\beta$ = 763.7 keV')
axes4[1, 0].set_title('3. Calibrated $^{204}$Tl $\\beta^-$ Energy Spectrum')
axes4[1, 0].set_xlabel('Electron Kinetic Energy $T_e$ [keV]')
axes4[1, 0].set_ylabel('Net Counts / Channel')
axes4[1, 0].legend()
axes4[1, 0].grid(True, alpha=0.3)

# פאנל 4: גרף קורי וחילוץ אנרגיית הקצה
axes4[1, 1].plot(T_tl[200:2600], K_tl[200:2600], 'k.', ms=1.8, alpha=0.6, label='Kurie Data $K(T_e)$')
T_line4 = np.linspace(360, 790, 200)
axes4[1, 1].plot(T_line4, np.polyval(popt_kurie, T_line4), 'r-', lw=2, label=f'Linear Fit ($T_{{max}}$ = {T_max:.1f} ± {dT_tot:.1f} keV)')
axes4[1, 1].axvspan(400, 720, color='yellow', alpha=0.15, label='Linear Fit Window [400–720 keV]')
axes4[1, 1].set_xlim(150, 850)
axes4[1, 1].set_ylim(0, np.max(K_tl[300:2400])*1.15)
axes4[1, 1].set_title('4. $^{204}$Tl Kurie Plot & Endpoint Extraction')
axes4[1, 1].set_xlabel('Electron Kinetic Energy $T_e$ [keV]')
axes4[1, 1].set_ylabel('$K(T_e) = \\sqrt{N / (F \\cdot p \\cdot E)}$')
axes4[1, 1].legend()
axes4[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('neutrino_lab_full_analysis.png', dpi=150)

# הצגת כל הגרפים על המסך ב-VSCode
plt.show()