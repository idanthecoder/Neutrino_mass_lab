import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# וידוא שהסקריפט רץ מתיקיית הקבצים (שימושי בהרצה מ-VSCode)
if not os.path.exists('ba133_good_52gain.txt'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(script_dir, 'ba133_good_52gain.txt')):
        os.chdir(script_dir)

def load_spectrum(filename):
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [line.strip() for line in f.readlines()]
    data_idx = lines.index('DATA:')
    counts = np.array([int(x) for x in lines[data_idx + 2:] if x != ''], dtype=float)
    return np.arange(len(counts), dtype=float), counts

# ==============================================================================
# חלק 1: גרף משותף — לינאריות פולסר (ADC) ולינאריות הגבר (Gain)
# ==============================================================================
# נתוני סריקת פולסר (Gain = 45 קבוע)
V_p   = np.array([0.05, 0.10, 0.15, 0.20])
ch_p  = np.array([877.0, 1748.0, 2593.0, 3542.0])
err_p = np.array([83.0, 80.0, 90.6, 88.71])

popt_mca, pcov_mca = np.polyfit(V_p, ch_p, 1, w=1.0/err_p, cov=True)
perr_mca = np.sqrt(np.diag(pcov_mca))
chi2_mca = np.sum(((ch_p - np.polyval(popt_mca, V_p)) / err_p)**2) / (len(V_p) - 2)

# נתוני סריקת הגבר (V_p = 0.10 V קבוע)
G_vals   = np.array([42.5, 43.0, 44.5, 46.0, 47.5])
ch_gain  = np.array([931.0, 1098.0, 1610.0, 2047.0, 2456.0])
err_gain = np.array([49.73, 43.18, 75.19, 84.98, 102.42])

popt_gain, pcov_gain = np.polyfit(G_vals, ch_gain, 1, w=1.0/err_gain, cov=True)
perr_gain = np.sqrt(np.diag(pcov_gain))
chi2_gain = np.sum(((ch_gain - np.polyval(popt_gain, G_vals)) / err_gain)**2) / (len(G_vals) - 2)

fig1, axes1 = plt.subplots(1, 2, figsize=(13.5, 5.2))

# פאנל (a): לינאריות הפולסר / MCA
V_grid = np.linspace(0.03, 0.22, 100)
axes1[0].errorbar(V_p, ch_p, yerr=err_p, fmt='ko', capsize=4, markersize=6,
                  label='Measured Pulser Peaks ($G = 45$)')
axes1[0].plot(V_grid, np.polyval(popt_mca, V_grid), 'b-', lw=2,
              label=f'Linear Fit: $\\mathrm{{Ch}} = ({popt_mca[0]:.0f} \\pm {perr_mca[0]:.0f})V_p {popt_mca[1]:+.1f}$\n$\\chi^2/\\mathrm{{ndf}} = {chi2_mca:.2f}$')
axes1[0].set_title('(a) ADC / MCA Integral Linearity (Fixed Gain = 45)', fontsize=11.5)
axes1[0].set_xlabel('Pulser Amplitude $V_p$ [V]', fontsize=10.5)
axes1[0].set_ylabel('MCA Peak Centroid [Channel]', fontsize=10.5)
axes1[0].legend(loc='upper left', fontsize=9.5)
axes1[0].grid(True, alpha=0.3)

# פאנל (b): לינאריות ההגבר (Gain)
G_grid = np.linspace(41.8, 53.0, 100)
axes1[1].errorbar(G_vals, ch_gain, yerr=err_gain, fmt='ko', capsize=4, markersize=6,
                  label='Measured Pulser Peaks ($V_p = 0.10\\,\\mathrm{V}$)')
axes1[1].plot(G_grid, np.polyval(popt_gain, G_grid), 'b-', lw=2,
              label=f'Linear Fit: $R(G) = ({popt_gain[0]:.1f} \\pm {perr_gain[0]:.1f})G {popt_gain[1]:+.0f}$\n$\\chi^2/\\mathrm{{ndf}} = {chi2_gain:.2f}$')

R44, R52 = np.polyval(popt_gain, 44.0), np.polyval(popt_gain, 52.0)
axes1[1].scatter([44.0, 52.0], [R44, R52], color='red', s=65, zorder=5,
                 label='Operating Gains ($G=44$ & $G=52$)')
axes1[1].annotate(f'$G=44$ ($^{{204}}\\mathrm{{Tl}}$)\n$R(44)={R44:.0f}$ ch',
                  xy=(44.0, R44), xytext=(44.8, R44 - 420),
                  arrowprops=dict(arrowstyle='->', color='red', lw=1.2),
                  fontsize=9, color='darkred', fontweight='bold')
axes1[1].annotate(f'$G=52$ (Calib.)\n$R(52)={R52:.0f}$ ch',
                  xy=(52.0, R52), xytext=(48.2, R52 - 180),
                  arrowprops=dict(arrowstyle='->', color='red', lw=1.2),
                  fontsize=9, color='darkred', fontweight='bold')

axes1[1].set_title('(b) Amplifier Gain Linearity ($V_p = 0.10\\,\\mathrm{V}$)', fontsize=11.5)
axes1[1].set_xlabel('Amplifier Gain Setting $G$', fontsize=10.5)
axes1[1].set_ylabel('MCA Peak Centroid [Channel]', fontsize=10.5)
axes1[1].legend(loc='upper left', fontsize=9.5)
axes1[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('linearity_calibrations.png', dpi=150)

# ==============================================================================
# חלק 2: גרף נפרד — כיול לינארי של ערוץ-אנרגיה (Gain = 52)
# ==============================================================================
ch, ba52 = load_spectrum('ba133_good_52gain.txt')
_,  am52 = load_spectrum('am241_good_first_try_52gain.txt')

def gauss_lin(x, A, mu, sigma, m, c):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2) + m * x + c

peak_specs = [
    ("$^{241}$Am (59.5 keV)",  am52, 59.5409,  (420, 610),   [400, 500, 45, -1.0, 600]),
    ("$^{133}$Ba (81.0 keV)",  ba52, 80.9979,  (600, 800),   [2400, 690, 45, -18.0, 17000]),
    ("$^{133}$Ba (302.9 keV)", ba52, 302.8508, (2460, 2780), [16, 2610, 50, -0.04, 120]),
    ("$^{133}$Ba (356.0 keV)", ba52, 356.0129, (2880, 3210), [36, 3070, 65, -0.01, 40]),
    ("$^{133}$Ba (383.8 keV)", ba52, 383.8485, (3210, 3450), [3, 3315, 35, -0.01, 35]),
]

E_cal, mu_cal, dmu_cal, labels_cal = [], [], [], []
for label, spec, E_true, (lo, hi), p0 in peak_specs:
    popt, pcov = curve_fit(gauss_lin, ch[lo:hi], spec[lo:hi], p0=p0,
                           sigma=np.sqrt(np.maximum(spec[lo:hi], 1.0)), absolute_sigma=True)
    E_cal.append(E_true)
    mu_cal.append(popt[1])
    dmu_cal.append(np.sqrt(pcov[1, 1]))
    labels_cal.append(label)

E_cal, mu_cal, dmu_cal = np.array(E_cal), np.array(mu_cal), np.array(dmu_cal)
popt_E52, pcov_E52 = np.polyfit(mu_cal, E_cal, 1, w=1.0/dmu_cal, cov=True)
perr_E52 = np.sqrt(np.diag(pcov_E52))
a52, b52 = popt_E52
da52, db52 = perr_E52

dE_eff = a52 * dmu_cal
chi2_E52 = np.sum(((E_cal - np.polyval(popt_E52, mu_cal)) / dE_eff)**2) / (len(E_cal) - 2)

fig2, ax2 = plt.subplots(figsize=(7.8, 5.5))

ch_grid = np.linspace(0, 3600, 200)
ax2.errorbar(mu_cal, E_cal, xerr=dmu_cal, fmt='ro', markersize=6.5, capsize=4, zorder=5,
             label='Fitted Calibration Peaks ($^{241}\\mathrm{Am}, ^{133}\\mathrm{Ba}$)')
ax2.plot(ch_grid, np.polyval(popt_E52, ch_grid), 'k-', lw=2,
         label=f'Linear Fit ($G=52$):\n$E_{{52}}(\\mathrm{{ch}}) = ({a52:.6f} \\pm {da52:.6f})\\,\\mathrm{{ch}} + ({b52:.2f} \\pm {db52:.2f})\\,\\mathrm{{keV}}$\n$\\chi^2/\\mathrm{{ndf}} = {chi2_E52:.2f}$')

offsets = [(12, -12), (14, -8), (12, -10), (12, -10), (10, -16)]
for (dx, dy), txt, mx, ey in zip(offsets, labels_cal, mu_cal, E_cal):
    ax2.annotate(txt, xy=(mx, ey), xytext=(dx, dy), textcoords='offset points',
                 fontsize=8.5, color='#222222')

ax2.set_title('Channel to Energy Calibration Curve (Gain = 52)', fontsize=12)
ax2.set_xlabel('Fitted Peak Centroid $\\mu$ [Channel]', fontsize=10.5)
ax2.set_ylabel('Literature Photon Energy $E_{\\mathrm{lit}}$ [keV]', fontsize=10.5)
ax2.set_xlim(0, 4150)
ax2.set_ylim(0, 435)
ax2.legend(loc='upper left', fontsize=9.5)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('energy_calibration_linear.png', dpi=150)
plt.show()
