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

# מודל מלא: גאוסיאן + רקע לינארי
def gauss_lin(x, A, mu, sigma, m, c):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2) + m * x + c

# רכיב הגאוסיאן המבודד בלבד
def gauss_only(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2)

# טעינת ספקטרום Ba-133 (Gain = 52) וחיתוך חלון הפיק הראשון (81.00 keV)
ch, ba52 = load_spectrum('ba133_good_52gain.txt')
lo, hi = 600, 800
x_win = ch[lo:hi]
y_win = ba52[lo:hi]

# ביצוע ההתאמה המשוקללת בשגיאת פואסון sqrt(N)
p0 = [2400.0, 690.0, 45.0, -18.0, 17000.0]
popt, pcov = curve_fit(
    gauss_lin, x_win, y_win, p0=p0,
    sigma=np.sqrt(np.maximum(y_win, 1.0)), absolute_sigma=True
)
perr = np.sqrt(np.diag(pcov))
A_fit, mu_fit, sig_fit, m_fit, c_fit = popt

# רשת צפופה לציור עקומות חלקות
x_dense = np.linspace(x_win[0], x_win[-1], 400)
y_total_fit = gauss_lin(x_dense, *popt)
y_gauss_only = gauss_only(x_dense, A_fit, mu_fit, abs(sig_fit))

# ==============================================================================
# ציור הגרף המבודד בשלוש שכבות
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.5, 5.6))

# שכבה 1: הפיק הגולמי ("יבש") עם שגיאות פואסון
ax.errorbar(
    x_win, y_win, yerr=np.sqrt(np.maximum(y_win, 1.0)),
    fmt='ko', markersize=3.8, elinewidth=0.8, capsize=1.5, alpha=0.8,
    label='Raw Peak Data ($^{133}\\mathrm{Ba}$, Gain = 52)'
)

# שכבה 2: ההתאמה המלאה (גאוסיאן + רקע לינארי)
ax.plot(
    x_dense, y_total_fit, 'r-', lw=2.4, zorder=4,
    label='Total Fit: Gaussian + Linear Background'
)

# שכבה 3: הגאוסיאן המבודד בלבד (ללא הרקע הלינארי)
ax.plot(
    x_dense, y_gauss_only, color='#6a0dad', ls='--', lw=2.4, zorder=5,
    label=(
        f'Isolated Gaussian Component\n'
        f'($\\mu = {mu_fit:.2f} \\pm {perr[1]:.2f}$ ch, '
        f'$\\sigma = {abs(sig_fit):.2f} \\pm {perr[2]:.2f}$ ch, '
        f'$A = {A_fit:.0f}$)'
    )
)

ax.axvline(mu_fit, color='#6a0dad', ls=':', lw=1.1, alpha=0.7)
ax.set_ylim(0, np.max(y_win) * 1.12)
ax.set_title('Photopeak Decomposition: $^{133}\\mathrm{Ba}$ $81.00\\,\\mathrm{keV}$ Line (Gain = 52)', fontsize=12)
ax.set_xlabel('MCA Channel Number', fontsize=11)
ax.set_ylabel('Counts per Channel', fontsize=11)
ax.legend(loc='upper right', fontsize=9.2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ba133_81kev_peak_fit.png', dpi=150)
plt.show()