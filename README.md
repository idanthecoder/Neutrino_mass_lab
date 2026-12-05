# Neutrino_mass_lab

Neutrino Mass Lab
Dana Tenenberg and Idan Barkin

Abstract:
Nuclear $\beta^-$ decay is driven by the weak force and shares the available decay energy continuously between the emitted electron and the antineutrino, making the high energy end of the spectrum sensitive to the antineutrino rest mass $m_{\bar{\nu}_e}$. In this experiment, we measured and analyzed the continuous $\beta^-$ kinetic energy spectrum of $^{204}\mathrm{Tl}$ using a reverse biased silicon surface barrier $pn$ junction detector, which was connected to a 4096 multichannel analyzer (MCA). Using pulser calibrations, we verified that the system behaves linearly given different pulse amplitude and gain changes. This allowed us to convert the $\gamma$ ray energy calibration obtained from $^{241}\mathrm{Am}$ and $^{133}\mathrm{Ba}$ photopeaks fitted with Gaussian riding a linear slope from $\mathrm{Gain}=52$ to the $\mathrm{Gain}=44$ that was used for the $^{204}\mathrm{Tl}$. Because $^{204}\mathrm{Tl}$ undergoes a first forbidden transition (the nuclear spin changes by two units and the parity inverts) we had to consider a shape factor in our Kurie function. Finally, we compared three versions of the Coulomb Fermi function $F(Z'=82, E_e)$ over the clean linear region of the plot. From this we found experimental upper limit of $m\_{\bar{\nu}\_e}.

Files:

- linear_fit_calibration.py: Generates plots for linear calibration for changing gain and changing pulser voltage. Then it generates the plot for energy to channel calibration.

- example_gauss_lin.py: Generates an example plot for how we fitted a Gaussian riding on a linear slope.

- fermi_1st_forbidden.py: Prints the data and generates a plot comparing the three Fermi models and how the Kurie plot looks for each different one.

- first_attempt_full.py: Calculates and prints all neccessary data for linear calibration for changing gain and changing pulser voltage and energy to channel calibration.
