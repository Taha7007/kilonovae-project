# The kilonova model: physics, numerics and implementation notes

This document describes what the code computes, how each equation maps onto
the source, how the numerical scheme was verified, and where the
implementation departs from the equations of Metzger (2019). Equation
numbers (Eq. *n*) refer to Metzger, B. D. 2019, *Kilonovae*, Living Reviews
in Relativity 23, 1, [doi:10.1007/s41114-019-0024-0](https://doi.org/10.1007/s41114-019-0024-0).
All quantities are in cgs units.

## 1. Ejecta structure

After the merger the ejecta settle into homologous expansion, with faster
material ahead of slower material. The mass moving faster than *v* is a
power law (Eq. 10),

$$M_v = M\left(\frac{v}{v_0}\right)^{-\beta}, \qquad v_0 \le v \le v_{\max},$$

with total mass *M*, minimum velocity *v*₀ = 0.1*c*, *v*_max = 0.3*c* and
β = 3 (a fit to the dynamical ejecta of Bauswein et al. 2013). The ejecta
are split into *N* = 100 layers, linearly spaced in velocity with spacing
Δ*v*, each with mass

$$\delta M_v = \beta M\,\frac{\Delta v}{v_0}\left(\frac{v}{v_0}\right)^{-\beta-1},$$

obtained by differentiating *M*_v. Because δ*M*_v ∝ Δ*v*, the summed
luminosity becomes independent of the number of layers as *N* grows (§6).
The continuous distribution between *v*₀ and *v*_max contains
*M*[1 − (*v*_max/*v*₀)^−β] = 0.96 *M*. The 100 discrete layers hold 0.99 *M*;
the difference is the error of a Riemann sum that includes both end points.

Code: `kilonova.model.run_kilonova_model` (`M_v`, `dM_v`).

## 2. Energy equation and time integration

Each layer of radius *R*_v = *R*₀ + *vt* (Eq. 13) carries thermal energy
δ*E*_v obeying the first law of thermodynamics for radiation-dominated gas
(Eq. 14),

$$\frac{d(\delta E_v)}{dt} = -\frac{\delta E_v}{R_v}\frac{dR_v}{dt} - L_v + \dot Q_v,
\qquad L_v = \frac{\delta E_v}{t_{d,v} + t_{lc,v}}\ \ \text{(Eq. 15)},$$

the three terms being adiabatic (*PdV*) losses, radiative losses and heating.
The light-crossing time *t*_lc,v = *R*_v/*c* caps the radiative loss rate once
a layer is optically thin. The photon diffusion time is

$$t_{d,v} = \frac{M_v^{4/3}\,\kappa}{4\pi M^{1/3} R_v\, c}$$

(see note A in §7). Initially every layer sits at *R*₀ = 10 km with
thermal energy equal to its kinetic energy, δ*E*_v(0) = δ*M*_v *v*²/2.

The loss terms are stiff: at early times *t*_d,v and *R*_v/*v* are much
shorter than the age. The equation is therefore integrated with a **backward
(implicit) Euler** step for the loss terms and an explicit heating term:

$$\delta E_v^{\,n+1} = \frac{\delta E_v^{\,n} + \dot Q_v^{\,n+1}\,\Delta t}
{1 + v\,\Delta t / R_v^{\,n+1} + \Delta t / (t_{d,v} + t_{lc,v})^{\,n+1}}.$$

The scheme is unconditionally stable and first-order accurate in time. The
time grid has 2000 points: *t* = 0 followed by geometric spacing from
10⁻⁶ d (0.086 s) to 20 d, so every step is the same small fraction
(0.84%) of the current age.

The bolometric luminosity is *L*_tot = Σ_v *L*_v.

Code: `kilonova.model.run_kilonova_model`, `diffusion_time`,
`light_crossing_time`, `time_grid`. The single-zone limit (all of the mass in
one layer at *v*₀) is `run_single_zone_model`.

## 3. Heating

### 3.1 r-process radioactivity

The heating rate of a layer is (Eq. 21)
$\dot Q_{r,v} = \delta M_v\, X_{r,v}\, \dot e_r(t)$, with the specific
heating rate of Korobkin et al. (2012) (Eqs. 22–23):

$$\dot e_r =
\begin{cases}
4\times10^{18}\,\epsilon_{\rm th}(t)\,\epsilon_{{\rm th},v}
\left[\tfrac12 - \tfrac1\pi\arctan\!\left(\tfrac{t-t_0}{\sigma}\right)\right]^{1.3}
& t < 1\ \text{s} \\[4pt]
2\times10^{10}\,\epsilon_{\rm th}(t)\left(\tfrac{t}{1\,\rm day}\right)^{-1.3}
& t \ge 1\ \text{s}
\end{cases}
\quad \text{erg s}^{-1}\,\text{g}^{-1},$$

with *t*₀ = 1.3 s, σ = 0.11 s and ε_th,v = 0.5. The thermalisation efficiency
of Barnes et al. (2016) (Eq. 25) is

$$\epsilon_{\rm th}(t) = 0.36\left[e^{-a t_d} + \frac{\ln(1+2b\,t_d^{\,d})}{2b\,t_d^{\,d}}\right],
\qquad t_d = t/1\,\text{day},\quad (a, b, d) = (0.56, 0.17, 0.74),$$

which falls from 0.72 at early times to 0.52 at 1 d and 0.23 at 7 d as
γ-rays escape and the charged decay products thermalise less efficiently.

In the outermost layers some neutrons escape capture. The r-process mass
fraction is reduced accordingly (Eq. 27):

$$X_{r,v} = 1 - \frac{2}{\pi}(1 - Y_e)\arctan\!\left(\frac{M_n}{M_v}\right),
\qquad Y_e = 0.2,\quad M_n = 10^{-2} M.$$

Code: `kilonova.heating.thermalisation_efficiency`,
`r_process_specific_heating`, `r_process_mass_fraction`.

### 3.2 Millisecond-magnetar engine

An indefinitely stable, rapidly rotating remnant (*M*_ns = 2.3 *M*☉,
*R* = 10 km, *I* = 0.4 *M*_ns *R*², *P*₀ = 0.7 ms, near mass shedding) has
rotational energy *E*_rot = *I*Ω₀²/2 = 7.4 × 10⁵² erg. It spins down by
magnetic-dipole radiation on the timescale

$$t_{\rm sd} = \frac{3 I c^3}{B^2 R^6 \Omega_0^2}
= 1.8\times10^3\ \text{s}\,\left(\frac{B}{10^{15}\,\rm G}\right)^{-2}\left(\frac{P_0}{0.7\,\rm ms}\right)^{2},$$

with luminosity
$L_{\rm sd}(t) = (E_{\rm rot}/t_{\rm sd})\,(1 + t/t_{\rm sd})^{-2}$, which
integrates to *E*_rot. A fraction η(*t*) = min[1, (*t*_sd/*t*)^½] is
thermalised. It is shared between the layers in proportion to their mass,
adding η *L*_sd δ*M*_v / *M* to each layer's heating rate.

Code: `kilonova.heating.Magnetar`.

## 4. Photosphere and emission

The optical depth of layer *v* is taken as
τ_v = κ *M*_v / (4π *R*_v²), and the photosphere *R*_ph is the radius of the
layer whose τ_v is closest to unity. Assuming blackbody emission (Eqs. 18–19):

$$T_{\rm eff} = \left(\frac{L_{\rm tot}}{4\pi\sigma R_{\rm ph}^2}\right)^{1/4},\qquad
F_\nu = \frac{2\pi h\nu^3}{c^2}\,\frac{1}{e^{h\nu/kT_{\rm eff}} - 1}\,\frac{R_{\rm ph}^2}{D^2},\qquad
m_{\rm AB} = -2.5\log_{10}\frac{F_\nu}{3631\ \text{Jy}}.$$

| Band | U | V | R | I | J | K |
|---|---|---|---|---|---|---|
| ν (10¹⁴ Hz) | 8.20 | 5.44 | 4.56 | 3.72 | 2.40 | 1.37 |
| λ (µm) | 0.366 | 0.551 | 0.657 | 0.806 | 1.25 | 2.19 |

A "mixed" two-component kilonova is modelled as independent red and blue
ejecta whose specific fluxes (or bolometric luminosities) are added.

Code: `kilonova.photometry`.

## 5. Default parameters

| Quantity | Symbol | Value |
|---|---|---|
| Ejecta mass | *M* | 10⁻² *M*☉ |
| Velocity range | *v*₀ – *v*_max | 0.1*c* – 0.3*c* |
| Velocity power-law index | β | 3 |
| Grey opacity (blue / purple / red) | κ | 1 / 5 / 20 cm² g⁻¹ |
| Initial radius | *R*₀ | 10⁶ cm |
| Layers, time steps | *N*, *n*_t | 100, 2000 |
| Time range | | 0 and 10⁻⁶ – 20 d |
| Neutron-rich mass scale, electron fraction | *M*_n, *Y*_e | 10⁻² *M*, 0.2 |
| Distance | *D* | 100 Mpc (AT2017gfo: 40 Mpc) |
| Magnetar | *B*, *P*₀, *M*_ns, *R* | 10¹⁵ or 10¹⁶ G, 0.7 ms, 2.3 *M*☉, 10 km |

## 6. Verification

The test suite (`pytest`) checks the following:

* **Fidelity to the dissertation code.** Every original script in
  `original_scripts/` is executed and compared with the package for the same
  configuration: bolometric luminosities agree to ≲ 10⁻¹⁵ relative (round-off)
  and photospheric radii are identical (`tests/test_regression.py`).
* **Discrete energy conservation.** Summed over all steps and layers,
  initial energy + heating = final energy + adiabatic losses + radiated
  energy, to 10⁻¹⁰ relative.
* **Convergence.** Doubling the number of layers changes the bolometric peak
  by 0.3% (100 → 200 layers; 0.7% from 50 → 100). Doubling the number of time
  steps changes it by 0.2–0.3%.
* **Physics.** Higher opacity gives a later, fainter r-process peak (0.21 d,
  3.9 × 10⁴¹ erg s⁻¹ for κ = 1; 0.81 d, 5.0 × 10⁴⁰ erg s⁻¹ for κ = 20).
  Magnetar heating can only increase the luminosity (the energy equation is
  linear in δ*E*_v). ∫*L*_sd d*t* = *E*_rot, and ∫*F*_ν dν = *L*/4π*D*².
* **Data handling.** The AT2017gfo quasi-bolometric reconstruction matches
  the original function on synthetic photometry, and the galactic budget
  matches the original function exactly without the star-formation
  correction.

## 7. Implementation notes: differences from Metzger (2019)

These choices are part of the dissertation code. They are **kept** so that
the published figures are reproduced exactly, and are listed here so
readers can interpret the results.

**A. Diffusion time.** Eq. (11) gives
*t*_d,v ≈ 3*M*_v κ/(4πβ*R*_v *c*), i.e. *M*_v^{4/3}κ/(4π*M*^{1/3} *v*₀*t c*)
for β = 3. The code uses the layer's own radius *R*_v ≈ *vt* in place of
*v*₀*t*. This is exact for the innermost layer and shorter by a factor
*v*₀/*v* (down to 1/3) for the fastest layers, which therefore radiate their
energy somewhat earlier.

**B. Optical depth.** Metzger defines τ_v as the sum over all layers
exterior to *v*, Σ κ δ*M*_v′ /(4π *R*_v′²). The code places the whole exterior
mass at the layer's own radius, τ_v = κ *M*_v/(4π *R*_v²). Exterior layers are
at larger radii, so this overestimates τ_v and places the photosphere
slightly further out (lower *T*_eff) than Metzger's definition.

**C. The "kink" in the band light curves.** While every layer has τ_v > 1,
the layer closest to τ = 1 is the outermost one, so the photosphere is pinned
to the edge of the ejecta, *R*_ph = *R*(*v*_max). It is released when the
outermost layer becomes optically thin, at
*t* = [κ*M*/(27 · 4π)]^{1/2}/(0.3*c*) = 0.31 d for κ = 1 and 1.4 d for κ = 20.
The abrupt change in d*R*_ph/d*t* produces the kink visible at these times in
the band light curves (Figs. 1, 3, 5, 6). This is a property of the discrete
photosphere definition and the truncation of the ejecta at *v*_max, not of
the thermalisation efficiency (which is smooth).

**D. Heating-rate branches.** The switch from Eq. (22) to Eq. (23) happens
at *t* = 1 s (Eq. 23 is meant for *t* ≫ *t*₀ = 1.3 s), and the early branch
carries an extra constant ε_th,v = 0.5 on top of ε_th(*t*). The heating rate
therefore drops by a factor of 33 at 1 s. Because energy deposited in the
first seconds is almost entirely lost to adiabatic expansion, moving the
switch to 1.3 s changes *L*_bol by 4% at 0.01 d, < 1% at peak and < 0.3%
after 1 d.

**E. Free neutrons.** Only the reduction of the r-process fraction (Eq. 27)
is included. The β-decay heating of the free neutrons themselves
(Eqs. 26, 28), the "neutron precursor" of Metzger's §6.1.1, is not.

**F. Magnetar engine.**
(i) The spin-down time is that of a vacuum dipole,
*L*_sd(0) = *B*²*R*⁶Ω⁴/6*c*³. Metzger's Eq. (36) uses the force-free
aligned rotator, *L*_sd = μ²Ω⁴/*c*³ with *R* = 12 km, which gives
*t*_sd ≈ 150 s for *B* = 10¹⁵ G. (The `kilonova_model_fixed.py` variant uses
the Lattimer & Schutz (2005) moment of inertia,
*I* = 1.3 × 10⁴⁵ (*M*_ns/1.4 *M*☉)^{3/2} g cm².)
(ii) The thermalisation efficiency η = min[1, (*t*_sd/*t*)^½] follows Wang
et al. (2015) rather than the pair-cascade suppression factor of Eqs. (39–40).
(iii) The engine's power is deposited in each layer in proportion to its
mass, instead of diffusing out from a central cavity through the whole
ejecta.
(iv) The ejecta are not accelerated by the injected energy (Eq. 17 is not
integrated), so the velocities stay those of Eq. (10).

**G. Magnetar models in the bands vs bolometrically.** With magnetar heating
the κ = 20 models peak later and **brighter** than κ = 1 in all U–K bands
(by 0.6–1.4 mag for *B* = 10¹⁵ G), although their bolometric peak is lower
(4.1 × 10⁴⁵ vs 5.2 × 10⁴⁶ erg s⁻¹). The engine heats the photosphere to
*T*_eff ~ 10^4.5–10⁵ K, so all six bands sit on the Rayleigh–Jeans side of the
spectrum, where *F*_ν ∝ *R*_ph² *T*_eff. The larger, cooler photosphere of the
opaque ejecta therefore emits more in-band flux despite radiating less in
total.

**H. Galactic budget.** The delay-time distribution d*N*/d*t* ∝ 1/*t* is
evaluated at the galaxy's age *t*, as if its stellar population had formed
at *t* = 0, and is scaled by the luminosity *L*(*t*) of the current
star-formation epoch. A full chemical-evolution treatment would convolve the
star-formation history with the delay-time distribution. The optional
Madau & Dickinson (2014) correction scales the local volumetric rate by
ψ(*z*)/ψ(0). The time–redshift inversion needs `z_max` above the redshift of
the earliest step (*z* ≈ 89 at 0.02 Gyr). The value of 20 recovered from the
project chats raises an error there, so the package uses 1000.

## References

* Barnes J. et al. 2016, ApJ, 829, 110
* Bauswein A., Goriely S. & Janka H.-T. 2013, ApJ, 773, 78
* Kochanek C. S. et al. 2001, ApJ, 560, 566
* Korobkin O. et al. 2012, MNRAS, 426, 1940
* Lattimer J. M. & Schutz B. F. 2005, ApJ, 629, 979
* Madau P. & Dickinson M. 2014, ARA&A, 52, 415
* Metzger B. D. 2019, Living Rev. Relativ., 23, 1
* Schechter P. 1976, ApJ, 203, 297
* Tanaka M. et al. 2019, ApJ, 880, 159 (opacities quoted in Metzger Eq. 20)
* Wang L. J. et al. 2015, ApJ, 807, 147
* Zhang B. 2018, *The Physics of Gamma-Ray Bursts*, Cambridge University Press
* Zhang B. & Mészáros P. 2001, ApJL, 552, L35
