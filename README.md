# kerr-horizon

**Zero-dependency C++17 + OpenMP exact Spinning Kerr Black Hole (`a/M = 0.998`, Thorne extremal spin limit) null geodesic raytracer & shadow physics engine.**

**[Live Interactive Kerr Black Hole Observatory → https://psreek-ai.github.io/kerr-horizon/](https://psreek-ai.github.io/kerr-horizon/)**

![Extreme Kerr Black Hole (a/M = 0.998, inclination 83 deg)](assets/kerr_shadow.png)

---

## Spin Comparison: Schwarzschild vs. Extreme Kerr

Frame dragging around a maximally spinning Kerr black hole (`a/M = 0.998`) pulls the prograde spherical photon orbit inward to `r_ph+ = 1.074 M`, flattening the approaching (left) shadow boundary into Bardeen's characteristic **D-shape** and shifting the entire shadow centroid rightward by **`+2.4429 M`** relative to the black hole's coordinate center:

![Schwarzschild vs Extreme Kerr with Bardeen Exact Analytical Critical Curve Overlay](assets/spin_comparison.png)

---

## Physics & Mathematical Formulation

In geometrized units (`G = c = M = 1`) and Boyer-Lindquist coordinates `(t, r, theta, phi)`, the Kerr metric is governed by $\Sigma = r^2 + a^2 \cos^2\theta$ and $\Delta = r^2 - 2r + a^2$, with event horizon $r_+ = 1 + \sqrt{1 - a^2}$ and outer ergosphere $r_{\text{ergo}}(\theta) = 1 + \sqrt{1 - a^2\cos^2\theta}$.

To eliminate $O(r_0^4)$ large-radius numerical stiffness and remain regular all the way from asymptotic spatial infinity ($u = 0$) to the event horizon ($u = 1/r_+$), `kerr_raytracer.cpp` integrates the exact Hamiltonian null geodesic equations in **inverse-radius Mino time** ($u = 1/r$, $v_u = du/d\lambda = -u^2 \Delta p_r$):

$$\frac{du}{d\lambda} = v_u, \qquad \frac{d\theta}{d\lambda} = p_\theta$$

$$\frac{d\phi}{d\lambda} = \frac{u(2aE - a^2 L_z u)}{1 - 2u + a^2 u^2} + \frac{L_z}{\sin^2\theta}$$

$$\frac{dv_u}{d\lambda} = 2a(aE - L_z) u W(u) - (u - 3u^2 + 2a^2 u^3)\mathcal{K}_{\text{inst}}$$

$$\frac{dp_\theta}{d\lambda} = \cos\theta \sin\theta \left(\frac{L_z^2}{\sin^4\theta} - a^2 E^2\right)$$

where $W(u) = E + a(aE - L_z)u^2$ and $\mathcal{K}_{\text{inst}} = Q_{\text{inst}}(\theta, p_\theta) + (L_z - aE)^2$ is computed dynamically from the integrated $(\theta, p_\theta)$ state so neither the null shell $g^{\mu\nu}p_\mu p_\nu = 0$ nor the Carter constant $Q$ is artificially clamped.

### Relativistic Accretion Disk & Doppler Beaming
- Thin equatorial prograde Keplerian disk spanning $[r_{\text{ISCO}}, 18M]$ with Novikov-Thorne zero-torque inner cutoff and sheared plasma turbulence.
- Exact relativistic redshift & Doppler beaming factor:
  $$g = \frac{\nu_{\text{obs}}}{\nu_{\text{emit}}} = \frac{\sqrt{1 - \frac{3}{r} + 2a r^{-3/2}}}{1 + (a - L_z/E) r^{-3/2}}$$
- Bolometric specific intensity transforms via Liouville's theorem as $I_{\text{obs}} = g^4 I_{\text{emit}}$ with observed Planckian blackbody temperature $T_{\text{obs}} = g \, T_{\text{emit}}$, producing intense blue-white relativistic beaming on the approaching left limb and deep crimson dimming on the receding right limb.
- Multi-order gravitational lensing captures the $n = 0$ direct disk, $n = 1$ lensed upper/lower arches, and $n \ge 2$ asymmetric D-shaped photon sub-rings.

---

## Mathematical Self-Verification Results

Every execution of `kerr_raytracer` runs a built-in verification suite before rendering:

### 1. Exact Relativistic Radii (`G = c = M = 1`)

| Spacetime | Spin $a/M$ | Event Horizon $r_+$ | Equatorial Ergosphere $r_{\text{ergo}}$ | Prograde ISCO $r_{\text{ISCO}}$ |
| :--- | :---: | :---: | :---: | :---: |
| Schwarzschild | `0.000` | `2.000000 M` | `2.000000 M` | `6.000000 M` |
| Extreme Kerr (Thorne Limit) | `0.998` | `1.063214 M` | `2.000000 M` | `1.236971 M` |

### 2. Geodesic Invariant Conservation Along Multi-Revolution Photon-Ring Orbits (`a/M = 0.998`)

| Test Orbit | Azimuthal Revolutions | $\max \|g^{\mu\nu} p_\mu p_\nu\|$ | $\max \|\Delta Q\| / (\|Q\| + 1)$ | Threshold |
| :--- | :---: | :---: | :---: | :---: |
| Near-prograde photon ring ($r_p = 1.25 M$) | `14.14` full orbits | `2.164e-11` | `6.171e-12` | `< 1.0e-08` (**PASS**) |
| Inclined spherical photon ring ($r_p = 2.40 M$) | `4.13` full orbits | `5.637e-11` | `1.042e-11` | `< 1.0e-08` (**PASS**) |

### 3. Bardeen Exact Analytical Shadow Boundary Verification ($\theta_0 = 90^\circ$)

| Shadow Metric | Analytical (Bardeen 1973) | Raytraced (RK4) | Relative Error |
| :--- | :---: | :---: | :---: |
| Schwarzschild ($a = 0$) $b_c = 3\sqrt{3}$ | `5.196152 M` | `5.196152 M` | `< 0.0001%` (**PASS**) |
| Extreme Kerr ($a = 0.998$) $\alpha_{\min}$ (prograde flat edge) | `-2.110888 M` | `-2.110888 M` | `< 0.0001%` (**PASS**) |
| Extreme Kerr ($a = 0.998$) $\alpha_{\max}$ (retrograde edge) | `+6.996666 M` | `+6.996666 M` | `< 0.0001%` (**PASS**) |
| Extreme Kerr ($a = 0.998$) $\beta_{\max}$ (vertical extent) | `5.196152 M` | `5.196152 M` | `< 0.0001%` (**PASS**) |
| Frame-dragging centroid shift $\Delta\alpha_c$ | `+2.442889 M` | `+2.442889 M` | `< 0.0001%` (**PASS**) |

---

## Build & Run

Requires only a C++17 compiler with OpenMP (`g++` or `clang++`). Zero external libraries.

```bash
# Compile
make

# Run mathematical self-verification suite only
make verify

# Verify and render kerr_a0998.ppm (960x540, 2x2 SSAA) + spin_comparison.ppm
make run

# Render and convert PPM outputs to PNG in assets/ (requires ffmpeg)
make png

# Clean binaries and raw .ppm files
make clean
```

---

## Interactive Web Observatory

Open [`index.html`](index.html) directly in any browser or visit the live deployment at **[psreek-ai.github.io/kerr-horizon](https://psreek-ai.github.io/kerr-horizon/)**:

- Progressive client-side RK4 Kerr geodesic raytracer (no WebGL/GPU required)
- Live spin ($a/M \in [0.000, 0.998]$) and inclination ($\theta_0 \in [5^\circ, 89^\circ]$) controls
- Relativistic Doppler beaming ($I_{\text{obs}} = g^4 I_{\text{emit}}$) and Bardeen analytical critical curve overlay toggles
- Live telemetry readouts of $r_+$, $r_{\text{ergo}}$, $r_{\text{ISCO}}$, shadow extents, and frame-dragging centroid shift

---

## License

MIT License — see [LICENSE](LICENSE).
