// ============================================================================
// kerr-horizon: Exact Spinning Kerr Black Hole Null Geodesic Raytracer
// ============================================================================
// Zero-dependency C++17 + OpenMP general-relativistic raytracer integrating
// the exact Hamiltonian geodesic equations of the Kerr metric in Boyer-Lindquist
// coordinates (geometrized units G = c = M = 1) using adaptive 4th-order
// Runge-Kutta (RK4) in Mino time.
//
// Features:
//  - Exact Kerr metric Hamiltonian ODEs with conserved E, L_z, and Carter Q
//  - Self-verification suite:
//      1. Null invariant |g^{mu nu} p_mu p_nu| < 1e-8 and Carter constant
//         |dQ|/(|Q|+1) < 1e-8 along multi-revolution photon-ring orbits (a=0.998)
//      2. Exact analytical shadow boundary verification for Schwarzschild (a=0,
//         b_c = 3*sqrt(3)) and extremal Kerr (a=0.998, Bardeen critical curve)
//      3. Exact Bardeen-Press-Teukolsky ISCO radius verification
//  - High-resolution (960x540) relativistic accretion disk rendering with
//    Novikov-Thorne emissivity, exact Doppler beaming & gravitational redshift
//    g = nu_obs / nu_emit (I_obs = g^4 I_emit), blackbody spectral shifting,
//    multi-order photon sub-rings (n=0, 1, 2+), lensed starfield, and bloom
//  - Side-by-side Schwarzschild (a=0) vs Kerr (a=0.998) comparison panel with
//    exact Bardeen analytical critical curve overlay
//
// Compile: g++ -O3 -std=c++17 -fopenmp -march=native -o kerr_raytracer kerr_raytracer.cpp -lm
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace kerr {

constexpr double PI = 3.14159265358979323846264338327950288;
constexpr double DEG2RAD = PI / 180.0;

// ============================================================================
// Exact Kerr Metric Analytical Quantities (G = c = M = 1)
// ============================================================================

inline double event_horizon(double a) {
    return 1.0 + std::sqrt(std::max(0.0, 1.0 - a * a));
}

inline double ergosphere_radius(double a, double theta) {
    double c = std::cos(theta);
    return 1.0 + std::sqrt(std::max(0.0, 1.0 - a * a * c * c));
}

// Bardeen, Press & Teukolsky (1972) exact ISCO radius
inline double isco_radius(double a, bool prograde = true) {
    double a2 = a * a;
    double cbrt_1ma2 = std::cbrt(std::max(0.0, 1.0 - a2));
    double z1 = 1.0 + cbrt_1ma2 * (std::cbrt(1.0 + a) + std::cbrt(std::max(0.0, 1.0 - a)));
    double z2 = std::sqrt(3.0 * a2 + z1 * z1);
    double root = std::sqrt(std::max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)));
    return prograde ? (3.0 + z2 - root) : (3.0 + z2 + root);
}

// Exact equatorial photon orbit radii (prograde: +, retrograde: -)
inline double equatorial_photon_orbit(double a, bool prograde) {
    double arg = prograde ? -a : a;
    arg = std::clamp(arg, -1.0, 1.0);
    return 2.0 * (1.0 + std::cos((2.0 / 3.0) * std::acos(arg)));
}

// Bardeen (1973) exact analytical critical curve (alpha, beta) for spherical
// photon orbit radius r_p at observer inclination theta0
struct ShadowPoint {
    double alpha;
    double beta;
    bool valid;
};

inline ShadowPoint bardeen_critical_point(double a, double theta0, double rp) {
    if (std::abs(a) < 1e-12) {
        return {0.0, 0.0, false};
    }
    double sin0 = std::sin(theta0);
    double cos0 = std::cos(theta0);
    double cot0 = cos0 / sin0;
    double denom = a * (rp - 1.0);
    double xi = -(rp * rp * (rp - 3.0) + a * a * (rp + 1.0)) / denom;
    double eta = -(rp * rp * rp * (rp * (rp - 3.0) * (rp - 3.0) - 4.0 * a * a)) / (denom * denom);
    double alpha = -xi / sin0;
    double beta2 = eta + a * a * cos0 * cos0 - xi * xi * cot0 * cot0;
    if (beta2 < 0.0) {
        return {alpha, 0.0, false};
    }
    return {alpha, std::sqrt(beta2), true};
}

// Sample full closed Bardeen analytical critical curve for any spin a and theta0
std::vector<std::pair<double, double>> compute_bardeen_curve(double a, double theta0, int samples = 2000) {
    std::vector<std::pair<double, double>> upper, lower;
    if (std::abs(a) < 1e-9) {
        double bc = 3.0 * std::sqrt(3.0);
        std::vector<std::pair<double, double>> circle;
        circle.reserve(samples + 1);
        for (int i = 0; i <= samples; ++i) {
            double phi = 2.0 * PI * i / samples;
            circle.emplace_back(bc * std::cos(phi), bc * std::sin(phi));
        }
        return circle;
    }

    double rp_min = equatorial_photon_orbit(a, true);
    double rp_max = equatorial_photon_orbit(a, false);

    // Find exact [r1, r2] interval where beta^2 >= 0
    double r1 = rp_min, r2 = rp_max;
    double sin0 = std::sin(theta0);
    double cos0 = std::cos(theta0);
    double cot0 = cos0 / sin0;

    auto beta2_fn = [&](double rp) {
        double denom = a * (rp - 1.0);
        double xi = -(rp * rp * (rp - 3.0) + a * a * (rp + 1.0)) / denom;
        double eta = -(rp * rp * rp * (rp * (rp - 3.0) * (rp - 3.0) - 4.0 * a * a)) / (denom * denom);
        return eta + a * a * cos0 * cos0 - xi * xi * cot0 * cot0;
    };

    // Scan to bracket roots of beta2_fn on [rp_min, rp_max]
    const int scanN = 20000;
    double first_pos = -1.0, last_pos = -1.0;
    double prev_r = rp_min, prev_v = beta2_fn(rp_min);
    for (int i = 1; i <= scanN; ++i) {
        double r = rp_min + (rp_max - rp_min) * (double(i) / scanN);
        double v = beta2_fn(r);
        if (v >= 0.0) {
            if (first_pos < 0.0) {
                // Bisect left root
                double lo = prev_r, hi = r;
                if (prev_v < 0.0) {
                    for (int k = 0; k < 60; ++k) {
                        double mid = 0.5 * (lo + hi);
                        if (beta2_fn(mid) >= 0.0) hi = mid; else lo = mid;
                    }
                    first_pos = hi;
                } else {
                    first_pos = rp_min;
                }
            }
            last_pos = r;
        } else if (first_pos >= 0.0 && prev_v >= 0.0) {
            // Bisect right root
            double lo = prev_r, hi = r;
            for (int k = 0; k < 60; ++k) {
                double mid = 0.5 * (lo + hi);
                if (beta2_fn(mid) >= 0.0) lo = mid; else hi = mid;
            }
            last_pos = lo;
            break;
        }
        prev_r = r;
        prev_v = v;
    }

    if (first_pos < 0.0) return {};
    r1 = first_pos;
    r2 = last_pos;

    // Cosine spacing clusters points tightly near the endpoints (where d(beta)/dr -> inf)
    for (int i = 0; i <= samples; ++i) {
        double u = 0.5 * (1.0 - std::cos(PI * double(i) / samples));
        double rp = r1 + (r2 - r1) * u;
        auto pt = bardeen_critical_point(a, theta0, rp);
        double b = pt.valid ? pt.beta : 0.0;
        upper.emplace_back(pt.alpha, b);
        lower.emplace_back(pt.alpha, -b);
    }

    std::vector<std::pair<double, double>> curve;
    curve.reserve(2 * samples + 2);
    for (const auto& p : upper) curve.push_back(p);
    for (int i = static_cast<int>(lower.size()) - 1; i >= 0; --i) curve.push_back(lower[i]);
    return curve;
}

// ============================================================================
// Exact Hamiltonian Geodesic Integrator in Boyer-Lindquist / Mino Time
// ============================================================================
// Inverse-radius canonical formulation u = 1/r in Mino time lambda:
//   State vector y = (u, theta, phi, v_u, p_theta)
//   where u = 1/r in [0, 1/r_+], v_u = du/dlambda = -u^2 * Delta * p_r
//   (O(1) and smooth everywhere from asymptotic infinity u = 0 across r_+!),
//   and conserved momenta are E = -p_t = 1, L_z = p_phi.
//
// Exact Mino-time equations (derived directly from H = 1/2 g^{mu nu} p_mu p_nu = 0):
//   W(u) = E + a*(a*E - L_z)*u^2
//   D_u  = 1 - 2*u + a^2*u^2   (= Delta * u^2)
//   du/dlambda       = v_u
//   dtheta/dlambda   = p_theta
//   dphi/dlambda     = u*(2*a*E - a^2*L_z*u)/D_u + L_z / sin^2(theta)
//   dv_u/dlambda     = 2*a*(a*E - L_z)*u*W(u) - (u - 3*u^2 + 2*a^2*u^3)*K_inst
//   dp_theta/dlambda = cos(theta)*sin(theta)*(L_z^2 / sin^4(theta) - a^2*E^2)
//
// Note: K_inst = Q_inst + (L_z - a*E)^2 is evaluated dynamically from (theta, p_theta),
// so NEITHER Q NOR g^{mu nu} p_mu p_nu is artificially clamped during integration.

struct GeodesicState {
    double u;       // 1 / r
    double theta;
    double phi;
    double vu;      // du / dlambda
    double ptheta;
};

struct GeodesicParams {
    double a;
    double a2;
    double E;
    double Lz;
    double Lz2;
    double Lz_minus_aE_sq;
    double a_aE_minus_Lz;
    double r_plus;
    double u_plus;
};

inline double carter_Q(const GeodesicState& s, const GeodesicParams& p) {
    double sin_th = std::sin(s.theta);
    double cos_th = std::cos(s.theta);
    double sin2 = sin_th * sin_th;
    double lz_term = (std::abs(p.Lz) > 1e-15 && sin2 > 1e-30) ? (p.Lz2 / sin2) : 0.0;
    return s.ptheta * s.ptheta + cos_th * cos_th * (lz_term - p.a2 * p.E * p.E);
}

// Direct tensor contraction g^{mu nu} p_mu p_nu from exact contravariant Kerr metric
inline double null_invariant(const GeodesicState& s, const GeodesicParams& p) {
    if (s.u <= 1e-9) return 0.0;
    double r = 1.0 / s.u;
    double sin_th = std::sin(s.theta);
    double cos_th = std::cos(s.theta);
    double sin2 = sin_th * sin_th;
    double cos2 = cos_th * cos_th;

    double Sigma = r * r + p.a2 * cos2;
    double Delta = r * r - 2.0 * r + p.a2;
    double r2_p_a2 = r * r + p.a2;
    double A = r2_p_a2 * r2_p_a2 - p.a2 * Delta * sin2;

    double g_tt = -A / (Sigma * Delta);
    double g_tphi = -2.0 * p.a * r / (Sigma * Delta);
    double g_rr = Delta / Sigma;
    double g_thth = 1.0 / Sigma;

    double pt = -p.E;
    double pr = -s.vu / (1.0 - 2.0 * s.u + p.a2 * s.u * s.u);
    double pth = s.ptheta;
    double pphi = p.Lz;

    double g_phiphi_pphi2 = 0.0;
    if (std::abs(pphi) > 1e-15 && sin2 > 1e-30) {
        double g_phiphi = (Delta - p.a2 * sin2) / (Sigma * Delta * sin2);
        g_phiphi_pphi2 = g_phiphi * pphi * pphi;
    }

    return g_tt * pt * pt + 2.0 * g_tphi * pt * pphi + g_phiphi_pphi2
         + g_rr * pr * pr + g_thth * pth * pth;
}

inline GeodesicState rhs_geodesic(const GeodesicState& s, const GeodesicParams& p, double dir) {
    double u = s.u;
    double u2 = u * u;
    double sin_th = std::sin(s.theta);
    double cos_th = std::cos(s.theta);
    double sin2 = sin_th * sin_th;
    double cos2 = cos_th * cos_th;

    double Du = 1.0 - 2.0 * u + p.a2 * u2;
    double W = p.E + p.a_aE_minus_Lz * u2;

    double inv_sin2 = (std::abs(p.Lz) > 1e-15 && sin2 > 1e-30) ? (1.0 / sin2) : 0.0;
    double Q_inst = s.ptheta * s.ptheta + cos2 * (p.Lz2 * inv_sin2 - p.a2 * p.E * p.E);
    double K_inst = Q_inst + p.Lz_minus_aE_sq;

    double du = s.vu;
    double dth = s.ptheta;
    double dphi = (u * (2.0 * p.a * p.E - p.a2 * p.Lz * u)) / Du + p.Lz * inv_sin2;
    double dvu = 2.0 * p.a_aE_minus_Lz * u * W - (u - 3.0 * u2 + 2.0 * p.a2 * u2 * u) * K_inst;
    double dpth = cos_th * sin_th * (p.Lz2 * inv_sin2 * inv_sin2 - p.a2 * p.E * p.E);

    return {dir * du, dir * dth, dir * dphi, dir * dvu, dir * dpth};
}

inline GeodesicState rk4_step(const GeodesicState& s, const GeodesicParams& p, double h, double dir) {
    GeodesicState k1 = rhs_geodesic(s, p, dir);
    GeodesicState s2 = {
        s.u + 0.5 * h * k1.u,
        s.theta + 0.5 * h * k1.theta,
        s.phi + 0.5 * h * k1.phi,
        s.vu + 0.5 * h * k1.vu,
        s.ptheta + 0.5 * h * k1.ptheta
    };
    GeodesicState k2 = rhs_geodesic(s2, p, dir);
    GeodesicState s3 = {
        s.u + 0.5 * h * k2.u,
        s.theta + 0.5 * h * k2.theta,
        s.phi + 0.5 * h * k2.phi,
        s.vu + 0.5 * h * k2.vu,
        s.ptheta + 0.5 * h * k2.ptheta
    };
    GeodesicState k3 = rhs_geodesic(s3, p, dir);
    GeodesicState s4 = {
        s.u + h * k3.u,
        s.theta + h * k3.theta,
        s.phi + h * k3.phi,
        s.vu + h * k3.vu,
        s.ptheta + h * k3.ptheta
    };
    GeodesicState k4 = rhs_geodesic(s4, p, dir);

    constexpr double c6 = 1.0 / 6.0;
    GeodesicState out = {
        s.u      + h * c6 * (k1.u      + 2.0 * k2.u      + 2.0 * k3.u      + k4.u),
        s.theta  + h * c6 * (k1.theta  + 2.0 * k2.theta  + 2.0 * k3.theta  + k4.theta),
        s.phi    + h * c6 * (k1.phi    + 2.0 * k2.phi    + 2.0 * k3.phi    + k4.phi),
        s.vu     + h * c6 * (k1.vu     + 2.0 * k2.vu     + 2.0 * k3.vu     + k4.vu),
        s.ptheta + h * c6 * (k1.ptheta + 2.0 * k2.ptheta + 2.0 * k3.ptheta + k4.ptheta)
    };

    // Exact pole reflection if a zero-Lz ray crosses theta = 0 or pi
    if (out.theta < 0.0) {
        out.theta = -out.theta;
        out.ptheta = -out.ptheta;
        out.phi += PI;
    } else if (out.theta > PI) {
        out.theta = 2.0 * PI - out.theta;
        out.ptheta = -out.ptheta;
        out.phi += PI;
    }
    return out;
}

// Physics-based adaptive step size near horizon, photon sphere, and polar turning points
inline double adaptive_step(const GeodesicState& s, const GeodesicParams& p, double quality = 1.0) {
    double u = std::max(0.0, s.u);
    double sin_th = std::max(1e-6, std::abs(std::sin(s.theta)));
    double Du = std::max(1e-6, 1.0 - 2.0 * u + p.a2 * u * u);

    // Horizon / photon-sphere refinement (shrinks smoothly as u -> u_plus)
    double dist_u = std::max(1e-5, p.u_plus - u);
    double h_u = 0.014 * std::sqrt(dist_u + 0.03) / (std::abs(s.vu) + 0.6);

    // Azimuthal frame-dragging timescale near horizon (dphi/dlambda ~ 1/Du)
    double h_phi = 0.025 * Du / (u * std::abs(2.0 * p.a - p.a2 * p.Lz * u) + Du);

    // Polar turnaround timescale (shrinks smoothly near theta -> 0, pi)
    double angular_rate = std::abs(s.ptheta) + std::abs(p.Lz) / sin_th + 1.0;
    double h_th = 0.030 * sin_th / angular_rate;

    // Gentle step limit in weak field so equatorial crossings are cleanly resolved
    double h = std::min({h_u, h_phi, h_th, 0.012});
    h /= quality;
    return std::clamp(h, 2e-6, 0.02);
}

// Initialize exact backward-traced geodesic from Bardeen asymptotic observer screen (alpha, beta)
inline bool init_ray_from_screen(double a, double r0, double theta0,
                                 double alpha, double beta,
                                 GeodesicState& state, GeodesicParams& params) {
    double sin0 = std::sin(theta0);
    double cos0 = std::cos(theta0);

    params.a = a;
    params.a2 = a * a;
    params.E = 1.0;
    params.Lz = -alpha * sin0;
    params.Lz2 = params.Lz * params.Lz;
    params.Lz_minus_aE_sq = (params.Lz - a) * (params.Lz - a);
    params.a_aE_minus_Lz = a * (a - params.Lz);
    params.r_plus = event_horizon(a);
    params.u_plus = 1.0 / params.r_plus;

    double Q0 = beta * beta + cos0 * cos0 * (alpha * alpha - params.a2);
    double K0 = Q0 + params.Lz_minus_aE_sq;

    double u0 = (r0 > 0.0) ? (1.0 / r0) : 0.0;
    double u02 = u0 * u0;
    double W0 = params.E + params.a_aE_minus_Lz * u02;
    double Du0 = 1.0 - 2.0 * u0 + params.a2 * u02;
    double U0 = W0 * W0 - u02 * Du0 * K0;
    if (U0 <= 0.0) return false;

    state.u = u0;
    state.theta = theta0;
    state.phi = 0.0;
    state.vu = -std::sqrt(U0);  // physical outgoing photon (du/dlambda < 0) -> backward step increases u
    state.ptheta = beta;        // physical +beta -> backward step moves toward -theta (up)
    return true;
}

// ============================================================================
// Built-In Mathematical Self-Verification Suite
// ============================================================================

struct VerificationReport {
    bool all_passed = false;
    double max_null_err_prograde = 0.0;
    double max_carter_err_prograde = 0.0;
    double revolutions_prograde = 0.0;
    double max_null_err_inclined = 0.0;
    double max_carter_err_inclined = 0.0;
    double revolutions_inclined = 0.0;
    double schw_bc_analytical = 0.0;
    double schw_bc_raytraced = 0.0;
    double schw_bc_rel_err_pct = 0.0;
    double kerr_amin_analytical = 0.0;
    double kerr_amin_raytraced = 0.0;
    double kerr_amin_rel_err_pct = 0.0;
    double kerr_amax_analytical = 0.0;
    double kerr_amax_raytraced = 0.0;
    double kerr_amax_rel_err_pct = 0.0;
    double kerr_bmax_analytical = 0.0;
    double kerr_bmax_raytraced = 0.0;
    double kerr_bmax_rel_err_pct = 0.0;
    double isco_schw = 0.0;
    double isco_kerr = 0.0;
    double r_plus_kerr = 0.0;
};

// Trace a ray strictly to classify CAPTURED (true) vs ESCAPED (false)
bool ray_is_captured(double a, double theta0, double alpha, double beta,
                     double r0 = 0.0, double quality = 2.0,
                     double* out_max_null = nullptr,
                     double* out_max_carter = nullptr,
                     double* out_dphi = nullptr) {
    GeodesicState s;
    GeodesicParams p;
    if (!init_ray_from_screen(a, r0, theta0, alpha, beta, s, p)) return true;

    double Q0 = carter_Q(s, p);
    double max_null = 0.0;
    double max_dQ = 0.0;
    double phi_start = s.phi;
    double u_capture = 1.0 / (p.r_plus + 1e-3);

    for (int step = 0; step < 50000; ++step) {
        double h = adaptive_step(s, p, quality);
        s = rk4_step(s, p, h, -1.0);

        if (out_max_null || out_max_carter) {
            if (s.u > 1e-5 && s.u < 1.0 / (p.r_plus + 3e-3)) {
                double ni = std::abs(null_invariant(s, p));
                if (ni > max_null) max_null = ni;
                double dQ = std::abs(carter_Q(s, p) - Q0) / (std::abs(Q0) + 1.0);
                if (dQ > max_dQ) max_dQ = dQ;
            }
        }

        if (s.u >= u_capture) {
            if (out_max_null) *out_max_null = max_null;
            if (out_max_carter) *out_max_carter = max_dQ;
            if (out_dphi) *out_dphi = std::abs(s.phi - phi_start);
            return true;
        }
        if (s.u <= 0.0 && s.vu > 0.0) {
            // Escaped back to asymptotic spatial infinity (u = 0)
            if (out_max_null) *out_max_null = max_null;
            if (out_max_carter) *out_max_carter = max_dQ;
            if (out_dphi) *out_dphi = std::abs(s.phi - phi_start);
            return false;
        }
    }
    if (out_max_null) *out_max_null = max_null;
    if (out_max_carter) *out_max_carter = max_dQ;
    if (out_dphi) *out_dphi = std::abs(s.phi - phi_start);
    return true;
}

VerificationReport run_self_verification() {
    VerificationReport rep;
    const double a_ext = 0.998;
    const double theta_eq = 0.5 * PI;

    std::cout << "====================================================================\n";
    std::cout << "  KERR-HORIZON MATHEMATICAL SELF-VERIFICATION SUITE (a/M = 0.998)\n";
    std::cout << "====================================================================\n\n";

    // --- Test 1: Exact ISCO & Horizon radii ---
    rep.isco_schw = isco_radius(0.0, true);
    rep.isco_kerr = isco_radius(a_ext, true);
    rep.r_plus_kerr = event_horizon(a_ext);

    std::cout << "[1] Exact Relativistic Radii (G = c = M = 1)\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "    Schwarzschild (a = 0.000): r_+ = " << event_horizon(0.0)
              << " M, r_ergo(eq) = " << ergosphere_radius(0.0, theta_eq)
              << " M, r_ISCO = " << rep.isco_schw << " M\n";
    std::cout << "    Extreme Kerr  (a = 0.998): r_+ = " << rep.r_plus_kerr
              << " M, r_ergo(eq) = " << ergosphere_radius(a_ext, theta_eq)
              << " M, r_ISCO = " << rep.isco_kerr << " M (prograde)\n";
    bool test_isco = (std::abs(rep.isco_schw - 6.0) < 1e-12) &&
                     (std::abs(rep.isco_kerr - 1.236972) < 1e-4);
    std::cout << "    Status: " << (test_isco ? "PASS" : "FAIL") << "\n\n";

    // --- Test 2: Conservation of Null Invariant & Carter Constant ---
    // Compute exact Bardeen critical points for a = 0.998, theta0 = 90 deg
    double rp_pro = equatorial_photon_orbit(a_ext, true);
    double rp_ret = equatorial_photon_orbit(a_ext, false);
    auto pt_pro = bardeen_critical_point(a_ext, theta_eq, rp_pro);
    auto pt_ret = bardeen_critical_point(a_ext, theta_eq, rp_ret);

    // Tightly-wound inclined spherical photon-ring orbit (rp = 2.4M, big Q and L_z!)
    auto pt_inc = bardeen_critical_point(a_ext, theta_eq, 2.40);
    // Offset slightly outside the critical curve so the photon winds multiple times
    // around the black hole and escapes back to r0!
    double eps_ring = 2e-5;
    double dphi_inc = 0.0;
    ray_is_captured(a_ext, theta_eq, pt_inc.alpha, pt_inc.beta + eps_ring,
                    0.0, 4.0,
                    &rep.max_null_err_inclined, &rep.max_carter_err_inclined, &dphi_inc);
    rep.revolutions_inclined = dphi_inc / (2.0 * PI);

    // Tightly-wound near-prograde photon-ring orbit (rp = 1.25M, close to horizon!)
    auto pt_near_pro = bardeen_critical_point(a_ext, theta_eq, 1.25);
    double dphi_pro = 0.0;
    ray_is_captured(a_ext, theta_eq, pt_near_pro.alpha - eps_ring, pt_near_pro.beta,
                    0.0, 4.0,
                    &rep.max_null_err_prograde, &rep.max_carter_err_prograde, &dphi_pro);
    rep.revolutions_prograde = dphi_pro / (2.0 * PI);

    std::cout << "[2] Geodesic Conservation Along Tightly-Wound Photon-Ring Orbits (a = 0.998)\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "    Near-prograde ring (r_p=1.25M, " << std::fixed << std::setprecision(2)
              << rep.revolutions_prograde << " full orbits):\n"
              << std::scientific << std::setprecision(3)
              << "      max |g^{mu nu} p_mu p_nu|  = " << rep.max_null_err_prograde << "  (limit < 1.000e-08)\n"
              << "      max |dQ| / (|Q| + 1)       = " << rep.max_carter_err_prograde << "  (limit < 1.000e-08)\n";
    std::cout << "    Inclined spherical ring (r_p=2.40M, " << std::fixed << std::setprecision(2)
              << rep.revolutions_inclined << " full orbits):\n"
              << std::scientific << std::setprecision(3)
              << "      max |g^{mu nu} p_mu p_nu|  = " << rep.max_null_err_inclined << "  (limit < 1.000e-08)\n"
              << "      max |dQ| / (|Q| + 1)       = " << rep.max_carter_err_inclined << "  (limit < 1.000e-08)\n";
    bool test_cons = (rep.max_null_err_prograde < 1e-8) &&
                     (rep.max_carter_err_prograde < 1e-8) &&
                     (rep.max_null_err_inclined < 1e-8) &&
                     (rep.max_carter_err_inclined < 1e-8);
    std::cout << "    Status: " << (test_cons ? "PASS" : "FAIL") << "\n\n";

    // --- Test 3: Exact Analytical Shadow Boundary Verification ---
    // 3a) Schwarzschild (a = 0) critical impact parameter b_c = 3*sqrt(3)
    rep.schw_bc_analytical = 3.0 * std::sqrt(3.0);
    {
        double lo = 4.5, hi = 6.0;
        for (int i = 0; i < 45; ++i) {
            double mid = 0.5 * (lo + hi);
            if (ray_is_captured(0.0, theta_eq, mid, 0.0, 0.0, 2.5)) lo = mid; else hi = mid;
        }
        rep.schw_bc_raytraced = 0.5 * (lo + hi);
        rep.schw_bc_rel_err_pct = 100.0 * std::abs(rep.schw_bc_raytraced - rep.schw_bc_analytical) / rep.schw_bc_analytical;
    }

    // 3b) Extreme Kerr (a = 0.998, equatorial observer): alpha_min, alpha_max, beta_max
    rep.kerr_amin_analytical = pt_pro.alpha; // flattened prograde left edge (~ -2.11 M)
    rep.kerr_amax_analytical = pt_ret.alpha; // retrograde right edge (~ +7.00 M)

    // Exact analytical beta_max over r_p in [rp_pro, rp_ret]
    double best_b = 0.0, best_a_at_bmax = 0.0;
    for (int i = 0; i <= 10000; ++i) {
        double rp = rp_pro + (rp_ret - rp_pro) * (double(i) / 10000.0);
        auto pt = bardeen_critical_point(a_ext, theta_eq, rp);
        if (pt.valid && pt.beta > best_b) {
            best_b = pt.beta;
            best_a_at_bmax = pt.alpha;
        }
    }
    rep.kerr_bmax_analytical = best_b;

    // Bisect raytraced alpha_min (beta = 0)
    {
        double lo = -5.0, hi = 0.0; // lo escapes, hi captured
        for (int i = 0; i < 45; ++i) {
            double mid = 0.5 * (lo + hi);
            if (ray_is_captured(a_ext, theta_eq, mid, 0.0, 0.0, 2.5)) hi = mid; else lo = mid;
        }
        rep.kerr_amin_raytraced = 0.5 * (lo + hi);
        rep.kerr_amin_rel_err_pct = 100.0 * std::abs(rep.kerr_amin_raytraced - rep.kerr_amin_analytical) / std::abs(rep.kerr_amin_analytical);
    }

    // Bisect raytraced alpha_max (beta = 0)
    {
        double lo = 0.0, hi = 9.0; // lo captured, hi escapes
        for (int i = 0; i < 45; ++i) {
            double mid = 0.5 * (lo + hi);
            if (ray_is_captured(a_ext, theta_eq, mid, 0.0, 0.0, 2.5)) lo = mid; else hi = mid;
        }
        rep.kerr_amax_raytraced = 0.5 * (lo + hi);
        rep.kerr_amax_rel_err_pct = 100.0 * std::abs(rep.kerr_amax_raytraced - rep.kerr_amax_analytical) / std::abs(rep.kerr_amax_analytical);
    }

    // Bisect raytraced beta_max at alpha = best_a_at_bmax
    {
        double lo = 0.0, hi = 7.0;
        for (int i = 0; i < 45; ++i) {
            double mid = 0.5 * (lo + hi);
            if (ray_is_captured(a_ext, theta_eq, best_a_at_bmax, mid, 0.0, 2.5)) lo = mid; else hi = mid;
        }
        rep.kerr_bmax_raytraced = 0.5 * (lo + hi);
        rep.kerr_bmax_rel_err_pct = 100.0 * std::abs(rep.kerr_bmax_raytraced - rep.kerr_bmax_analytical) / rep.kerr_bmax_analytical;
    }

    std::cout << "[3] Exact Bardeen Analytical Shadow Boundary Verification (theta_0 = 90 deg)\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "    Schwarzschild (a = 0.000):\n"
              << "      b_c analytical = " << rep.schw_bc_analytical
              << " M  |  raytraced = " << rep.schw_bc_raytraced
              << " M  (err = " << std::setprecision(4) << rep.schw_bc_rel_err_pct << "%)\n";
    std::cout << std::setprecision(6);
    std::cout << "    Extreme Kerr  (a = 0.998, D-shaped prograde-flattened shadow):\n"
              << "      alpha_min (left)  analytical = " << rep.kerr_amin_analytical
              << " M  |  raytraced = " << rep.kerr_amin_raytraced
              << " M  (err = " << std::setprecision(4) << rep.kerr_amin_rel_err_pct << "%)\n"
              << std::setprecision(6)
              << "      alpha_max (right) analytical = " << rep.kerr_amax_analytical
              << " M  |  raytraced = " << rep.kerr_amax_raytraced
              << " M  (err = " << std::setprecision(4) << rep.kerr_amax_rel_err_pct << "%)\n"
              << std::setprecision(6)
              << "      beta_max  (top)   analytical = " << rep.kerr_bmax_analytical
              << " M  |  raytraced = " << rep.kerr_bmax_raytraced
              << " M  (err = " << std::setprecision(4) << rep.kerr_bmax_rel_err_pct << "%)\n"
              << "      Frame-dragging centroid shift = +" << std::setprecision(4)
              << 0.5 * (rep.kerr_amin_raytraced + rep.kerr_amax_raytraced) << " M\n";

    bool test_shadow = (rep.schw_bc_rel_err_pct < 0.5) &&
                       (rep.kerr_amin_rel_err_pct < 0.5) &&
                       (rep.kerr_amax_rel_err_pct < 0.5) &&
                       (rep.kerr_bmax_rel_err_pct < 0.5);
    std::cout << "    Status: " << (test_shadow ? "PASS" : "FAIL") << "\n\n";

    rep.all_passed = test_isco && test_cons && test_shadow;
    std::cout << "====================================================================\n";
    std::cout << "  OVERALL SELF-VERIFICATION: " << (rep.all_passed ? "ALL TESTS PASSED" : "FAILED") << "\n";
    std::cout << "====================================================================\n\n";
    return rep;
}

// ============================================================================
// Relativistic Accretion Disk Physics & Blackbody Color Mapping
// ============================================================================

struct RGB {
    double r, g, b;
    RGB operator+(const RGB& o) const { return {r + o.r, g + o.g, b + o.b}; }
    RGB operator*(double k) const { return {r * k, g * k, b * k}; }
    RGB& operator+=(const RGB& o) { r += o.r; g += o.g; b += o.b; return *this; }
};

// Physically motivated Planckian blackbody RGB approximation (T in Kelvin, ~800K..40000K)
inline RGB blackbody_rgb(double tempK) {
    double T = std::clamp(tempK, 700.0, 45000.0) / 100.0;
    double r, g, b;

    if (T <= 66.0) {
        r = 1.0;
        g = std::clamp((99.4708025861 * std::log(std::max(1.0, T)) - 161.1195681661) / 255.0, 0.0, 1.0);
        if (T <= 19.0) {
            b = 0.0;
        } else {
            b = std::clamp((138.5177312231 * std::log(T - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0);
        }
    } else {
        r = std::clamp((329.698727446 * std::pow(T - 60.0, -0.1332047592)) / 255.0, 0.0, 1.0);
        g = std::clamp((288.1221695283 * std::pow(T - 60.0, -0.0755148492)) / 255.0, 0.0, 1.0);
        b = 1.0;
    }

    // Deep crimson fade below 1800K for heavily redshifted receding plasma
    if (tempK < 1800.0) {
        double f = std::clamp((tempK - 700.0) / 1100.0, 0.15, 1.0);
        r *= (0.45 + 0.55 * f);
        g *= f * f;
        b *= f * f * f;
    }
    return {r, g, b};
}

// Smooth value noise for Keplerian sheared turbulent plasma filaments
inline double hash2d(int ix, int iy) {
    uint32_t n = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iy) * 668265263u;
    n = (n ^ (n >> 13)) * 1274126177u;
    return double(n ^ (n >> 16)) / 4294967295.0;
}

inline double smooth_noise(double x, double y) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    double fx = x - ix;
    double fy = y - iy;
    double ux = fx * fx * (3.0 - 2.0 * fx);
    double uy = fy * fy * (3.0 - 2.0 * fy);
    double a = hash2d(ix, iy);
    double b = hash2d(ix + 1, iy);
    double c = hash2d(ix, iy + 1);
    double d = hash2d(ix + 1, iy + 1);
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

inline double fbm_disk(double r, double phi) {
    // Differential Keplerian shear winds turbulent eddies into tight spiral streaks
    double spiral = phi + 4.8 * std::log(std::max(1.0, r));
    double sx = std::cos(spiral);
    double sy = std::sin(spiral);
    double val = 0.0;
    double amp = 0.5;
    double freq = 1.0;
    for (int i = 0; i < 4; ++i) {
        val += amp * smooth_noise(r * 0.85 * freq + 2.3 * sx * freq, 2.3 * sy * freq + i * 7.1);
        freq *= 2.05;
        amp *= 0.5;
    }
    return val;
}

// Exact relativistic redshift & Doppler factor g = nu_obs / nu_emit for prograde Keplerian disk
inline double disk_redshift_factor(double r, double a, double Lz_over_E) {
    double r_m15 = std::pow(r, -1.5);
    double rad = 1.0 - 3.0 / r + 2.0 * a * r_m15;
    if (rad <= 1e-9) return 0.0;
    double denom = 1.0 + a * r_m15 - Lz_over_E * r_m15;
    if (denom <= 1e-6) return 0.0;
    return std::sqrt(rad) / denom;
}

// Evaluate accretion disk emission & optical depth at equatorial crossing (r, phi)
inline void evaluate_disk_crossing(double r, double phi, double a, double r_isco,
                                   double r_out, double Lz, int crossing_idx,
                                   bool enable_doppler,
                                   RGB& out_emission, double& out_alpha) {
    if (r < r_isco || r > r_out) {
        out_emission = {0.0, 0.0, 0.0};
        out_alpha = 0.0;
        return;
    }

    // Relativistic Novikov-Thorne flux profile with zero-torque inner edge at r_ISCO
    double x = r_isco / r;
    double inner_taper = std::max(0.0, 1.0 - std::sqrt(x));
    // Smooth outer taper over outer 42% so the foreground disk rim fades seamlessly
    double outer_taper = std::clamp((r_out - r) / (0.42 * r_out), 0.0, 1.0);
    outer_taper = outer_taper * outer_taper * (3.0 - 2.0 * outer_taper);
    outer_taper *= outer_taper;

    // Relativistic radial profile with photographic dynamic range so both approaching
    // and heavily redshifted receding plasma remain richly visible across [r_ISCO, 18M]
    double r_norm = r / r_isco;
    double radial_exp = (a > 0.5) ? -1.48 : -2.15;
    double nt_flux = std::pow(r_norm, radial_exp) * std::pow(inner_taper + 0.05, 0.55) * outer_taper;

    // Sheared Keplerian plasma filaments + subtle concentric magnetorotational rings
    double turb = fbm_disk(r, phi);
    double spiral_wave = 0.5 + 0.5 * std::sin(2.0 * phi + 7.2 * std::log(r) + 2.4 * turb);
    double ring_wave = 0.5 + 0.5 * std::sin(3.2 * r + 1.6 * turb);
    double density = (0.45 + 0.65 * turb) * (0.68 + 0.32 * spiral_wave) * (0.84 + 0.16 * ring_wave);

    // Local disk blackbody temperature (approaching left shifts blue-white; receding right shifts crimson-amber)
    double T_base = (a > 0.5) ? 6000.0 : 5300.0;
    double T_emit = T_base * std::pow(std::max(1e-4, nt_flux * (0.72 + 0.55 * density)), 0.22);

    double g = enable_doppler ? disk_redshift_factor(r, a, Lz) : 1.0;
    g = std::clamp(g, 0.05, 3.2);

    // Liouville theorem: I_obs = g^4 * I_emit; observed color temperature T_obs = g * T_emit
    double g4 = g * g * g * g;
    double T_obs = T_emit * g;
    RGB col = blackbody_rgb(T_obs);

    // Higher-order photon sub-rings (n=1 lensed arch, n>=2 sharp D-shaped photon ring)
    double order_boost = (crossing_idx == 0) ? 1.0 : (crossing_idx == 1 ? 1.45 : 2.65);
    double base_gain = (a > 0.5) ? 3.8 : 4.4;
    double intensity = base_gain * nt_flux * density * g4 * order_boost;

    out_emission = col * intensity;
    // Semi-translucent magnetized accretion disk allows n=1 and n=2 photon sub-rings to shine through
    double tau = std::clamp((0.52 * std::sqrt(nt_flux) + 0.16) * density * outer_taper, 0.0, 0.80);
    if (crossing_idx >= 1) tau = std::min(0.92, tau * 1.15);
    out_alpha = tau;
}

// Gravitationally lensed deep-space background starfield (crisp pinpoint stars + faint galactic band)
inline RGB sample_starfield(double theta, double phi) {
    double p = std::fmod(phi, 2.0 * PI);
    if (p < 0.0) p += 2.0 * PI;
    double u = p / (2.0 * PI);
    double v = theta / PI;

    // Subtle deep-space background with faint galactic dust band
    double gal = std::exp(-std::pow((v - 0.5) * 6.5, 2.0));
    double neb = smooth_noise(u * 18.0, v * 10.0) * smooth_noise(u * 42.0 + 3.1, v * 24.0);
    RGB bg = {0.003 + 0.009 * gal * neb, 0.005 + 0.011 * gal * neb, 0.011 + 0.020 * gal * neb};

    // Crisp pinpoint stars on a fine spherical cell grid
    const double gridU = 380.0;
    const double gridV = 190.0;
    double gu = u * gridU;
    double gv = v * gridV;
    int iu = static_cast<int>(std::floor(gu));
    int iv = static_cast<int>(std::floor(gv));

    double h = hash2d(iu, iv);
    if (h > 0.968) {
        double cx = 0.22 + 0.56 * hash2d(iu + 101, iv + 37);
        double cy = 0.22 + 0.56 * hash2d(iu + 211, iv + 73);
        double dx = (gu - iu) - cx;
        double dy = (gv - iv) - cy;
        double d2 = dx * dx + dy * dy;
        double star = std::exp(-d2 * 145.0);
        double mag = std::pow((h - 0.968) / 0.032, 1.75) * 1.45;
        double starT = 3600.0 + 10500.0 * hash2d(iu + 17, iv + 89);
        RGB sc = blackbody_rgb(starT);
        bg += sc * (star * mag);
    }
    return bg;
}

// ============================================================================
// Raytracing Single Pixel & Rendering High-Res Framebuffer
// ============================================================================

struct RenderConfig {
    int width = 960;
    int height = 540;
    double spin = 0.998;
    double inclination_deg = 83.0;
    double r_obs = 0.0;         // 0.0 = exact asymptotic observer (u_0 = 0)
    double r_out = 18.0;
    double fov_half_y = 10.5;   // vertical half-extent in M at screen plane
    double center_alpha = 1.6;  // shift camera center slightly right to frame D-shaped shadow
    bool enable_doppler = true;
    bool enable_stars = true;
    int supersample = 2;        // 2x2 anti-aliasing for razor-sharp photon rings
};

RGB trace_pixel_ray(const RenderConfig& cfg, double alpha, double beta,
                    double r_isco, double theta0) {
    GeodesicState s;
    GeodesicParams p;
    if (!init_ray_from_screen(cfg.spin, cfg.r_obs, theta0, alpha, beta, s, p)) {
        return {0.0, 0.0, 0.0};
    }

    RGB accum = {0.0, 0.0, 0.0};
    double transmittance = 1.0;
    int crossings = 0;

    const double u_capture = 1.0 / (p.r_plus + 1.5e-3);
    const double eq = 0.5 * PI;

    for (int step = 0; step < 5000; ++step) {
        GeodesicState prev = s;
        double h = adaptive_step(s, p, 1.15);
        s = rk4_step(s, p, h, -1.0);

        // Detect equatorial plane crossing (theta = pi/2)
        double d0 = prev.theta - eq;
        double d1 = s.theta - eq;
        if ((d0 <= 0.0 && d1 > 0.0) || (d0 >= 0.0 && d1 < 0.0)) {
            double frac = std::abs(d0) / (std::abs(d0) + std::abs(d1) + 1e-30);
            double u_hit = prev.u + frac * (s.u - prev.u);
            double phi_hit = prev.phi + frac * (s.phi - prev.phi);

            if (u_hit > 1e-6) {
                double r_hit = 1.0 / u_hit;
                if (r_hit >= r_isco && r_hit <= cfg.r_out) {
                    RGB em;
                    double op = 0.0;
                    evaluate_disk_crossing(r_hit, phi_hit, cfg.spin, r_isco, cfg.r_out,
                                           p.Lz, crossings, cfg.enable_doppler, em, op);
                    accum += em * transmittance;
                    transmittance *= (1.0 - op);
                    ++crossings;
                    if (transmittance < 0.008) break;
                }
            }
        }

        if (s.u >= u_capture) {
            // Absorbed by event horizon: pure black shadow interior
            return accum;
        }
        if (s.u <= 0.0 && s.vu > 0.0) {
            // Escaped to asymptotic infinity (u = 0): add gravitationally lensed starfield
            if (cfg.enable_stars && transmittance > 0.01) {
                double frac = prev.u / (prev.u - s.u + 1e-30);
                double th_inf = prev.theta + frac * (s.theta - prev.theta);
                double ph_inf = prev.phi + frac * (s.phi - prev.phi);
                accum += sample_starfield(th_inf, ph_inf) * transmittance;
            }
            return accum;
        }
    }
    return accum;
}

std::vector<RGB> render_hdr_scene(const RenderConfig& cfg) {
    const int W = cfg.width;
    const int H = cfg.height;
    const double aspect = double(W) / double(H);
    const double half_y = cfg.fov_half_y;
    const double half_x = half_y * aspect;
    const double theta0 = cfg.inclination_deg * DEG2RAD;
    const double r_isco = isco_radius(cfg.spin, true);
    const int SS = cfg.supersample;
    const double inv_ss2 = 1.0 / double(SS * SS);

    std::vector<RGB> hdr(W * H, {0.0, 0.0, 0.0});

    #pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RGB sum = {0.0, 0.0, 0.0};
            for (int sy = 0; sy < SS; ++sy) {
                for (int sx = 0; sx < SS; ++sx) {
                    double px = (x + (sx + 0.5) / SS) / double(W);
                    double py = (y + (sy + 0.5) / SS) / double(H);
                    double alpha = cfg.center_alpha + (2.0 * px - 1.0) * half_x;
                    double beta  = (1.0 - 2.0 * py) * half_y;
                    sum += trace_pixel_ray(cfg, alpha, beta, r_isco, theta0);
                }
            }
            hdr[y * W + x] = sum * inv_ss2;
        }
    }
    return hdr;
}

// Separable Gaussian bloom on bright relativistic plasma & photon ring
void apply_bloom(std::vector<RGB>& hdr, int W, int H, double threshold = 1.2, double strength = 0.24, int radius = 14) {
    std::vector<RGB> bright(W * H, {0.0, 0.0, 0.0});
    for (int i = 0; i < W * H; ++i) {
        double lum = 0.2126 * hdr[i].r + 0.7152 * hdr[i].g + 0.0722 * hdr[i].b;
        if (lum > threshold) {
            double scale = (lum - threshold) / (lum + 1e-6);
            bright[i] = hdr[i] * scale;
        }
    }

    std::vector<double> kernel(2 * radius + 1);
    double sigma = radius * 0.42;
    double ksum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        double w = std::exp(-0.5 * (i * i) / (sigma * sigma));
        kernel[i + radius] = w;
        ksum += w;
    }
    for (auto& w : kernel) w /= ksum;

    std::vector<RGB> tmp(W * H, {0.0, 0.0, 0.0});
    // Horizontal pass
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RGB acc = {0.0, 0.0, 0.0};
            for (int k = -radius; k <= radius; ++k) {
                int xx = std::clamp(x + k, 0, W - 1);
                acc += bright[y * W + xx] * kernel[k + radius];
            }
            tmp[y * W + x] = acc;
        }
    }
    // Vertical pass + add back
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RGB acc = {0.0, 0.0, 0.0};
            for (int k = -radius; k <= radius; ++k) {
                int yy = std::clamp(y + k, 0, H - 1);
                acc += tmp[yy * W + x] * kernel[k + radius];
            }
            hdr[y * W + x] += acc * strength;
        }
    }
}

// ACES Filmic tone mapping + sRGB gamma encoding
inline double aces_filmic(double x) {
    const double a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

inline uint8_t to_srgb8(double v) {
    double c = aces_filmic(std::max(0.0, v));
    c = std::pow(c, 1.0 / 2.2);
    return static_cast<uint8_t>(std::clamp(c * 255.0 + 0.5, 0.0, 255.0));
}

struct Image8 {
    int width;
    int height;
    std::vector<uint8_t> data; // RGB24

    Image8(int w, int h) : width(w), height(h), data(w * h * 3, 0) {}

    void set_pixel(int x, int y, uint8_t r, uint8_t g, uint8_t b, double alpha = 1.0) {
        if (x < 0 || x >= width || y < 0 || y >= height) return;
        size_t idx = (static_cast<size_t>(y) * width + x) * 3;
        if (alpha >= 0.999) {
            data[idx] = r; data[idx + 1] = g; data[idx + 2] = b;
        } else {
            data[idx]     = static_cast<uint8_t>(data[idx]     * (1.0 - alpha) + r * alpha);
            data[idx + 1] = static_cast<uint8_t>(data[idx + 1] * (1.0 - alpha) + g * alpha);
            data[idx + 2] = static_cast<uint8_t>(data[idx + 2] * (1.0 - alpha) + b * alpha);
        }
    }

    void draw_line(double x0, double y0, double x1, double y1, uint8_t r, uint8_t g, uint8_t b, double alpha = 1.0, int thickness = 1) {
        double dx = x1 - x0, dy = y1 - y0;
        int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(dx, dy) * 1.5)));
        for (int i = 0; i <= steps; ++i) {
            double t = double(i) / steps;
            int px = static_cast<int>(std::round(x0 + dx * t));
            int py = static_cast<int>(std::round(y0 + dy * t));
            for (int oy = -thickness / 2; oy <= thickness / 2; ++oy) {
                for (int ox = -thickness / 2; ox <= thickness / 2; ++ox) {
                    set_pixel(px + ox, py + oy, r, g, b, alpha);
                }
            }
        }
    }

    void fill_rect(int x0, int y0, int w, int h, uint8_t r, uint8_t g, uint8_t b, double alpha = 1.0) {
        for (int y = y0; y < y0 + h; ++y)
            for (int x = x0; x < x0 + w; ++x)
                set_pixel(x, y, r, g, b, alpha);
    }

    bool write_ppm(const std::string& filename) const {
        std::ofstream f(filename, std::ios::binary);
        if (!f) return false;
        f << "P6\n" << width << " " << height << "\n255\n";
        f.write(reinterpret_cast<const char*>(data.data()), data.size());
        return static_cast<bool>(f);
    }
};

// Minimal crisp 5x7 bitmap font for scientific annotations on comparison panels
const uint8_t* glyph_5x7(char c) {
    static const uint8_t EMPTY[7] = {0,0,0,0,0,0,0};
    switch (c) {
        case '0': { static const uint8_t g[7]={0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}; return g; }
        case '1': { static const uint8_t g[7]={0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}; return g; }
        case '2': { static const uint8_t g[7]={0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}; return g; }
        case '3': { static const uint8_t g[7]={0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}; return g; }
        case '4': { static const uint8_t g[7]={0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}; return g; }
        case '5': { static const uint8_t g[7]={0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}; return g; }
        case '6': { static const uint8_t g[7]={0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}; return g; }
        case '7': { static const uint8_t g[7]={0x1F,0x01,0x02,0x04,0x08,0x08,0x08}; return g; }
        case '8': { static const uint8_t g[7]={0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}; return g; }
        case '9': { static const uint8_t g[7]={0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}; return g; }
        case 'A': { static const uint8_t g[7]={0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}; return g; }
        case 'B': { static const uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}; return g; }
        case 'C': { static const uint8_t g[7]={0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}; return g; }
        case 'D': { static const uint8_t g[7]={0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}; return g; }
        case 'E': { static const uint8_t g[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}; return g; }
        case 'F': { static const uint8_t g[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}; return g; }
        case 'G': { static const uint8_t g[7]={0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}; return g; }
        case 'H': { static const uint8_t g[7]={0x11,0x11,0x11,0x1F,0x11,0x11,0x11}; return g; }
        case 'I': { static const uint8_t g[7]={0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}; return g; }
        case 'K': { static const uint8_t g[7]={0x11,0x12,0x14,0x18,0x14,0x12,0x11}; return g; }
        case 'L': { static const uint8_t g[7]={0x10,0x10,0x10,0x10,0x10,0x10,0x1F}; return g; }
        case 'M': { static const uint8_t g[7]={0x11,0x1B,0x15,0x15,0x11,0x11,0x11}; return g; }
        case 'N': { static const uint8_t g[7]={0x11,0x19,0x15,0x13,0x11,0x11,0x11}; return g; }
        case 'O': { static const uint8_t g[7]={0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}; return g; }
        case 'P': { static const uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}; return g; }
        case 'R': { static const uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}; return g; }
        case 'S': { static const uint8_t g[7]={0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}; return g; }
        case 'T': { static const uint8_t g[7]={0x1F,0x04,0x04,0x04,0x04,0x04,0x04}; return g; }
        case 'U': { static const uint8_t g[7]={0x11,0x11,0x11,0x11,0x11,0x11,0x0E}; return g; }
        case 'V': { static const uint8_t g[7]={0x11,0x11,0x11,0x11,0x11,0x0A,0x04}; return g; }
        case 'W': { static const uint8_t g[7]={0x11,0x11,0x11,0x15,0x15,0x1B,0x11}; return g; }
        case 'X': { static const uint8_t g[7]={0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}; return g; }
        case 'Y': { static const uint8_t g[7]={0x11,0x11,0x0A,0x04,0x04,0x04,0x04}; return g; }
        case 'Z': { static const uint8_t g[7]={0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}; return g; }
        case 'a': { static const uint8_t g[7]={0x00,0x00,0x0E,0x01,0x0F,0x11,0x0F}; return g; }
        case 'b': { static const uint8_t g[7]={0x10,0x10,0x1E,0x11,0x11,0x11,0x1E}; return g; }
        case 'c': { static const uint8_t g[7]={0x00,0x00,0x0E,0x10,0x10,0x11,0x0E}; return g; }
        case 'd': { static const uint8_t g[7]={0x01,0x01,0x0F,0x11,0x11,0x11,0x0F}; return g; }
        case 'e': { static const uint8_t g[7]={0x00,0x00,0x0E,0x11,0x1F,0x10,0x0E}; return g; }
        case 'f': { static const uint8_t g[7]={0x06,0x08,0x1E,0x08,0x08,0x08,0x08}; return g; }
        case 'g': { static const uint8_t g[7]={0x00,0x00,0x0F,0x11,0x0F,0x01,0x0E}; return g; }
        case 'h': { static const uint8_t g[7]={0x10,0x10,0x1E,0x11,0x11,0x11,0x11}; return g; }
        case 'i': { static const uint8_t g[7]={0x04,0x00,0x0C,0x04,0x04,0x04,0x0E}; return g; }
        case 'k': { static const uint8_t g[7]={0x10,0x10,0x12,0x14,0x18,0x14,0x12}; return g; }
        case 'l': { static const uint8_t g[7]={0x0C,0x04,0x04,0x04,0x04,0x04,0x0E}; return g; }
        case 'm': { static const uint8_t g[7]={0x00,0x00,0x1A,0x15,0x15,0x15,0x15}; return g; }
        case 'n': { static const uint8_t g[7]={0x00,0x00,0x1E,0x11,0x11,0x11,0x11}; return g; }
        case 'o': { static const uint8_t g[7]={0x00,0x00,0x0E,0x11,0x11,0x11,0x0E}; return g; }
        case 'p': { static const uint8_t g[7]={0x00,0x00,0x1E,0x11,0x1E,0x10,0x10}; return g; }
        case 'r': { static const uint8_t g[7]={0x00,0x00,0x16,0x19,0x10,0x10,0x10}; return g; }
        case 's': { static const uint8_t g[7]={0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E}; return g; }
        case 't': { static const uint8_t g[7]={0x08,0x08,0x1E,0x08,0x08,0x09,0x06}; return g; }
        case 'u': { static const uint8_t g[7]={0x00,0x00,0x11,0x11,0x11,0x13,0x0D}; return g; }
        case 'v': { static const uint8_t g[7]={0x00,0x00,0x11,0x11,0x11,0x0A,0x04}; return g; }
        case 'w': { static const uint8_t g[7]={0x00,0x00,0x11,0x11,0x15,0x15,0x0A}; return g; }
        case 'x': { static const uint8_t g[7]={0x00,0x00,0x11,0x0A,0x04,0x0A,0x11}; return g; }
        case 'y': { static const uint8_t g[7]={0x00,0x00,0x11,0x11,0x0F,0x01,0x0E}; return g; }
        case 'z': { static const uint8_t g[7]={0x00,0x00,0x1F,0x02,0x04,0x08,0x1F}; return g; }
        case '=': { static const uint8_t g[7]={0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}; return g; }
        case '.': { static const uint8_t g[7]={0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}; return g; }
        case ',': { static const uint8_t g[7]={0x00,0x00,0x00,0x00,0x00,0x04,0x08}; return g; }
        case '+': { static const uint8_t g[7]={0x00,0x04,0x04,0x1F,0x04,0x04,0x00}; return g; }
        case '-': { static const uint8_t g[7]={0x00,0x00,0x00,0x1F,0x00,0x00,0x00}; return g; }
        case '/': { static const uint8_t g[7]={0x01,0x02,0x02,0x04,0x08,0x08,0x10}; return g; }
        case '(': { static const uint8_t g[7]={0x02,0x04,0x08,0x08,0x08,0x04,0x02}; return g; }
        case ')': { static const uint8_t g[7]={0x08,0x04,0x02,0x02,0x02,0x04,0x08}; return g; }
        case '[': { static const uint8_t g[7]={0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}; return g; }
        case ']': { static const uint8_t g[7]={0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}; return g; }
        case ':': { static const uint8_t g[7]={0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}; return g; }
        case '_': { static const uint8_t g[7]={0x00,0x00,0x00,0x00,0x00,0x00,0x1F}; return g; }
        case '|': { static const uint8_t g[7]={0x04,0x04,0x04,0x04,0x04,0x04,0x04}; return g; }
        default: return EMPTY;
    }
}

void draw_text(Image8& img, int x, int y, const std::string& text,
               uint8_t r, uint8_t g, uint8_t b, int scale = 2) {
    int cx = x;
    for (char ch : text) {
        const uint8_t* rows = glyph_5x7(ch);
        for (int row = 0; row < 7; ++row) {
            for (int col = 0; col < 5; ++col) {
                if (rows[row] & (1u << (4 - col))) {
                    for (int sy = 0; sy < scale; ++sy)
                        for (int sx = 0; sx < scale; ++sx)
                            img.set_pixel(cx + col * scale + sx, y + row * scale + sy, r, g, b);
                }
            }
        }
        cx += 6 * scale;
    }
}

// Render high-res main relativistic image (960x540) -> kerr_a0998.ppm
void render_hero_image(const std::string& filename) {
    RenderConfig cfg;
    cfg.width = 960;
    cfg.height = 540;
    cfg.spin = 0.998;
    cfg.inclination_deg = 83.0;
    cfg.r_out = 18.0;
    cfg.fov_half_y = 9.2;
    cfg.center_alpha = 1.4;
    cfg.enable_doppler = true;
    cfg.enable_stars = true;
    cfg.supersample = 2;

    std::cout << "[Render 1/2] Tracing 960x540 (2x2 SSAA) Kerr a/M = 0.998, theta_0 = 83 deg...\n";
    auto t0 = std::chrono::steady_clock::now();
    auto hdr = render_hdr_scene(cfg);
    apply_bloom(hdr, cfg.width, cfg.height, 1.15, 0.25, 16);

    Image8 img(cfg.width, cfg.height);
    for (int y = 0; y < cfg.height; ++y) {
        for (int x = 0; x < cfg.width; ++x) {
            const RGB& c = hdr[y * cfg.width + x];
            img.set_pixel(x, y, to_srgb8(c.r), to_srgb8(c.g), to_srgb8(c.b));
        }
    }

    img.write_ppm(filename);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "    Saved " << filename << " in " << std::fixed << std::setprecision(2) << sec << " s\n\n";
}

// Render side-by-side Schwarzschild (a=0) vs Kerr (a=0.998) comparison panel
// with exact Bardeen analytical critical curve overlay -> spin_comparison.ppm
void render_spin_comparison(const std::string& filename) {
    const int panelW = 600;
    const int panelH = 500;
    const int headerH = 58;
    const int footerH = 42;
    const int gap = 4;
    const int totalW = panelW * 2 + gap;
    const int totalH = headerH + panelH + footerH;

    const double theta_deg = 85.0;
    const double theta_rad = theta_deg * DEG2RAD;
    const double half_y = 9.5;
    const double aspect = double(panelW) / double(panelH);
    const double half_x = half_y * aspect;

    std::cout << "[Render 2/2] Tracing side-by-side comparison (a=0.0 vs a=0.998, Bardeen overlay)...\n";
    auto t0 = std::chrono::steady_clock::now();

    RenderConfig cfgL;
    cfgL.width = panelW; cfgL.height = panelH;
    cfgL.spin = 0.0; cfgL.inclination_deg = theta_deg;
    cfgL.fov_half_y = half_y; cfgL.center_alpha = 0.0;
    cfgL.supersample = 2;

    RenderConfig cfgR = cfgL;
    cfgR.spin = 0.998;
    cfgR.center_alpha = 0.0; // keep origin centered at alpha = 0 so rightward frame-dragging shift is unmistakable!

    auto hdrL = render_hdr_scene(cfgL);
    auto hdrR = render_hdr_scene(cfgR);
    apply_bloom(hdrL, panelW, panelH, 1.25, 0.20, 12);
    apply_bloom(hdrR, panelW, panelH, 1.25, 0.20, 12);

    Image8 canvas(totalW, totalH);
    canvas.fill_rect(0, 0, totalW, totalH, 11, 14, 22);

    // Blit left and right panels
    for (int y = 0; y < panelH; ++y) {
        for (int x = 0; x < panelW; ++x) {
            const RGB& cL = hdrL[y * panelW + x];
            canvas.set_pixel(x, headerH + y, to_srgb8(cL.r), to_srgb8(cL.g), to_srgb8(cL.b));
            const RGB& cR = hdrR[y * panelW + x];
            canvas.set_pixel(panelW + gap + x, headerH + y, to_srgb8(cR.r), to_srgb8(cR.g), to_srgb8(cR.b));
        }
    }

    // Helper to overlay coordinate crosshairs + exact Bardeen critical curve on a panel
    auto draw_overlay = [&](int ox, int oy, double a) {
        auto to_px = [&](double alpha, double beta) -> std::pair<double, double> {
            double px = ox + ((alpha / half_x) * 0.5 + 0.5) * panelW;
            double py = oy + (0.5 - (beta / half_y) * 0.5) * panelH;
            return {px, py};
        };

        // Subtle coordinate axes alpha=0, beta=0
        auto [cx, cy] = to_px(0.0, 0.0);
        canvas.draw_line(ox, cy, ox + panelW - 1, cy, 120, 150, 190, 0.28, 1);
        canvas.draw_line(cx, oy, cx, oy + panelH - 1, 120, 150, 190, 0.35, 1);

        // Tick marks every 2M along alpha axis
        for (int m = -10; m <= 10; m += 2) {
            if (m == 0) continue;
            auto [tx, ty] = to_px(double(m), 0.0);
            if (tx > ox + 5 && tx < ox + panelW - 5) {
                canvas.draw_line(tx, cy - 4, tx, cy + 4, 150, 185, 220, 0.55, 1);
            }
        }

        // Exact Bardeen analytical critical curve (crisp dashed cyan curve)
        auto curve = compute_bardeen_curve(a, theta_rad, 600);
        for (size_t i = 0; i + 1 < curve.size(); ++i) {
            if ((i / 6) % 2 == 1) continue; // dashed pattern
            auto [x0, y0] = to_px(curve[i].first, curve[i].second);
            auto [x1, y1] = to_px(curve[i + 1].first, curve[i + 1].second);
            canvas.draw_line(x0, y0, x1, y1, 56, 238, 255, 0.92, 2);
        }

        // Mark analytical centroid on horizontal axis
        double amin = 1e9, amax = -1e9;
        for (const auto& pt : curve) {
            if (pt.first < amin) amin = pt.first;
            if (pt.first > amax) amax = pt.first;
        }
        double ac = 0.5 * (amin + amax);
        auto [xc, yc] = to_px(ac, 0.0);
        canvas.draw_line(xc - 5, yc - 5, xc + 5, yc + 5, 255, 210, 70, 0.95, 2);
        canvas.draw_line(xc - 5, yc + 5, xc + 5, yc - 5, 255, 210, 70, 0.95, 2);
    };

    draw_overlay(0, headerH, 0.0);
    draw_overlay(panelW + gap, headerH, 0.998);

    // Center divider (header + image panels only) and clean footer separator
    canvas.fill_rect(panelW, 0, gap, headerH + panelH, 45, 58, 82);
    canvas.fill_rect(0, headerH + panelH, totalW, 2, 45, 58, 82);

    // Header labels
    draw_text(canvas, 18, 12, "SCHWARZSCHILD  a/M = 0.000", 235, 242, 255, 2);
    draw_text(canvas, 18, 34, "Symmetric Shadow: b_c = 5.196 M  |  r_ISCO = 6.000 M", 150, 175, 210, 1);

    draw_text(canvas, panelW + gap + 18, 12, "EXTREME KERR   a/M = 0.998", 235, 242, 255, 2);
    draw_text(canvas, panelW + gap + 18, 34, "D-Shaped Shadow: alpha in [-2.12, +7.00] M  |  r_ISCO = 1.237 M", 150, 175, 210, 1);

    // Footer legend (cleanly spaced across 1204 px width)
    int fy = headerH + panelH + 18;
    canvas.draw_line(18, fy + 3, 52, fy + 3, 56, 238, 255, 0.95, 2);
    draw_text(canvas, 62, fy, "Bardeen Exact Critical Curve (theta_0 = 85 deg)", 185, 238, 250, 1);
    draw_text(canvas, 420, fy, "X  Shadow Centroid (Frame-Dragging Shift: +2.44 M at a=0.998)", 255, 215, 95, 1);
    draw_text(canvas, 920, fy, "Origin alpha=0 Centered in Both Panels", 155, 172, 200, 1);

    canvas.write_ppm(filename);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "    Saved " << filename << " in " << std::fixed << std::setprecision(2) << sec << " s\n\n";
}

} // namespace kerr

int main(int argc, char** argv) {
    bool verify_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0 || std::strcmp(argv[i], "--verify-only") == 0) {
            verify_only = true;
        }
    }

    auto rep = kerr::run_self_verification();
    if (!rep.all_passed) {
        std::cerr << "ERROR: Mathematical self-verification failed! Aborting render.\n";
        return 1;
    }

    if (verify_only) {
        return 0;
    }

    kerr::render_hero_image("kerr_a0998.ppm");
    kerr::render_spin_comparison("spin_comparison.ppm");
    std::cout << "Done! Convert PPM outputs to PNG with ffmpeg or ImageMagick.\n";
    return 0;
}
