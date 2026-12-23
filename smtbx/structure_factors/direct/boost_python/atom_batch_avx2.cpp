/* The only file compiled for AVX2 and FMA, c.f. SConscript, and without the
   relaxed floating point of the others, which may undo the argument reductions
   below. Do not include cctbx, boost or C++ library headers here: see
   atom_batch.h for the reason.
 */
#include <smtbx/structure_factors/direct/atom_batch.h>

#ifdef SMTBX_ATOM_BATCH_HAS_AVX2_KERNEL

#include <immintrin.h>

namespace smtbx { namespace structure_factors { namespace direct {

namespace {

  typedef __m256d vec;

  inline vec all(double x) { return _mm256_set1_pd(x); }
  inline vec load(double const *p) { return _mm256_loadu_pd(p); }
  inline void store(double *p, vec x) { _mm256_storeu_pd(p, x); }
  inline vec add(vec a, vec b) { return _mm256_add_pd(a, b); }
  inline vec sub(vec a, vec b) { return _mm256_sub_pd(a, b); }
  inline vec mul(vec a, vec b) { return _mm256_mul_pd(a, b); }
  /// a b + c
  inline vec fma(vec a, vec b, vec c) { return _mm256_fmadd_pd(a, b, c); }
  /// c - a b
  inline vec fnma(vec a, vec b, vec c) { return _mm256_fnmadd_pd(a, b, c); }
  inline vec nearest(vec x) {
    return _mm256_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
  /// The bits set where x <= limit does not hold, a NaN included
  inline vec beyond(vec x, double limit) {
    return _mm256_cmp_pd(x, all(limit), _CMP_NLE_UQ);
  }

  /// exp(x) for x <= 50
  /** exp(x) = 2^n exp(r), |r| <= ln(2)/2, where the Taylor series to r^13 is
      off by 4e-18. Zero below -708, where the result would be denormal.
   */
  inline vec exp(vec x)
  {
    vec const n = nearest(mul(x, all(1.4426950408889634)));
    vec r = fnma(n, all(6.93147180369123816490e-01), x);
    r = fnma(n, all(1.90821492927058770002e-10), r);
    vec p = all(1./6227020800.);
    p = fma(p, r, all(1./479001600.));
    p = fma(p, r, all(1./39916800.));
    p = fma(p, r, all(1./3628800.));
    p = fma(p, r, all(1./362880.));
    p = fma(p, r, all(1./40320.));
    p = fma(p, r, all(1./5040.));
    p = fma(p, r, all(1./720.));
    p = fma(p, r, all(1./120.));
    p = fma(p, r, all(1./24.));
    p = fma(p, r, all(1./6.));
    p = fma(p, r, all(0.5));
    p = fma(p, r, all(1.));
    p = fma(p, r, all(1.));
    __m256i const e = _mm256_slli_epi64(
      _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n)), 52);
    vec const y = _mm256_castsi256_pd(
      _mm256_add_epi64(_mm256_castpd_si256(p), e));
    return _mm256_and_pd(y, _mm256_cmp_pd(x, all(-708.), _CMP_GE_OQ));
  }

  /// sin and cos of 2 pi x, for |x| < 2^28
  /** x - n/4 is exact, so nothing is lost for a large x. The polynomials are
      those of fdlibm (k_sin.c, k_cos.c) for |r| <= pi/4.
   */
  inline void sin_cos_2_pi(vec x, vec &s, vec &c)
  {
    vec const n = nearest(mul(x, all(4.)));
    vec const r = mul(fnma(n, all(0.25), x), all(6.283185307179586476925));
    vec const z = mul(r, r);
    vec p = all(1.58969099521155010221e-10);
    p = fma(p, z, all(-2.50507602534068634195e-08));
    p = fma(p, z, all(2.75573137070700676789e-06));
    p = fma(p, z, all(-1.98412698298579493134e-04));
    p = fma(p, z, all(8.33333333332248946124e-03));
    p = fma(p, z, all(-1.66666666666666324348e-01));
    vec const sin_r = fma(mul(p, z), r, r);
    vec q = all(-1.13596475577881948265e-11);
    q = fma(q, z, all(2.08757232129817482790e-09));
    q = fma(q, z, all(-2.75573143513906633035e-07));
    q = fma(q, z, all(2.48015872894767294178e-05));
    q = fma(q, z, all(-1.38888888888741095749e-03));
    q = fma(q, z, all(4.16666666666666019037e-02));
    vec const cos_r = fma(mul(q, z), z, fnma(all(0.5), z, all(1.)));

    // The quadrant n mod 4: sin and cos change places if odd, then the signs
    __m256i const k = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n));
    __m256i const two = _mm256_set1_epi64x(2);
    vec const odd = _mm256_castsi256_pd(_mm256_slli_epi64(k, 63));
    vec const sin_sign = _mm256_castsi256_pd(
      _mm256_slli_epi64(_mm256_and_si256(k, two), 62));
    vec const cos_sign = _mm256_castsi256_pd(
      _mm256_slli_epi64(_mm256_and_si256(
        _mm256_add_epi64(k, _mm256_set1_epi64x(1)), two), 62));
    s = _mm256_xor_pd(_mm256_blendv_pd(sin_r, cos_r, odd), sin_sign);
    c = _mm256_xor_pd(_mm256_blendv_pd(cos_r, sin_r, odd), cos_sign);
  }

  /// z += conj(z) w
  inline void add_conjugate_times(vec &re, vec &im, vec w_re, vec w_im)
  {
    vec const a = re, b = im;
    re = fma(b, w_im, fma(a, w_re, a));
    im = fma(a, w_im, fnma(b, w_re, b));
  }

  /** The formulae are those of in_generic_space_group, standard_xray.h. They
      are used for an origin centric space group too, where adding the
      conjugate leaves imaginary parts which are exactly zero.
   */
  template <bool aniso, bool compute_grad>
  bool sum_over_atoms(atom_batch_reflection const &h, atom_batch &a, int n)
  {
    double const two_pi = 6.283185307179586476925;
    vec const inv_re = all(h.f_h_inv_t[0]), inv_im = all(h.f_h_inv_t[1]);
    vec f_calc_re = all(0.), f_calc_im = all(0.), bad = all(0.);
    for (int i=0; i < n; i += 4) {
      vec const x = load(a.site[0] + i),
                y = load(a.site[1] + i),
                z = load(a.site[2] + i);
      vec u[6];
      if (aniso) for (int j=0; j<6; ++j) u[j] = load(a.u_star[j] + i);

      vec s_re = all(0.), s_im = all(0.);
      vec site_re[3], site_im[3], u_re[6], u_im[6];
      if (compute_grad) {
        for (int j=0; j<3; ++j) site_re[j] = site_im[j] = all(0.);
        for (int j=0; j<6; ++j) u_re[j] = u_im[j] = all(0.);
      }

      for (int k=0; k < h.n_ops; ++k) {
        atom_batch_reflection::symmetry_op const &g = h.ops[k];
        vec const hrx = fma(all(g.hr[0]), x,
                        fma(all(g.hr[1]), y,
                        fma(all(g.hr[2]), z, all(g.ht))));
        bad = _mm256_or_pd(bad, beyond(
          _mm256_andnot_pd(all(-0.), hrx), 268435456.));
        vec re, im;
        sin_cos_2_pi(hrx, im, re);
        if (aniso) {
          vec arg = mul(all(g.u_star[0]), u[0]);
          for (int j=1; j<6; ++j) arg = fma(all(g.u_star[j]), u[j], arg);
          bad = _mm256_or_pd(bad, beyond(arg, 50.));
          vec const dw = exp(arg);
          re = mul(re, dw);
          im = mul(im, dw);
        }
        s_re = add(s_re, re);
        s_im = add(s_im, im);
        if (compute_grad) {
          // the factor 2 pi is left for later
          for (int j=0; j<3; ++j) {
            site_re[j] = fnma(all(g.hr[j]), im, site_re[j]);
            site_im[j] = fma(all(g.hr[j]), re, site_im[j]);
          }
          if (aniso) for (int j=0; j<6; ++j) {
            u_re[j] = fma(all(g.u_star[j]), re, u_re[j]);
            u_im[j] = fma(all(g.u_star[j]), im, u_im[j]);
          }
        }
      }

      if (h.is_centric) {
        add_conjugate_times(s_re, s_im, inv_re, inv_im);
        if (compute_grad) {
          for (int j=0; j<3; ++j) {
            add_conjugate_times(site_re[j], site_im[j], inv_re, inv_im);
          }
          if (aniso) for (int j=0; j<6; ++j) {
            add_conjugate_times(u_re[j], u_im[j], inv_re, inv_im);
          }
        }
      }

      vec ff_re = load(a.form_factor[0] + i),
          ff_im = load(a.form_factor[1] + i);
      vec const u_iso = load(a.u_iso + i);
      // seldom any in a batch of anisotropic atoms
      if (_mm256_movemask_pd(_mm256_cmp_pd(u_iso, all(0.), _CMP_NEQ_UQ))) {
        vec const arg = mul(all(h.u_iso), u_iso);
        bad = _mm256_or_pd(bad, beyond(arg, 50.));
        vec const dw = exp(arg);
        ff_re = mul(ff_re, dw);
        ff_im = mul(ff_im, dw);
      }

      vec const occ = load(a.occupancy + i);
      vec const f_re = sub(mul(s_re, ff_re), mul(s_im, ff_im)),
                f_im = fma(s_re, ff_im, mul(s_im, ff_re));
      f_calc_re = fma(occ, f_re, f_calc_re);
      f_calc_im = fma(occ, f_im, f_calc_im);
      if (compute_grad) {
        store(a.grad_occ[0] + i, f_re);
        store(a.grad_occ[1] + i, f_im);
        ff_re = mul(ff_re, occ);
        ff_im = mul(ff_im, occ);
        if (aniso) for (int j=0; j<6; ++j) {
          store(a.grad_u_star[j][0] + i,
                sub(mul(u_re[j], ff_re), mul(u_im[j], ff_im)));
          store(a.grad_u_star[j][1] + i,
                fma(u_re[j], ff_im, mul(u_im[j], ff_re)));
        }
        ff_re = mul(ff_re, all(two_pi));
        ff_im = mul(ff_im, all(two_pi));
        for (int j=0; j<3; ++j) {
          store(a.grad_site[j][0] + i,
                sub(mul(site_re[j], ff_re), mul(site_im[j], ff_im)));
          store(a.grad_site[j][1] + i,
                fma(site_re[j], ff_im, mul(site_im[j], ff_re)));
        }
      }
    }
    double t[4];
    store(t, f_calc_re);
    a.f_calc[0] = t[0] + t[1] + t[2] + t[3];
    store(t, f_calc_im);
    a.f_calc[1] = t[0] + t[1] + t[2] + t[3];
    return _mm256_movemask_pd(bad) == 0;
  }

} // anonymous namespace

bool atom_batch_avx2(atom_batch_reflection const &h, atom_batch &atoms, int n,
                     bool aniso, bool compute_grad)
{
  if (aniso) {
    return compute_grad ? sum_over_atoms<true, true>(h, atoms, n)
                        : sum_over_atoms<true, false>(h, atoms, n);
  }
  return compute_grad ? sum_over_atoms<false, true>(h, atoms, n)
                      : sum_over_atoms<false, false>(h, atoms, n);
}

}}} // smtbx::structure_factors::direct

#endif
