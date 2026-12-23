#ifndef SMTBX_STRUCTURE_FACTORS_DIRECT_ATOM_BATCH_H
#define SMTBX_STRUCTURE_FACTORS_DIRECT_ATOM_BATCH_H

#if defined(_M_X64) || defined(__x86_64__)
  #define SMTBX_ATOM_BATCH_HAS_AVX2_KERNEL
#endif

/* Plain data and one function, and no other header: atom_batch_avx2.cpp is
   compiled for AVX2, and any inline function or template it shared with the
   other sources could be the copy the linker keeps for all of them, which
   would then not run on a processor without AVX2.
 */
namespace smtbx { namespace structure_factors { namespace direct {

  /// What the atoms have in common: the reflection h
  struct atom_batch_reflection
  {
    /// One symmetry operation (R|t), centring and inversion left out
    struct symmetry_op {
      double hr[3], ht;
      /// -2 pi^2 (hR)(hR): the Debye-Waller exponent is their product with u*
      double u_star[6];
    };
    symmetry_op ops[24];
    int n_ops;

    /// The isotropic Debye-Waller exponent is this times u_iso
    double u_iso;

    /// Whether to add conj(S) exp(i 2pi h.t_inv), given here, to the sum S
    bool is_centric;
    double f_h_inv_t[2];
  };

  /// Some atoms, and what they contribute to Fc(h) and its gradients
  /** Complex numbers are kept as [real, imaginary]. */
  struct atom_batch
  {
    enum { capacity = 16 };

    double site[3][capacity], u_star[6][capacity], u_iso[capacity];
    double occupancy[capacity];
    /// form factor * special position weight * order of the centring group
    double form_factor[2][capacity];

    /// Sum of the contributions
    double f_calc[2];
    /// The contributions before they are multiplied by the occupancy
    double grad_occ[2][capacity];
    double grad_site[3][2][capacity], grad_u_star[6][2][capacity];
  };

  /// Compute the results of the first n atoms of the batch
  /** n is a multiple of 4. The u_star are not looked at unless aniso.

      Returns false if a Debye-Waller exponent is above the limit of
      cctbx::adptbx::debye_waller_factor_exp or an argument is not a sensible
      number. The results are then void, and the caller has the scalar code do
      the reflection, which throws where it always did.
   */
  typedef bool (*atom_batch_kernel)(atom_batch_reflection const &h,
                                    atom_batch &atoms, int n,
                                    bool aniso, bool compute_grad);

#ifdef SMTBX_ATOM_BATCH_HAS_AVX2_KERNEL
  /// Needs a processor with AVX2 and FMA
  bool atom_batch_avx2(atom_batch_reflection const &h,
                       atom_batch &atoms, int n,
                       bool aniso, bool compute_grad);
#endif

}}} // smtbx::structure_factors::direct

#endif // GUARD
