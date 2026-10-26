#pragma once
#include <smtbx/ED/ed.h>
#include <smtbx/ED/hermitian_eigen.h>
#include <boost/shared_ptr.hpp>
namespace smtbx { namespace ED
{
  using namespace cctbx;

  /** @brief Dynamical diffraction: what the calculation is, before the code.

  An electron passing through a crystal is scattered many times over, so the
  intensity of a reflection is not proportional to |F(h)|^2 as it is for X-rays.
  The beams exchange amplitude with each other all the way through the crystal,
  and what leaves the far side is the solution of a coupled system rather than
  a single Fourier coefficient.

  Take the n beams thought to matter for one reflection -- the incident beam
  first, then the others -- and let psi(t) hold their complex amplitudes at
  depth t. To a good approximation they obey

      d psi / dt = i (pi / K) A psi

  with A the scattering matrix: off the diagonal A(i,j) is the Fourier
  coefficient of the crystal potential connecting beams i and j, which is the
  kinematic structure factor of h_i - h_j, and on the diagonal it carries how
  far beam i sits from its exact Bragg condition (its excitation error). A is
  Hermitian, which is the whole reason the arithmetic below is affordable.
  See utils::build_Ug_matrix and each subclass's build() for the two halves.

  A does not depend on t, so the system integrates in closed form:

      psi(t) = exp(i pi t A / K) psi(0),   psi(0) = (1, 0, ... 0)

  -- everything starts in the incident beam. So the amplitude of beam j is
  element (j,0) of a matrix exponential, and the measured intensity is its
  modulus squared. Diagonalising the Hermitian A once, A = U L U*, turns the
  exponential into a scalar one per eigenvalue:

      exp(i pi t A / K) = U diag(exp(i pi t L_k / K)) U*

  which is what every calc_amps* here does: one call to hermitian_eigen, then a
  weighted sum over eigenvectors. (It overwrites A with U, so `A` means the
  scattering matrix before that call and the eigenvectors after it.)

  Refinement needs the derivative of the intensity with respect to each refined
  parameter, and that is where it stops being a textbook exercise. Moving an
  atom changes every structure factor, hence every element of A, so what is
  needed is the derivative of a matrix exponential with respect to a matrix
  that does not commute with itself at different parameters -- for which
  d/dp exp(cA) = c exp(cA) A' is simply false. The right expression, the
  Frechet derivative in the eigenbasis (Daleckii-Krein; the code cites
  Bernoulli 9(5), 2003, 895-919), is

      d/dp exp(cA) = U [ G o (U* A' U) ] U*

  where A' = dA/dp, `o` is the elementwise product, and G is the matrix of
  divided differences of the scalar exponentials,

      G(i,j) = (exp(c L_i) - exp(c L_j)) / (L_i - L_j),   G(i,i) = c exp(c L_i)

  the diagonal being the limit of the off-diagonal as the eigenvalues meet.
  Every calc_amps_ext* below builds that G. A' for each parameter is assembled
  by utils::build_D_matrices from the kinematic design matrix: element (i,j) of
  A' is d/dp of the structure factor of h_i - h_j, which the kinematic
  calculation has already worked out. Finally, intensity from amplitude:

      dI/dp = d|psi|^2/dp = 2 Re( conj(psi) dpsi/dp )

  which is the last line of each of those functions.
  */
  template <typename FloatType>
  class a_dyn_calculator {
  public:
    ED_UTIL_TYPEDEFS;

    // mat_Ug will be affected if build is called!
    a_dyn_calculator(const af::shared<miller::index<> >& indices,
      const cmat_t& mat_Ug,
      const cart_t& K,
      const mat3_t& RMf,
      const cart_t& N,
      FloatType thickness)
      : indices(indices),
      A(mat_Ug), K(K), RMf(RMf), N(N),
      thickness(thickness), absorption(0)
    {}

    a_dyn_calculator(const af::shared<miller::index<> >& indices,
      const cart_t& K,
      const cart_t& N,
      FloatType thickness)
      : indices(indices),
      K(K), N(N),
      thickness(thickness), absorption(0)
    {}

    virtual ~a_dyn_calculator() {}

    // mat_Ug will be NOT be affected - deep copied
    a_dyn_calculator& reset(const cmat_t& m, const mat3_t& RMf) {
      A = m.deep_copy();
      this->RMf = RMf;
      return build();
    }

    // mat_Ug will be NOT be affected - deep copied
    a_dyn_calculator& reset(const af::shared<miller::index<> > &indices_,
      const cmat_t& m, const mat3_t& RMf)
    {
      A = m.deep_copy();
      indices = indices_;
      this->RMf = RMf;
      return build();
    }

    virtual af::shared<complex_t> calc_amps(size_t num,
      bool include_incident=false) = 0;
    // 0 is for the incident beam
    virtual complex_t calc_amps_1(size_t idx) = 0;

    virtual af::shared<complex_t> calc_amps_ext(
      af::shared<cmat_t> const& Ds_kin,
      bool grad_thickness,
      mat_t& D_dyn,
      size_t num) = 0;

    //D_dyn has one row as output, 0 is the incident beam
    virtual complex_t calc_amps_ext_1(
      const af::shared<cmat_t>& Ds_kin,
      bool grad_thickness,
      mat_t& D_dyn,
      size_t idx) = 0;


    // recomputes the Eigen matrix
    virtual a_dyn_calculator& build() = 0;
    const cart_t K, N;
    const cmat_t& get_matrix() const {
      return A;
    }
  protected:
    /** @brief Working storage the per-orientation calls reuse.

    A calculator is built once per reflection and then asked for an amplitude
    at each of some twenty orientations, so anything held here is allocated
    once instead of twenty times -- and the arrays are small enough that the
    allocation was a real part of the call.

    Mutable because the calls which use it are conceptually const in what they
    compute; nothing here carries meaning between calls.
    */
    struct work_t {
      hermitian_eigen_scratch<FloatType> eigen;
      std::vector<FloatType> ev, ev_im;
      cmat_t A_cjt, G, W, T, M, B;
      std::vector<complex_t> exps, im, im_dt, w;
      std::vector<FloatType> m_dot;

      void size_for(std::size_t n) {
        if (ev.size() < n) {
          ev.resize(n);
          ev_im.resize(n);
          exps.resize(n);
          im.resize(n);
          im_dt.resize(n);
          w.resize(n);
        }
        if (static_cast<std::size_t>(A_cjt.accessor().n_columns()) != n) {
          A_cjt.resize(af::mat_grid(n, n));
          G.resize(af::mat_grid(n, n));
          W.resize(af::mat_grid(n, n));
          T.resize(af::mat_grid(n, n));
          M.resize(af::mat_grid(n, n));
          B.resize(af::mat_grid(n, n));
        }
        if (m_dot.size() < 2*n*n) {
          m_dot.resize(2*n*n);
        }
      }
    };
    mutable work_t work;

    /** @brief The eigensystem of A, which every calc_amps* starts from.

    On exit A holds the right eigenvectors in its columns, work.ev and
    work.ev_im the real and imaginary parts of the eigenvalues and, with
    full_inv or exact absorption, work.A_cjt the inverse of the eigenvector
    matrix. Without absorption A is Hermitian, its eigenvectors orthonormal and
    that inverse just A^H.

    Absorption (smtbx.ED.absorption; Colmey, Doherty, Malik & Midgley, Acta
    Cryst. (2026). A82, doi:10.1107/S2053273326009459) makes the potential
    U + iU', so A becomes H + iB with H and B Hermitian, B coming from U' --
    and A is not Hermitian:
      1 - first order in B: the eigenvectors of H and eigenvalues
          l_k + i c_k^H B c_k, as Bloch-wave codes have long done (Hirsch et
          al., Electron Microscopy of Thin Crystals). The eigenvectors stay
          orthonormal, at the cost of two more products per call. They rotate
          with H, so G takes the real gaps l_i - l_j, and c_k^H B c_k moves
          with them (build_m_dot, add_dq).
      2 - exact: the eigensystem of H + iB itself (zgeev) and a true inverse
          (zgetrf/zgetri), A being no longer normal. Daleckii-Krein holds for
          any diagonalisable matrix, so dI/dp is exact.
    Both leave dU'/dp out: U' is held fixed while the derivatives are taken.
    */
    void decompose(size_t n, bool full_inv) {
      work.size_for(n);
      FloatType *ev = &work.ev[0], *ev_im = &work.ev_im[0];
      cmat_t &A_cjt = work.A_cjt;
      if (absorption == 2) {
#if defined(USE_FAST_LINALG)
        SMTBX_ASSERT(fast_linalg::is_initialised());
        const lapack_int ln = static_cast<lapack_int>(n);
        /* geev overwrites its input, so it works on a copy in T. The row-major
           LAPACKE checks ldvl >= n even with no left vectors wanted. */
        std::copy(A.begin(), A.end(), work.T.begin());
        lapack_int info = fast_linalg::geev(fast_linalg::LAPACK_ROW_MAJOR,
          'N', 'V', ln, work.T.begin(), ln, &work.w[0], 0, ln,
          work.W.begin(), ln);
        SMTBX_ASSERT(!info)(info);
        std::copy(work.W.begin(), work.W.end(), A.begin());
        std::copy(work.W.begin(), work.W.end(), A_cjt.begin());
        std::vector<lapack_int> ipiv(n);
        info = fast_linalg::getrf(fast_linalg::LAPACK_ROW_MAJOR, ln, ln,
          A_cjt.begin(), ln, &ipiv[0]);
        SMTBX_ASSERT(!info)(info);
        info = fast_linalg::getri(fast_linalg::LAPACK_ROW_MAJOR, ln,
          A_cjt.begin(), ln, &ipiv[0]);
        SMTBX_ASSERT(!info)(info);
        for (size_t k = 0; k < n; k++) {
          ev[k] = work.w[k].real();
          ev_im[k] = work.w[k].imag();
        }
#else
        SMTBX_ERROR("Exact absorption needs fast_linalg");
#endif
        return;
      }
      cmat_t &B = work.B;
      if (absorption == 1) {
        // H = (A + A^H)/2 stays in A, B = (A - A^H)/2i
        for (size_t i = 0; i < n; i++) {
          B(i, i) = A(i, i).imag();
          A(i, i) = A(i, i).real();
          for (size_t j = i + 1; j < n; j++) {
            const complex_t u = A(i, j), l = std::conj(A(j, i));
            A(i, j) = (u + l)/FloatType(2);
            A(j, i) = std::conj(A(i, j));
            B(i, j) = complex_t(0, -0.5)*(u - l);
            B(j, i) = std::conj(B(i, j));
          }
        }
      }
      // heev replaces A with column-wise eigenvectors
      hermitian_eigen(A.begin(), n, ev, work.eigen);
      if (absorption == 1) {
        /* c_k^H B c_k, real for a Hermitian B, from T = B C; with full_inv all
           of C^H B C replaces B, the derivatives needing it (build_m_dot) */
        cmat_t &T = work.T;
        for (size_t i = 0; i < n; i++) {
          for (size_t k = 0; k < n; k++) {
            complex_t s(0, 0);
            for (size_t j = 0; j < n; j++) {
              s += B(i, j)*A(j, k);
            }
            T(i, k) = s;
          }
        }
        for (size_t k = 0; k < n; k++) {
          for (size_t l = (full_inv ? 0 : k); l < (full_inv ? n : k + 1); l++) {
            complex_t s(0, 0);
            for (size_t i = 0; i < n; i++) {
              s += std::conj(A(i, k))*T(i, l);
            }
            B(k, l) = s;
          }
          ev_im[k] = B(k, k).real();
        }
      }
      if (full_inv) {
        for (size_t i = 0; i < n; i++) {
          A_cjt(i, i) = std::conj(A(i, i));
          for (size_t j = i + 1; j < n; j++) {
            A_cjt(i, j) = std::conj(A(j, i));
            A_cjt(j, i) = std::conj(A(i, j));
          }
        }
      }
    }

    complex_t eig(size_t i) const {
      return complex_t(work.ev[i], work.ev_im[i]);
    }

    /// exp(l_i exp_k) for eigenvalue i, complex with absorption
    complex_t eig_exp(size_t i, const complex_t& exp_k) const {
      return absorption == 0 ? std::exp(work.ev[i]*exp_k)
        : std::exp(eig(i)*exp_k);
    }

    /// element (i, 0) of the inverse of the eigenvectors, after decompose
    complex_t inv0(size_t i) const {
      return absorption == 2 ? work.A_cjt(i, 0) : std::conj(A(0, i));
    }

    /** The exponentials, the incident column of the inverse weighted by them
        (and by their thickness derivative) and the divided differences G, from
        what decompose(n, true) left: the part of an extended call that is the
        same in every formulation but for exp_k. */
    void prepare_exps(size_t n, const complex_t& exp_k, const complex_t& k_dt,
      bool grad_thickness)
    {
      const FloatType *ev = &work.ev[0];
      const cmat_t &A_cjt = work.A_cjt;
      cmat_t &G = work.G;
      complex_t *exps = &work.exps[0], *im = &work.im[0],
        *im_dt = &work.im_dt[0];
      for (size_t i = 0; i < n; i++) {
        exps[i] = eig_exp(i, exp_k);
        // diagonal by first row of A*
        im[i] = exps[i] * A_cjt(i, 0);
        if (grad_thickness) {
          // diagonal_dt by first row of A* (dI/dThickness)
          im_dt[i] = absorption == 0 ? exps[i] * ev[i] * k_dt * A_cjt(i, 0)
            : exps[i] * eig(i) * k_dt * A_cjt(i, 0);
        }
      }
      // !need only num rows!
      for (size_t i = 0; i < n; i++) {
        G(i, i) = exps[i] * exp_k;
        for (size_t j = i + 1; j < n; j++) {
          // first order: the eigenvectors are H's, rotating with its real gaps
          G(i, j) = absorption != 2 ? (exps[i] - exps[j]) / (ev[i] - ev[j])
            : (exps[i] - exps[j]) / (eig(i) - eig(j));
          G(j, i) = G(i, j);
        }
      }
    }

    /** First-order absorption: q_k = c_k^H B c_k follows the eigenvectors of
        H, dq_k = 2 Re sum_l Bt(k,l) V(l,k)/(l_k - l_l) with Bt = C^H B C and
        V = C^H D C, and enters the amplitude as i dq_k beside dl_k = V(k,k) on
        the diagonal of G o V: df(k) += G(k,k) i dq_k A*(k,0). For one D, the
        form calc_amps_ext uses; build_m_dot folds the same into W. */
    void add_dq(const cmat_t& V, af::shared<complex_t>& df) const {
      if (absorption != 1) {
        return;
      }
      const cmat_t &Bt = work.B, &G = work.G, &A_cjt = work.A_cjt;
      const FloatType *ev = &work.ev[0];
      const size_t n = V.accessor().n_columns();
      for (size_t k = 0; k < n; k++) {
        complex_t s(0, 0);
        for (size_t l = 0; l < n; l++) {
          if (l != k) {
            s += Bt(k, l)*V(l, k)/(ev[k] - ev[l]);
          }
        }
        df[k] += G(k, k)*complex_t(0, 2*s.real())*A_cjt(k, 0);
      }
    }

    /** @brief One output beam's row of dI/dp, for every refined parameter.

    The derivative of the intensity of beam @p idx with respect to parameter p
    is, writing V_p for A* D_p A and G for the divided differences of the
    eigenvalue exponentials,

      dp = sum_ij  A(idx,i) G(i,j) A*(j,0) V_p(i,j)  =  sum_ij W(i,j) V_p(i,j)

    Every factor of W is a property of the eigendecomposition, not of the
    parameter. Substituting V_p and gathering the sums the other way round,

      dp = sum_ab D_p(a,b) sum_ij A*(i,a) W(i,j) A(b,j)
         = sum_ab D_p(a,b) M(a,b),   M = A*^T . W . A^T

    with A* the inverse of the eigenvectors: A^H, conj(A) transposed, unless
    the absorption is exact (decompose).

    and M does not depend on the parameter either. So the two matrix products
    are done once here rather than once per parameter, and what is left per
    parameter is the elementwise sum against its own D -- turning 2*P*n^3 into
    2*n^3 + P*n^2, a factor of about 2n once there are more parameters than
    beams. It is the same finite sum in a different order, so the answer moves
    only by round-off.

    @param scale multiplies the amplitude of the output beam; folded into W so
      it costs nothing. Pass 1 where the formulation has no such factor.
    @param rv the already-scaled complex amplitude, for dI = 2 Re(conj(F) dF).
    */
    /** @brief M, folded and laid out for a real dot product.

    Everything in the derivative that does not depend on the parameter, which
    is everything except D itself. Shared by the two contractions below, so
    that there is one statement of the algebra whichever way D is supplied.
    Leaves the result in work.m_dot as 2n^2 reals.
    */
    void build_m_dot(
      const cmat_t &A, const cmat_t &A_cjt, const cmat_t &G,
      size_t idx, complex_t scale, complex_t const &rv)
    {
      const size_t n = A.accessor().n_columns();
      work.size_for(n);
      cmat_t &W = work.W, &T = work.T, &M = work.M;
      /* The intensity, not the amplitude, is what is wanted, and
         dI/dp = 2 Re(conj(F) dF/dp) keeps only the real part of the
         contraction. Folding 2 conj(F) into the scale here -- M being linear in
         it -- means the imaginary part is never formed at all, rather than
         computed per parameter and discarded. */
      const complex_t fold = scale*complex_t(2*rv.real(), -2*rv.imag());
      // G scaled by the output row of A and by A* first column: everything the
      // old per-parameter Hadamard product applied to V, gathered up before V
      // exists.
      for (size_t i = 0; i < n; i++) {
        const complex_t a_i = A(idx, i)*fold;
        for (size_t j = 0; j < n; j++) {
          W(i, j) = a_i*G(i, j)*A_cjt(j, 0);
        }
      }
      /* First-order absorption (add_dq): the i dq_k term adds
         sum_k Re(i W(k,k)) dq_k, linear in V like the rest, so it goes into W:
         W(l,k) += -2 Im W(k,k) Bt(k,l)/(l_k - l_l). The diagonal is not
         touched, so every W(k,k) read is still the plain one. */
      if (absorption == 1) {
        const cmat_t &Bt = work.B;
        const FloatType *ev = &work.ev[0];
        for (size_t k = 0; k < n; k++) {
          const FloatType w_k = -2*W(k, k).imag();
          for (size_t l = 0; l < n; l++) {
            if (l != k) {
              W(l, k) += w_k*Bt(k, l)/(ev[k] - ev[l]);
            }
          }
        }
      }
      /* M = conj(A) . W . A^T, the two products that used to be A* D_p A once
         per parameter. Done once, with no D in them at all.

         Written out rather than handed to matrix_multiply so that neither the
         transpose of A nor its elementwise conjugate is ever materialised and
         neither product allocates its result -- both are read straight out of
         A, indexed the other way round. The second product runs i outermost so
         that its innermost index walks a row of T and a row of M rather than a
         column of each. */
      for (size_t i = 0; i < n; i++) {
        for (size_t b = 0; b < n; b++) {
          complex_t s(0, 0);
          for (size_t j = 0; j < n; j++) {
            s += W(i, j)*A(b, j);           // A^T(j,b)
          }
          T(i, b) = s;
        }
      }
      std::fill(M.begin(), M.end(), complex_t(0, 0));
      for (size_t a = 0; a < n; a++) {
        for (size_t i = 0; i < n; i++) {
          const complex_t c = A_cjt(i, a);
          for (size_t b = 0; b < n; b++) {
            M(a, b) += c*T(i, b);
          }
        }
      }
      /* Re(sum_k M_k D_k) = sum_k (Re M_k Re D_k - Im M_k Im D_k), so negating
         the imaginary parts of M once turns the whole contraction into a plain
         real dot product over the interleaved storage -- half the multiplies of
         the complex form, and a shape the compiler can vectorise. std::complex
         is required to have exactly this layout, which is what makes the cast
         legitimate. */
      std::vector<FloatType> &m_dot = work.m_dot;
      {
        const FloatType *m = reinterpret_cast<const FloatType *>(M.begin());
        for (size_t k = 0; k < n*n; k++) {
          m_dot[2*k] = m[2*k];
          m_dot[2*k + 1] = -m[2*k + 1];
        }
      }
    }

    /// dI/dp for every parameter, from the assembled dA/dp of each
    void accumulate_grad_row(
      const cmat_t &A, const cmat_t &A_cjt, const cmat_t &G,
      size_t idx, complex_t scale,
      af::shared<cmat_t> const &Ds_kin,
      complex_t const &rv,
      mat_t &D_dyn)
    {
      const size_t n = A.accessor().n_columns();
      build_m_dot(A, A_cjt, G, idx, scale, rv);
      const std::vector<FloatType> &m_dot = work.m_dot;
      const size_t len = 2*n*n;
      for (size_t pi = 0; pi < Ds_kin.size(); pi++) {
        const FloatType *d =
          reinterpret_cast<const FloatType *>(Ds_kin[pi].begin());
        FloatType dp = 0;
        for (size_t k = 0; k < len; k++) {
          dp += m_dot[k]*d[k];
        }
        // copy result to output (dI/dp -> |CI|^2)
        D_dyn(0, pi) = dp;
      }
    }


    af::shared<miller::index<> > indices;
    cmat_t A;
    mat3_t RMf;
    FloatType thickness;
  public:
    /// 0 none, 1 first order, 2 exact; set by dyn_calculator_factory
    int absorption;
  };


  enum {
    DYN_CALCULATOR_DEFAULT = DYN_MATRIX_DEFAULT,
    DYN_CALCULATOR_2013 = DYN_MATRIX_2013,
    DYN_CALCULATOR_2015 = DYN_MATRIX_2015
  };

  template <typename FloatType>
  class dyn_calculator_factory {
  public:
    ED_UTIL_TYPEDEFS;
    // absorption: 0 none, 1 first order, 2 exact (a_dyn_calculator::decompose)
    dyn_calculator_factory(int type, int absorption = 0);

    boost::shared_ptr<a_dyn_calculator<FloatType> > make(
      const af::shared<miller::index<> >& indices,
      const cmat_t& mat_Ug,
      const cart_t& K,
      const mat3_t& RMf,
      const cart_t& N,
      FloatType thickness) const;

    boost::shared_ptr<a_dyn_calculator<FloatType> > make(
      const af::shared<miller::index<> >& indices,
      const cart_t& K, const cart_t& N,
      FloatType thickness) const;
    int get_absorption() const { return absorption; }
  private:
    int type, absorption;
  };

}}
