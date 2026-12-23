#ifndef SCITBX_MATRIX_SYMMETRIC_RANK_1_UPDATE_H
#define SCITBX_MATRIX_SYMMETRIC_RANK_1_UPDATE_H

#include <scitbx/array_family/shared.h>
#include <scitbx/array_family/versa.h>
#include <scitbx/array_family/accessors/packed_matrix.h>
#include <scitbx/matrix/matrix_vector_operations.h>
#include <scitbx/matrix/vector_operations.h>
#include <scitbx/array_family/simple_io.h>
#include <fast_linalg/lapacke.h>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <vector>

namespace scitbx { namespace matrix {

  /** @brief Two ways to accumulate \f$\sum_i \alpha_i x_i x_i^T\f$.

  A least-squares normal matrix is \f$J^T W J\f$ with W diagonal, and that is
  the same thing as a sum of one rank-1 update per row of J:

      (J^T W J)_{jk} = sum_i w_i J_{ij} J_{ik}

  The two classes here are the two ways of taking that sum, and they compute
  the same matrix by different routes.

  The direct way, sum_of_symmetric_rank_1_updates, folds each row in as it
  arrives with a packed rank-1 update (BLAS 2, `spr`). It touches the whole
  n-by-n result once per row while reading only n numbers -- so it moves O(n^2)
  memory to do O(n^2) arithmetic, and is bound by the former.

  The other way uses the identity that for non-negative weights

      alpha x x^T = y y^T   where   y = sqrt(alpha) x

  so the whole sum is \f$A^T A\f$ for a matrix A whose rows are the scaled
  \f$y_i\f$. Buffer the rows and that becomes one `syrk` per block -- BLAS 3,
  which reads a block of rows and does O(n^2) arithmetic per row against it, so
  the result stays in cache across many rows and the arithmetic can actually
  saturate the machine. That is rank_n_update below, and the buffering, the
  chunking and the sqrt are all in service of this one identity.

  The requirement it comes with is visible in the sqrt: the weights must be
  non-negative. They are, being least-squares weights.

  The two do not agree bit for bit -- they sum in different orders -- which is
  why swapping between them changes low-order digits and nothing else.
  */

  /// Sum of symmetric rank-1 updates \f$\alpha_i x_i x_i^T\f$
  template <typename T>
  class sum_of_symmetric_rank_1_updates
  {
  private:
    af::versa<T, af::packed_u_accessor> a;
    /// filled on first use by open_row(), and only if that is ever called
    af::shared<T> row_scratch;

  public:
    /// Initialise the sum to a zero matrix of size n
    /** The second argument is the row buffer size the other accumulator takes.
        This one keeps no buffer, so it is accepted and ignored, and the two
        remain interchangeable as template arguments.
     */
    sum_of_symmetric_rank_1_updates(int n, std::size_t=0)
    : a(n)
    {}

    /// The packed update has no single precision form: the option is accepted
    /// and ignored, as the buffer size is, and reads back false
    //@{
    bool single_precision_products() const { return false; }
    void set_single_precision_products(bool) {}
    //@}

    /// Per-thread scratch the OpenMP accumulation needs for the matrix
    /** This one has no way to fold rows in by itself, so the OpenMP path does
        the packed rank-1 updates on its own, one matrix per thread.
     */
    static std::size_t omp_matrix_scratch(int n, int threads) {
      return std::size_t(threads)*(std::size_t(n)*(n + 1)/2);
    }

    /// Add \f$\alpha x x^T\f$ to the sum
    void add(af::const_ref<T> const &x, T alpha) {
      SCITBX_ASSERT(x.size() == a.accessor().n_rows())
      (x.size())
      (a.accessor().n_rows());
      add(x.begin(), alpha);
    }

    /// Add \f$\alpha x x^T\f$ (overload without size checks for speed)
    void add(T const *x, T alpha) {
      symmetric_packed_u_rank_1_update(a.accessor().n_rows(), a.begin(), x, alpha);
    }

    /** @brief A row for a caller which would otherwise build one and hand it
        over to add(), so that it may write it here directly instead.

    open_row() returns n_rows scalars to fill; commit_row() then does with them
    what add() would have done. The caller may read the row back between the two
    -- the least squares wants it for its own vector sums -- and it is untouched
    until commit_row.

    This one has nowhere to put a row but a scratch vector of its own, so a
    copy is still made; what is saved is the caller's copy, not this one. The
    buffered accumulator has somewhere, and saves both.
    */
    //@{
    T *open_row() {
      if (row_scratch.size() != a.accessor().n_rows()) {
        row_scratch.resize(a.accessor().n_rows());
      }
      return row_scratch.begin();
    }
    void commit_row(T alpha) { add(row_scratch.begin(), alpha); }
    //@}

    /// Add s in-place
    sum_of_symmetric_rank_1_updates
    &operator+=(sum_of_symmetric_rank_1_updates const &s) {
      af::ref<T> a_r = a.ref().as_1d();
      a_r += s.a.const_ref().as_1d();
      return *this;
    }

    /// Cancel all the rank-1 updates
    /** The sum is reset to the zero matrix */
    void reset() {
      std::fill(a.begin(), a.end(), T(0));
    }

    /// Called after after all rank-1 updates have been performed
    /** This does nothing in this class */
    void finalise() {}

    /// The resulting (symmetric) matrix
    /** It returns a meaningful result only after finalise() has been called */
    operator af::versa<T, af::packed_u_accessor>() {
      return a;
    }
  };

  /// Symmetric rank-N update \f$A^T A\f$, specified row by row
  /// but computed at BLAS 3 speed
  /** Thus this class is equivalent to class sum_of_symmetric_rank_1_updates
   *  when all \f$\alpha_i\f$ are non-negative, since then
   *  \f$\alpha x x^T = y y^T\f$ where \f$y = \sqrt{\alpha} x\f$ is one row
   *  of matrix A.
   *
   *  The rows are buffered and folded into the result a chunk at a time, so
   *  that the buffer is a working set rather than the whole of A. Holding all
   *  of A costs n_rows n_cols scalars, which on a large problem runs to several
   *  gigabytes and reallocates its way there, and there is no need to:
   *  \f$A^T A = \sum_c A_c^T A_c\f$ over any partition of the rows into chunks,
   *  and syrk accumulates into its output, so one call per chunk gives the same
   *  matrix. The flops are unchanged; what is paid for it is one pass over the
   *  result per chunk, which against the \f$n_{cols}^2 n_{rows}/2\f$ of the
   *  updates themselves is small.
   *
   *  Reassociating a floating-point sum is not bit-exact, so the matrix differs
   *  in the last digit or two from the unchunked one, as it does between any
   *  two summation orders.
   */
  template <typename T> class rank_n_update_shared_fold;

  /** @brief A chunk of rows narrowed to float, whose products are added to a
      matrix of T.

  Single precision syrk and gemm do about twice the arithmetic in the time.
  The rows are computed in T and only narrowed here, and the sum over the
  chunks is taken in T again, so an element of the matrix is off by what float
  rounds within a chunk: a few 1e-7 of sqrt(A_ii A_jj), however many chunks.

  Every column is scaled by the power of two which brings its largest element
  in the chunk to between 1/2 and 1, and the products are scaled back as they
  are added. Parameters differ by many orders of magnitude in their
  derivatives, and data sets in their weights; unscaled, a column beyond 1e19
  or below 1e-19 would lose its squares to the range of float. Scaling by a
  power of two costs no digit.
   */
  template <typename T>
  class single_precision_rows
  {
  public:
    /// Room for this many rows: assign() then allocates nothing
    void reserve_rows(std::size_t n_rows, int n_cols) {
      if (rows_.size() < n_rows*n_cols) rows_.resize(n_rows*n_cols);
      scale_.resize(n_cols);
      unscale_.resize(n_cols);
    }

    template <typename S>
    void assign(S const *rows, std::size_t n_rows, int n_cols) {
      reserve_rows(n_rows, n_cols);
      n_rows_ = static_cast<int>(n_rows);
      std::fill(unscale_.begin(), unscale_.end(), T(0));
      // the largest element of each column first
      for (std::size_t i=0; i < n_rows; ++i) {
        S const *x = rows + i*n_cols;
        for (int j=0; j < n_cols; ++j) {
          T const x_ij = std::abs(static_cast<T>(x[j]));
          if (x_ij > unscale_[j]) unscale_[j] = x_ij;
        }
      }
      for (int j=0; j < n_cols; ++j) {
        int e = 0;
        // below min() the inverse power is out of range, and the square of
        // such an element vanishes in T as well
        if (unscale_[j] >= std::numeric_limits<T>::min()) {
          std::frexp(unscale_[j], &e);
        }
        scale_[j] = std::ldexp(T(1), -e);
        unscale_[j] = std::ldexp(T(1), e);
      }
      for (std::size_t i=0; i < n_rows; ++i) {
        S const *x = rows + i*n_cols;
        float *y = &rows_[i*n_cols];
        for (int j=0; j < n_cols; ++j) {
          y[j] = static_cast<float>(scale_[j]*x[j]);
        }
      }
    }

    /// Room for the largest (r1 - r0)(n_cols - r0) of add_products to come
    void reserve_products(std::size_t size) {
      if (products_.size() < size) products_.resize(size);
    }

    /// Add rows r0 to r1 of the upper triangle of the products to those of c,
    /// which is square and row major
    void add_products(int r0, int r1, T *c) {
      using namespace fast_linalg;
      int const n = static_cast<int>(unscale_.size()), width = n - r0;
      reserve_products(std::size_t(r1 - r0)*width);
      float const *a = &rows_[0];
      syrk(101, 121, 112, r1 - r0, n_rows_, 1.f, a + r0, n,
           0.f, &products_[0], width);
      if (r1 < n) {
        gemm(101, 112, 111, r1 - r0, n - r1, n_rows_, 1.f, a + r0, n,
             a + r1, n, 0.f, &products_[r1 - r0], width);
      }
      for (int i=r0; i < r1; ++i) {
        T *c_i = c + std::size_t(i)*n + r0;
        float const *p = &products_[std::size_t(i - r0)*width];
        T const *u = &unscale_[r0];
        T const u_i = unscale_[i];
        for (int j=i - r0; j < width; ++j) c_i[j] += p[j]*u_i*u[j];
      }
    }

  private:
    std::vector<float> rows_, products_;
    std::vector<T> scale_, unscale_;
    int n_rows_;
  };

  template <typename T>
  class rank_n_update
  {
  public:
    /// Rows per chunk are chosen to fill about this much of a buffer
    /** A fallback only: a caller which knows its memory budget should say so,
     *  c.f. crystallographic_ls.accumulator_buffer_bytes. Generous, because
     *  each chunk costs a pass over the whole result and syrk's result is a
     *  full n^2 where the packed one it replaced was half that -- the buffer
     *  size hardly mattered with the packed update and does with this one, so
     *  the chunks are kept few. Still well below holding every row.
     *
     *  Functions rather than static constants so that taking their value never
     *  needs an out-of-line definition of them.
     */
    static std::size_t default_buffer_bytes() { return 256u << 20; }
    /// Below this, syrk is being called on too thin a matrix to pay for itself
    static std::size_t min_chunk_rows() { return 64; }

    /// CBLAS spells these as an enum which is not in scope here; the values are
    /// fixed by the CBLAS standard
    //@{
    static int cblas_row_major() { return 101; }
    static int cblas_upper() { return 121; }
    static int cblas_trans() { return 112; }
    //@}

    /// Prepare for a resulting matrix of size n
    /** buffer_bytes bounds the row buffer. A problem small enough that all of
     *  its rows fit is never chunked at all, so nothing about a small structure
     *  changes: it does the one update it always did.
     */
    /** aaT_packed is deliberately not sized here; finalise() sizes it.

    It is the packed copy handed to the caller at the end, and an accumulator
    which is merged into another with operator+= is never finalised and never
    asked for it -- which is exactly what the worker threads of a parallel build
    are. Sizing it up front cost every one of them n(n+1)/2 doubles it would
    never look at, and on a large structure that is tens of megabytes a thread and
    a substantial fraction of a gigabyte across a build.

    Neither is aaT, the square the rows are folded into, and for the same reason:
    a worker attached to a shared fold never folds into one of its own, nor does
    one of an objective-only build, which has no rows. See square().
     */
    rank_n_update(int n, std::size_t buffer_bytes=0)
    : cols(n), single_precision_products_(false), shared_(0), worker_(-1)
    {
      if (buffer_bytes == 0) {
        buffer_bytes = default_buffer_bytes();
      }
      std::size_t const row_bytes =
        std::max<std::size_t>(1, std::size_t(cols)*sizeof(T));
      chunk_rows = std::max(min_chunk_rows(), buffer_bytes/row_bytes);
      /* Not allocated here. The buffer grows geometrically to what is actually
         used and stops at one chunk, which is the point of chunking. Sizing it
         to the whole chunk up front measures markedly slower on a small problem
         -- where a generous budget makes a chunk very much larger than the whole
         of A -- with the row writes themselves proved free, so it is the buffer
         the update is handed that differs and not the filling of it.
       */
      reset();
    }

    /** @brief Fold into another accumulator's matrix instead of an own one.

    A worker of a threaded build normally keeps an n x n matrix of its own, to
    be added up with the others at the end -- T workers, T + 1 matrices. An
    attached one keeps only its row buffer: whenever that fills, the rows are
    handed to the shared fold, which adds them to the one matrix every worker
    shares. The own matrix is released here. See rank_n_update_shared_fold.
     */
    void attach(rank_n_update_shared_fold<T> &shared, int worker) {
      SCITBX_ASSERT(n_pending_ == 0 && !folded);
      shared_ = &shared;
      worker_ = worker;
      aaT = af::shared<T>();
    }
    /// The last rows of an attached worker go in, and it stops taking part
    void finish_shared();

    int n_cols() const { return cols; }

    /// Whether syrk and gemm run in single precision, their results being
    /// added up in T all the same: see single_precision_rows
    //@{
    bool single_precision_products() const { return single_precision_products_; }
    void set_single_precision_products(bool on) {
      single_precision_products_ = on;
    }
    //@}

    /// The matrix a shared fold accumulates into: zeroed, and counted as
    /// folded, since the fold adds to it rather than overwriting it
    void prepare_shared() {
      SCITBX_ASSERT(shared_ == 0 && n_pending_ == 0);
      std::fill_n(square(), std::size_t(cols)*cols, T(0));
      folded = true;
    }
    T *shared_matrix() { return &aaT[0]; }

    /// Add a row \f$\sqrt{\alpha} x\f$ to matrix A
    /// Precondition: alpha >= 0
    void add(af::const_ref<T> const &x, T alpha) {
      SCITBX_ASSERT(x.size() == cols)(x.size())(cols);
      add(x.begin(), alpha);
    }

    /// Overload without size check for speed but alpha >= 0 still enforced
    /** Copy first, scale second, and not fused into one loop over the row.
     *  Fusing looks like it saves a pass and measures slower: a hand-written
     *  `dst[j] = x[j]*s` cannot be vectorised, the compiler having to allow for
     *  dst and x overlapping, where a copy and a scal are each free of that and
     *  each vectorised. The row is in L1 for the second pass anyway, having just
     *  been written, so there was nothing much to save.
     */
    void add(T const *x, T alpha) {
      T *row = open_row();
      std::copy(x, x + cols, row);
      commit_row(alpha);
    }

    /** @brief A row for a caller which would otherwise build one and hand it
        over to add(), so that it may write it here directly instead.

    This is the buffer the rows of A are already accumulated in, so a caller
    which fills the row itself removes a copy of it per equation: the gradient
    vector is built once, where before it was built and then copied in.

    The row comes back uninitialised -- the caller is expected to write all of
    it -- and stays readable and unscaled until commit_row, which the least
    squares depends on, its own vector sums reading the unweighted gradients.
    */
    //@{
    T *open_row() {
      if (n_pending_ == chunk_rows) {
        flush();
      }
      reserve_rows(n_pending_ + 1);
      return a.begin() + n_pending_*std::size_t(cols);
    }
    void commit_row(T alpha) {
      SCITBX_ASSERT(alpha >= 0)(alpha);
      matrix::scale_vector(cols, a.begin() + n_pending_*std::size_t(cols),
                           std::sqrt(alpha));
      n_pending_++;
    }
    //@}

    /// Add u in-place
    /** u is const, so its pending rows cannot be flushed through itself; they
     *  are folded straight into this one's result instead. Both that and the
     *  part u has already folded into its own are additions into the same
     *  matrix, so the order of the three below does not matter.
     */
    rank_n_update &operator+=(rank_n_update const &u) {
      SCITBX_ASSERT(u.cols == cols)(u.cols)(cols);
      flush();
      if (cols != 0 && u.n_pending_ != 0) {
        update(u.a.begin(), u.n_pending_);
      }
      if (u.folded) {
        // nothing has written this one's result yet, so u's is it rather than
        // something to add to whatever happens to be in there
        if (folded) {
          for (std::size_t i=0; i < aaT.size(); ++i) {
            aaT[i] += u.aaT[i];
          }
        }
        else {
          std::copy(u.aaT.begin(), u.aaT.end(), square());
          folded = true;
        }
      }
      return *this;
    }

    /// Cancel all the rank-1 updates
    /** aaT_rfp is not cleared: the first chunk folded in overwrites it, which is
     *  both cheaper than zeroing it and what the unchunked version did.
     */
    void reset() {
      n_pending_ = 0;
      folded = false;
    }

    /** @brief The row buffer, for a caller which fills it itself.

    The OpenMP accumulation writes the scaled rows straight in, in parallel,
    rather than one at a time through add(). It needs no scratch matrix of its
    own: the syrk which folds a chunk in is threaded by the BLAS.
    */
    //@{
    static std::size_t omp_matrix_scratch(int, int) { return 0; }
    std::size_t n_pending() const { return n_pending_; }
    std::size_t max_pending() const { return chunk_rows; }
    /// Make room for n more rows and hand back the first of them
    T *open_pending(std::size_t n) {
      std::size_t const at = n_pending_;
      reserve_rows(at + n);
      n_pending_ += n;
      return a.begin() + at*std::size_t(cols);
    }
    void fold_pending() { flush(); }
    //@}

    /// Called after after all rank-1 updates have been performed
    void finalise() {
      if (cols == 0) {
        return;
      }
      flush();
      // sized on first use rather than at construction: see the constructor
      if (aaT_packed.accessor().n_rows() != std::size_t(cols)) {
        aaT_packed = af::versa<T, af::packed_u_accessor>(cols);
      }
      if (!folded) {
        // no rows at all: the result is the zero matrix, and nothing has
        // written the upper triangle for the copy below to read
        std::fill(aaT_packed.begin(), aaT_packed.end(), T(0));
        return;
      }
      /* The upper triangle of a row-major square, read row by row, is the order
         packed_u stores it in, so this is one sequential pass and no
         arithmetic -- nothing here can lose a digit. The lower triangle syrk
         leaves untouched is never read; it is zero from allocation so that
         operator+= may add the whole array without meeting whatever would
         otherwise be there.
       */
      T *p = aaT_packed.begin();
      for (int i=0; i < cols; ++i) {
        T const *row = &aaT[std::size_t(i)*cols];
        for (int j=i; j < cols; ++j) {
          *p++ = row[j];
        }
      }
    }

    /// The resulting (symmetric) matrix
    /** It returns a meaningful result only after finalise() has been called */
    operator af::versa<T, af::packed_u_accessor>() {
      return aaT_packed;
    }

  private:
    /// Fold the buffered rows into the result and empty the buffer
    void flush() {
      if (cols == 0 || n_pending_ == 0) {
        return;
      }
      if (shared_ != 0) {
        flush_shared();
        return;
      }
      update(a.begin(), n_pending_);
      n_pending_ = 0;
    }
    void flush_shared();

    /// aaT, allocated and zeroed by the first thing to be folded into it
    T *square() {
      if (aaT.size() != std::size_t(cols)*cols) {
        aaT = af::shared<T>(std::size_t(cols)*cols, T(0));
      }
      return aaT.begin();
    }

    /// Make sure the buffer holds n rows, growing it geometrically if not
    /** Doubling, and never past one chunk, so that filling a chunk costs a
     *  logarithmic number of reallocations however the rows arrive. Growing it
     *  rather than sizing it in the constructor is what keeps a small problem
     *  from paying for a buffer sized by the memory budget instead of by its own
     *  number of reflections.
     */
    void reserve_rows(std::size_t n) {
      std::size_t const need = n*std::size_t(cols);
      if (a.size() >= need) {
        return;
      }
      std::size_t want = std::max(need, 2*a.size());
      want = std::max(std::min(want, chunk_rows*std::size_t(cols)), need);
      reserve_shared(want/cols);
      a.resize(want);
    }
    void reserve_shared(std::size_t n_rows);

    /// aaT = A^T A for the first chunk, += it for the rest
    /** The buffer holds the rows of A, so row-major n_rows x cols, and
     *  C = A^T A is syrk with trans. Upper, because the upper triangle of a
     *  row-major square is laid out exactly as af::packed_u_accessor wants it,
     *  which makes finalise a straight copy.
     *
     *  syrk rather than the rectangular-full-packed sfrk, which was here
     *  before: sfrk halves the storage of the result and measures slower on
     *  the same shape, RFP being the less travelled path through the BLAS. The
     *  result costs n^2 rather than n(n+1)/2 for it.
     *
     *  beta = 1 accumulates the chunks; the first uses beta = 0 so that nothing
     *  need be zeroed beforehand.
     */
    void update(T const *rows, std::size_t n_rows) {
      using namespace fast_linalg;
      if (single_precision_products_) {
        if (!folded) std::fill_n(square(), std::size_t(cols)*cols, T(0));
        single_precision_rows<T> narrowed;
        narrowed.assign(rows, n_rows, cols);
        narrowed.add_products(0, cols, square());
        folded = true;
        return;
      }
      syrk(cblas_row_major(), cblas_upper(), cblas_trans(),
           cols, static_cast<int>(n_rows),
           1.0, rows, cols, folded ? 1.0 : 0.0, square(), cols);
      folded = true;
    }

    /// the rows of A not yet folded in; its size is capacity, n_pending_ is use
    af::shared<T> a;
    /// cols x cols, row major; syrk writes its upper triangle, the lower stays
    /// zero from allocation; empty until something is folded in, see square()
    af::shared<T> aaT;
    af::versa<T, af::packed_u_accessor> aaT_packed;
    int cols;
    std::size_t chunk_rows, n_pending_;
    /// whether anything has been folded into aaT_rfp since the last reset
    bool folded;
    bool single_precision_products_;
    /// the shared fold this worker deposits into, if attached, and its index
    rank_n_update_shared_fold<T> *shared_;
    int worker_;
  };

  /** @brief One normal matrix for all the workers of a threaded build.

  Instead of T private n x n matrices added up at the end (T + 1 in all),
  every worker folds into one.

  The upper triangle is cut into tiles of whole rows, of roughly equal work.
  Each worker folds its own buffer of rows into the tiles itself, tile by tile
  -- a syrk for the diagonal block and a gemm for the rest of the tile's rows,
  single-threaded BLAS -- and every tile takes the buffers in one fixed order:
  a buffer's place is (its index among the worker's buffers) x T + worker. The
  workers sweep the tiles in the same order, so they follow one another through
  them in a pipeline rather than queueing for the whole matrix, and in between
  they go back to computing structure factors.

  With the workers' share of the reflections fixed, as the build assigns it,
  which rows make up a worker's k-th buffer is fixed too, so every element of
  the matrix is summed in an order fixed by the thread count alone: the result
  is the same from one run to the next, to the last bit. Against the private
  matrices it differs by the reassociation of the sums, which is rounding.

  No deadlock: a worker only ever waits for a buffer of lower place at some
  tile, and the lowest outstanding place can always proceed; a worker which has
  finished has its remaining places skipped.
   */
  template <typename T>
  class rank_n_update_shared_fold
  {
  public:
    rank_n_update_shared_fold(rank_n_update<T> &target, int n_workers)
      : target_(target), n_workers_(n_workers), cols_(target.n_cols()),
        deposits_(n_workers, 0), done_(n_workers, false),
        narrowed_(target.single_precision_products() ? n_workers : 0)
    {
      target_.prepare_shared();
      // rows of equal work: row i of the upper triangle has n - i elements
      int const n = cols_;
      // about four tiles a worker (at least 8), so a worker finding a tile
      // busy has others to fold into; none thinner than 32 rows, below which
      // a syrk/gemm call costs more in overhead than it does work. Half as
      // many in single precision, where packing the thin side of a tile weighs
      // twice as much against the arithmetic
      int const per_worker = narrowed_.empty() ? 4 : 2;
      int const n_tiles = std::max(1,
        std::min(n/32, std::max(8, per_worker*n_workers)));
      double const total = 0.5*double(n)*(n + 1);
      tile_start_.push_back(0);
      double acc = 0;
      for (int i = 0; i < n; i++) {
        acc += n - i;
        if (acc >= total*tile_start_.size()/n_tiles
            && int(tile_start_.size()) < n_tiles && i + 1 < n)
        {
          tile_start_.push_back(i + 1);
        }
      }
      tile_start_.push_back(n);
      tile_next_.assign(tile_start_.size() - 1, 0);
      std::size_t largest = 0;
      for (std::size_t t = 0; t + 1 < tile_start_.size(); t++) {
        largest = std::max(largest, std::size_t(tile_start_[t + 1]
          - tile_start_[t])*(n - tile_start_[t]));
      }
      for (std::size_t w = 0; w < narrowed_.size(); w++) {
        narrowed_[w].reserve_products(largest);
      }
    }

    /// Room for the largest deposit of this worker to come
    /** Allocated as its buffer grows, where a want of memory is an error like
        any other. The last deposit is made on the way out of the thread, after
        an error too, and must not throw; nor may one which has its place, for
        which the others would wait.
     */
    void reserve(int worker, std::size_t n_rows) {
      if (!narrowed_.empty()) narrowed_[worker].reserve_rows(n_rows, cols_);
    }

    void deposit(int worker, T const *rows, std::size_t n_rows) {
      if (!narrowed_.empty()) narrowed_[worker].assign(rows, n_rows, cols_);
      long long place;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        place = (long long)deposits_[worker]++ * n_workers_ + worker;
      }
      for (std::size_t t = 0; t + 1 < tile_start_.size(); t++) {
        {
          std::unique_lock<std::mutex> lock(mutex_);
          released_.wait(lock, [&] { return next_place(t) == place; });
        }
        if (narrowed_.empty()) fold_tile(t, rows, n_rows);
        else {
          narrowed_[worker].add_products(tile_start_[t], tile_start_[t + 1],
                                         target_.shared_matrix());
        }
        {
          std::unique_lock<std::mutex> lock(mutex_);
          tile_next_[t] = place + 1;
        }
        released_.notify_all();
      }
    }

    void finish(int worker) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        done_[worker] = true;
      }
      released_.notify_all();
    }

  private:
    // the next place tile t takes, skipping those of finished workers
    long long next_place(std::size_t t) {
      long long p = tile_next_[t];
      for (;;) {
        int const w = int(p % n_workers_);
        long long const k = p/n_workers_;
        if (done_[w] && k >= (long long)deposits_[w]) { p++; continue; }
        break;
      }
      tile_next_[t] = p;
      return p;
    }

    void fold_tile(std::size_t t, T const *rows, std::size_t n_rows) {
      using namespace fast_linalg;
      int const r0 = tile_start_[t], r1 = tile_start_[t + 1], n = cols_;
      T *c = target_.shared_matrix();
      // the diagonal block, upper triangle
      syrk(101, 121, 112, r1 - r0, int(n_rows), T(1), rows + r0, n,
           T(1), c + std::size_t(r0)*n + r0, n);
      // and the rest of these rows
      if (r1 < n) {
        gemm(101, 112, 111, r1 - r0, n - r1, int(n_rows), T(1),
             rows + r0, n, rows + r1, n, T(1), c + std::size_t(r0)*n + r1, n);
      }
    }

    rank_n_update<T> &target_;
    int n_workers_, cols_;
    std::vector<std::size_t> deposits_;
    std::vector<bool> done_;
    std::vector<int> tile_start_;
    std::vector<long long> tile_next_;
    /// one per worker for products in single precision, otherwise none
    std::vector<single_precision_rows<T> > narrowed_;
    std::mutex mutex_;
    std::condition_variable released_;
  };

  template <typename T>
  void rank_n_update<T>::reserve_shared(std::size_t n_rows) {
    if (shared_ != 0) shared_->reserve(worker_, n_rows);
  }

  template <typename T>
  void rank_n_update<T>::flush_shared() {
    shared_->deposit(worker_, a.begin(), n_pending_);
    n_pending_ = 0;
  }

  template <typename T>
  void rank_n_update<T>::finish_shared() {
    if (shared_ == 0) return;
    flush();
    shared_->finish(worker_);
  }

}}


#endif
