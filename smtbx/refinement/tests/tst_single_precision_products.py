from __future__ import absolute_import, division, print_function

""" The normal matrix with its products in single precision and its sum in
double, against the one in double throughout.
"""

from cctbx import crystal, xray
from scitbx.array_family import flex
from scitbx.lstbx import normal_eqns
from smtbx.refinement import constraints, least_squares, sigma_a
from smtbx.refinement.constraints import occupancy
from smtbx.refinement.tests.tst_scipy_minimisers import observations_from
import smtbx.utils
import math

# (may_parallelise, use_openmp): each folds its rows in by another route
builds = {'serial': (False, False), 'threaded': (True, False)}
if least_squares.ext.build_normal_equations.hasOpenMP():
  builds['OpenMP'] = (True, True)


def structure(n_atoms=30, shake=0., twins=0, spread=2e-7):
  """ Atoms on a fixed scatter of sites in P-1, so with nothing to restrain.

  The last few atoms, as many as twins says, get a second atom all but on top
  of them. The derivatives of the two differ by a part in 1e4 or 1e5, whose
  square double precision can resolve and single cannot. Only positions are
  refined for them, for the difference is what a change of the ADPs would do.
  """
  cs = crystal.symmetry(unit_cell=(9.1, 10.3, 11.2, 81, 97, 103),
                        space_group_symbol="P-1")
  xs = xray.structure(crystal.special_position_settings(cs))
  for i in range(n_atoms + twins):
    k = i if i < n_atoms else i - twins
    site = [0.05 + 0.9*((0.618034*(k + 1)*(j + 1.3) + 0.17*j) % 1)
            + shake*math.sin(3.1*(3*k + j))
            + (i - k)*spread*math.cos(1.7*(3*i + j))
            for j in range(3)]
    sc = xray.scatterer("C%i" % (i + 1), site, u=0.02 + 0.0004*k)
    sc.convert_to_anisotropic(cs.unit_cell())
    sc.flags.set_grad_site(True).set_grad_u_aniso(k < n_atoms - twins)
    xs.add_scatterer(sc)
  return xs


def ls_for(xs, observations, single, build='threaded', constraints_=(),
           engine=normal_eqns.non_linear_ls_with_separable_scale_factor_BLAS_3,
           **kwds):
  may_parallelise, use_openmp = builds[build]
  return least_squares.crystallographic_ls(
    observations,
    constraints.reparametrisation(
      structure=xs, constraints=list(constraints_),
      connectivity_table=smtbx.utils.connectivity_table(xs)),
    engine,
    may_parallelise=may_parallelise,
    use_openmp=use_openmp,
    weighting_scheme=least_squares.unit_weighting(),
    single_precision_products=single,
    **kwds)


def scaled_difference(a, b):
  """ max |a_ij - b_ij|/sqrt(b_ii b_jj), of packed matrices """
  d = 1/flex.sqrt(b.matrix_packed_u_diagonal())
  scale = d.matrix_outer_product(d).matrix_symmetric_as_packed_u()
  return flex.max(flex.abs(a - b)*scale)


def exercise_every_build():
  observations = observations_from(structure())
  for build in sorted(builds):
    single, double = [ls_for(structure(shake=0.002), observations, on, build)
                      for on in (True, False)]
    assert single.single_precision_products
    assert not double.single_precision_products
    for ls in (single, double):
      ls.build_up()
      ls.build_up() # what a second cycle does, on a matrix already in use
    # a build may hand back another object's options with its equations
    assert single.single_precision_products, build
    assert abs(single.objective() - double.objective()) \
      <= 1e-14*double.objective(), build
    b_s, b_d = single.opposite_of_gradient(), double.opposite_of_gradient()
    assert (b_s - b_d).norm() <= 1e-12*b_d.norm(), build
    difference = scaled_difference(single.normal_matrix_packed_u(),
                                   double.normal_matrix_packed_u())
    # not zero, or the option did nothing
    assert 1e-12 < difference < 2e-6, (build, difference)
    for ls in (single, double): ls.solve()
    step = (single.step() - double.step()).norm()/double.step().norm()
    assert step < 1e-4, (build, step)
    print("\t%-8s %i parameters: matrix agrees to %.1e, step to %.1e"
          % (build, double.n_parameters, difference, step))


def exercise_repeat_in_double():
  """ Where single precision is too coarse for the matrix, solve() gives what
  double gives, whether the decomposition fails or only loses its digits. """
  # smallest pivots 5e-10 and 1e-5, well to either side of the 3e-7 where
  # rounding, and so the number of threads, decides whether it fails
  for spread, fails in ((2e-7, True), (3e-5, False)):
    xs = structure(twins=5, spread=spread)
    observations = observations_from(xs)
    for damping in (0, 1e-9):
      double, single, coarse = [
        ls_for(xs.deep_copy_scatterers(), observations, on)
        for on in (False, True, True)]
      coarse.smallest_single_precision_pivot = 0
      for ls in (double, single, coarse):
        ls.weighting_scheme = least_squares.mainstream_shelx_weighting(a=0.1)
        ls.initial_scale_factor = 1.1
        ls.build_up()
        a = ls.normal_matrix_packed_u()
        a.matrix_packed_u_diagonal_add_in_place(
          damping*a.matrix_packed_u_diagonal())
        ls.solve()
      # the coarse one shows whether there was a failure to recover from
      assert coarse.single_precision_products == (not fails), (spread, damping)
      assert not single.single_precision_products
      assert approx_equal_relatively(single.step(), double.step(), 1e-6)
      su = [flex.sqrt(ls.covariance_matrix().matrix_packed_u_diagonal())
            for ls in (single, double, coarse)]
      assert approx_equal_relatively(su[0], su[1], 1e-6)
      if not fails:
        assert not approx_equal_relatively(su[2], su[1], 1e-3)
  # and a sound matrix is left alone
  ls = ls_for(structure(shake=0.002), observations_from(structure()), True)
  ls.build_up()
  ls.solve()
  assert ls.single_precision_products
  print("\ta matrix too close to singular is built again in double")


def exercise_parameter_like_the_scale_factor():
  """ One occupancy for all atoms but a weak one is all but the scale factor.

  Eliminating that leaves next to nothing of its diagonal element, and mostly
  rounding error in single precision, but nothing small to divide by it: only
  the element before the elimination shows it. Damping does not hide it.
  """
  xs, truth = structure(n_atoms=12, shake=0.002), structure(n_atoms=12)
  for x in (xs, truth): x.scatterers()[11].occupancy = 0.02
  observations = observations_from(truth)
  for damping in (0, 7e-4):
    lss = []
    for on, limit in ((False, 0), (True, 1e-4), (True, 0)):
      xs1 = xs.deep_copy_scatterers()
      for i in range(11): xs1.scatterers()[i].flags.set_grad_occupancy(True)
      ls = ls_for(xs1, observations, on, constraints_=[
        occupancy.dependent_occupancy([(i, 1) for i in range(11)], [])])
      ls.smallest_single_precision_pivot = limit
      ls.build_up()
      lss.append(ls)
      a = ls.normal_matrix_packed_u()
      a.matrix_packed_u_diagonal_add_in_place(
        damping*a.matrix_packed_u_diagonal())
      diagonal = a.matrix_packed_u_diagonal() # solve() overwrites a
      left = flex.min(diagonal/ls.diagonal_at_fixed_scale())
      assert left < 1e-4, left
      ls.solve()
      u = ls.step_equations().cholesky_factor_packed_u()\
        .matrix_packed_u_diagonal()
      pivot = flex.min(u*u/diagonal)
      assert pivot > 1e-3, pivot
    double, single, coarse = lss
    assert not single.single_precision_products
    # the damping was taken from the coarse diagonal
    assert approx_equal_relatively(single.step(), double.step(),
                                   1e-3 if damping else 1e-6)
    assert not approx_equal_relatively(coarse.step(), double.step(), 1e-2)
  print("\tso is one with a parameter too much like the scale factor")


def exercise_repeat_under_likelihood():
  """ The repeated build takes alpha and beta as they were, not new ones """
  if not sigma_a.is_available():
    print("\tskipped: the alpha/beta estimator is not available here")
    return
  observations = observations_from(structure())
  free = flex.bool(observations.fo_sq.size(), False)
  for i in range(0, free.size(), 8): free[i] = True
  steps = []
  for on in (False, True):
    ls = ls_for(
      structure(shake=0.004), observations, on,
      engine=normal_eqns.non_linear_ls_with_fixed_scale_factor_BLAS_3,
      ml_target="mlf", ml_free_flags=free, ml_free_reflections_per_bin=40)
    ls.build_up()
    ls.solve()
    # alpha and beta of the second build come from Fc of the first
    ls.step_forward()
    ls.build_up()
    ml_data = ls.ml_data_last
    ls.smallest_single_precision_pivot = 2 # so that it is repeated for sure
    ls.solve()
    assert ls.ml_data_last is ml_data
    steps.append(ls.step())
  assert not ls.single_precision_products
  assert approx_equal_relatively(steps[1], steps[0], 1e-4)
  print("\tthe same alpha and beta are used for that")


def exercise_failures_of_the_repeat():
  xs = structure(twins=5, spread=0)
  observations = observations_from(xs)
  # singular in double too: the error of the decomposition has to get through,
  # also if the option was switched on after the build
  for late in (False, True):
    ls = ls_for(xs.deep_copy_scatterers(), observations, not late)
    ls.build_up()
    ls.single_precision_products = True
    try: ls.solve()
    except RuntimeError as e: assert 'cholesky.failure' in str(e), e
    else: raise AssertionError("a singular matrix was solved")
  # an interrupted build leaves nothing behind
  ls = ls_for(xs.deep_copy_scatterers(), observations, True)
  ls.build_up()
  def interrupted(objective_only=False): raise RuntimeError("interrupted")
  ls.build_up = interrupted
  try: ls.solve()
  except RuntimeError as e: assert str(e) == "interrupted", e
  else: raise AssertionError("the build was not repeated")
  assert ls.overridden_scale_factor is None
  print("\terrors get through")


def exercise_repeat_after_a_rejected_step():
  """ Equations put back after a trial build, as Levenberg-Marquardt can do,
  are checked and repeated like new ones, also if they were once before. """
  xs, truth = [structure(twins=5, spread=3e-5, shake=s) for s in (0.002, 0)]
  observations = observations_from(truth)
  for build in sorted(builds):
    steps = []
    for on in (False, True):
      ls = ls_for(xs.deep_copy_scatterers(), observations, on, build)
      ls.weighting_scheme = least_squares.mainstream_shelx_weighting(a=0.1)
      ls.initial_scale_factor = 1.3
      ls.build_up()
      saved = ls.save_step_equations()
      for damping in (1e-6, 1e-5):
        a = ls.normal_matrix_packed_u()
        a.matrix_packed_u_diagonal_add_in_place(
          damping*a.matrix_packed_u_diagonal())
        ls.solve()
        assert not ls.single_precision_products
        steps.append(ls.step().deep_copy())
        ls.build_up(objective_only=True)
        ls.restore_step_equations(saved)
        assert ls.single_precision_products == on
    for double, single in zip(steps[:2], steps[2:]):
      assert approx_equal_relatively(single, double, 1e-6), build
  print("\tequations put back are checked again")


def approx_equal_relatively(a, b, tolerance):
  return (a - b).norm() <= tolerance*b.norm()


def run():
  try:
    from fast_linalg import env
    initialised = env.initialised
  except ImportError:
    initialised = False
  if not initialised:
    print("Skipping: no fast_linalg")
  else:
    exercise_every_build()
    exercise_repeat_in_double()
    exercise_parameter_like_the_scale_factor()
    exercise_repeat_under_likelihood()
    exercise_failures_of_the_repeat()
    exercise_repeat_after_a_rejected_step()
  print('OK')


if __name__ == '__main__':
  run()
