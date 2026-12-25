from __future__ import absolute_import, division, print_function

from cctbx import crystal, sgtbx, xray
from cctbx.array_family import flex
from scitbx.lstbx import normal_eqns_solving
from smtbx.refinement import constraints, kept_matrix, least_squares
from smtbx.refinement import restraints
from smtbx.refinement.restraints import origin_fixing_restraints
from smtbx.refinement.tests import tst_scipy_minimisers as base
from libtbx.test_utils import approx_equal
import smtbx.utils
import cmath
import math

# weights that do not depend on the scale factor, so a build weighted with the
# scale of the pass before and one weighted with its own agree exactly
consistent_weighting = least_squares.mainstream_shelx_weighting(a=0, b=0)


def structure(symbol, site_delta=0., u_delta=0.):
  cs = crystal.symmetry(unit_cell=base.unit_cell, space_group_symbol=symbol)
  xs = xray.structure(crystal.special_position_settings(cs))
  for i, site in enumerate(base.scatterer_sites):
    site = tuple(x + site_delta*math.sin(3.1*(3*i + j))
                 for j, x in enumerate(site))
    sc = xray.scatterer("C%i" % (i + 1), site,
                        u=base.u_isos[i] + u_delta*(-1)**i)
    sc.flags.set_use_u_iso(True).set_use_u_aniso(False)
    sc.flags.set_grad_site(True).set_grad_u_iso(True)
    xs.add_scatterer(sc)
  return xs


twin_law = sgtbx.rot_mx((0, 1, 0, 1, 0, 0, 0, 0, -1))


def ls_for(flavour, shaken=True, weighting=consistent_weighting):
  """ A refinement of the four-atom test structure with one complication.

  plain: P1, the origin floats; p-1: the symmetry fixes it; restraints: two
  bonds; mask: a stand-in solvent contribution; twin: a refined twin fraction;
  exti: a refined SHELX extinction parameter. """
  symbol = 'P-1' if flavour in ('p-1', 'mask') else 'P1'
  reference = structure(symbol)
  xs = structure(symbol, 0.03, 0.004) if shaken else structure(symbol)
  mi = reference.crystal_symmetry().build_miller_set(d_min=0.8,
                                                      anomalous_flag=False)
  f_calc = mi.structure_factors_from_scatterers(
    reference, algorithm="direct").f_calc()
  fo_sq = f_calc.norm()
  if flavour == 'twin':
    # the law is its own transpose: h, k, l -> k, h, -l
    mates = mi.customized_copy(indices=flex.miller_index(
      [(h[1], h[0], -h[2]) for h in mi.indices()]))
    twinned = mates.structure_factors_from_scatterers(
      reference, algorithm="direct").f_calc().norm()
    fo_sq = fo_sq.customized_copy(data=0.7*fo_sq.data() + 0.3*twinned.data())
  if flavour == 'exti':
    truth = xray.shelx_extinction_correction(reference.unit_cell(), 0.71073,
                                             0.05)
    fo_sq = fo_sq.customized_copy(data=flex.double(
      [f*truth.compute(h, f, False)
       for h, f in zip(mi.indices(), fo_sq.data())]))
  sigmas = 0.03*(fo_sq.data() + flex.mean(fo_sq.data()))
  perturbation = flex.double([math.sin(7.3*i) for i in range(fo_sq.size())])
  fo_sq = fo_sq.customized_copy(data=fo_sq.data() + sigmas*perturbation,
                                sigmas=sigmas)
  fo_sq.set_observation_type_xray_intensity()
  twins = ()
  if flavour == 'twin':
    twins = (xray.twin_component(twin_law, 0.2, True),)
  observations = fo_sq.as_xray_observations(twin_components=twins)
  reparametrisation = constraints.reparametrisation(
    structure=xs, constraints=[],
    connectivity_table=smtbx.utils.connectivity_table(xs),
    twin_fractions=twins)
  if flavour == 'exti':
    exti = xray.shelx_extinction_correction(xs.unit_cell(), 0.71073, 0.01)
    exti.grad = True
    reparametrisation = constraints.reparametrisation(
      structure=xs, constraints=[],
      connectivity_table=smtbx.utils.connectivity_table(xs),
      fc_correction=exti)
  ls = least_squares.crystallographic_ls(
    observations, reparametrisation, weighting_scheme=weighting,
    origin_fixing_restraints_type=
    origin_fixing_restraints.atomic_number_weighting)
  if flavour == 'restraints':
    from cctbx import geometry_restraints
    proxies = geometry_restraints.shared_bond_simple_proxy()
    for pair in ((0, 1), (1, 2)):
      proxies.append(geometry_restraints.bond_simple_proxy(
        i_seqs=pair, distance_ideal=1.5, weight=10.))
    ls.restraints_manager = restraints.manager(bond_proxies=proxies)
  if flavour.startswith('mask'):
    ls.f_mask = f_calc.customized_copy(data=flex.complex_double(
      [0.1*abs(f)*cmath.exp(1j*1.7*i) for i, f in enumerate(f_calc.data())]))
  return ls


flavours = ('plain', 'p-1', 'restraints', 'mask', 'twin', 'exti')
# Gauss-Newton never converges on this one: the mask pins the origin the
# restraint frees again each cycle, and the structure crawls
not_converging = flavours + ('mask-p1',)


def su_of_standing(ls):
  return flex.sqrt(ls.covariance_matrix().matrix_packed_u_diagonal())


def su_of_fresh_build(ls):
  ls.build_up()
  return su_of_standing(ls)


def check_standing_equations(ls, label, eps=1e-9):
  """ The s.u. a run leaves behind shall be those of a full build of the
  model it reports: what the user is shown must not depend on how the run
  stopped. """
  reported = su_of_standing(ls)
  fresh = su_of_fresh_build(ls)
  worst = flex.max(flex.abs(reported/fresh - 1))
  assert worst < eps, (label, worst)
  return worst


def exercise_gradient_pass_matches_build():
  """ The gradient pass shall give the right hand side a full build gives.

  The whole method rests on it: the kept matrix is only ever applied to
  right hand sides from gradient passes, so a term the pass leaves out --
  the mask, a twin, extinction, a restraint -- would move the minimum and
  nothing would announce it. """
  for flavour in flavours:
    ls = ls_for(flavour)
    ls.build_up(objective_only=True)
    kw = 1.07*ls.scale_factor()
    ls.overridden_scale_factor = kw
    ls.build_up()
    expected = ls.step_equations().right_hand_side()
    problem = kept_matrix.gradient_problem(ls, kw)
    got = problem.right_hand_side()
    difference = (got - expected).norm()/expected.norm()
    assert difference < 1e-12, (flavour, difference)
    assert approx_equal(problem.scale_factor, ls.scale_factor(), eps=1e-12)
    print("\t%-10s right hand side agrees to %.1e" % (flavour, difference))


def exercise_kept_factor():
  """ solve_with_factor and normal_matrix_times shall use the matrix solve()
  factorised, which is A and not its Jacobi-scaled copy. """
  ls = ls_for('plain')
  ls.build_up()
  a = ls.normal_matrix_packed_u().deep_copy()
  b = ls.step_equations().right_hand_side().deep_copy()
  ls.solve()
  equations = ls.step_equations()
  assert approx_equal(equations.solve_with_factor(b), ls.step(), eps=1e-10)
  v = flex.double([math.sin(1.3*i) for i in range(b.size())])
  expected = a.matrix_packed_u_as_symmetric().matrix_multiply(v)
  got = equations.normal_matrix_times(v)
  assert (got - expected).norm() < 1e-10*expected.norm()


def converged_gauss_newton(flavour):
  ls = ls_for(flavour)
  normal_eqns_solving.naive_iterations(
    ls, gradient_threshold=1e-14, step_threshold=1e-10, n_max_iterations=50)
  return ls


def exercise_converges_where_gauss_newton_does():
  for flavour in flavours:
    ref = converged_gauss_newton(flavour)
    ref_p = ref.parameter_vector()
    ref_su = su_of_fresh_build(ref)
    ls = ls_for(flavour)
    cycles = kept_matrix.kept_matrix_iterations(
      ls, n_max_iterations=40, convergence_as_shift_over_esd=1e-4)
    assert cycles.converged, flavour
    p = ls.parameter_vector()
    off = flex.max(flex.abs((p - ref_p)/ref_su))
    assert off < 1e-3, (flavour, off)
    su = su_of_standing(ls)
    assert flex.max(flex.abs(su/ref_su - 1)) < 1e-6, flavour
    worst = check_standing_equations(ls, flavour)
    print("\t%-10s %2d cycles, %d full builds + %d gradient passes, end point"
          " %.1e s.u. from Gauss-Newton, s.u. fresh to %.1e" % (
            flavour, cycles.n_iterations, cycles.n_full_builds,
            cycles.n_gradient_passes, off, worst))


# none, and Olex2's default DAMP 0.7
dampings = (0., 0.0007)


def exercise_cycle_limit():
  """ Stopped after 1, 2 or 3 cycles, the s.u. are those of the final model. """
  for damp in dampings:
    for flavour in not_converging:
      for n in (1, 2, 3):
        ls = ls_for(flavour)
        cycles = kept_matrix.kept_matrix_iterations(ls, n_max_iterations=n,
                                                    damping_value=damp)
        assert cycles.n_iterations == n, (flavour, n, damp)
        assert cycles.passes[-1]['why'] == 'closing', (flavour, n, damp)
        check_standing_equations(ls, (flavour, n, damp))
  print("\tcycle limit 1-3: s.u. from a build of the final model, %d flavours,"
        " damped and not" % len(not_converging))


class interrupted_after_first(kept_matrix.kept_matrix_iterations):
  """ What Olex2 does on Stop between cycles. """
  def end_cycle(self):
    self.n_iterations = self.n_max_iterations
    self.interrupted = True


def exercise_interrupt():
  for damp in dampings:
    for flavour in not_converging:
      ls = ls_for(flavour)
      cycles = interrupted_after_first(ls, n_max_iterations=20,
                                       damping_value=damp)
      assert cycles.interrupted and not cycles.converged
      check_standing_equations(ls, (flavour, damp))
  print("\tinterrupted after one cycle: s.u. from a build of the final model")


def exercise_refusals():
  """ Passes refused (here: any that does not lower wR2 by a tenth) roll back
  or halve the step; the run still ends on a build of what it reports. """
  for damp in dampings:
    for flavour in ('plain', 'twin'):
      ls = ls_for(flavour)
      cycles = kept_matrix.kept_matrix_iterations(
        ls, n_max_iterations=10, wr2_jump=0.9, damping_value=damp)
      refused = [p for p in cycles.passes if 'refused' in p]
      assert refused, flavour
      check_standing_equations(ls, (flavour, damp))
      print("\t%-10s DAMP %.4f: %d passes refused, s.u. still from the final"
            " model" % (flavour, damp, len(refused)))


def exercise_plain_fallback():
  """ With every step counted as grown, the run falls back to Gauss-Newton
  cycles and still ends at Gauss-Newton's minimum. """
  ref = converged_gauss_newton('plain')
  ref_su = su_of_fresh_build(ref)
  for damp in dampings:
    ls = ls_for('plain')
    cycles = kept_matrix.kept_matrix_iterations(
      ls, n_max_iterations=40, convergence_as_shift_over_esd=1e-4, growth=0.,
      drift=0., damping_value=damp)
    assert any(p.get('why') == 'plain' for p in cycles.passes), damp
    assert cycles.converged, damp
    off = flex.max(flex.abs((ls.parameter_vector() - ref.parameter_vector())
                            /ref_su))
    assert off < 1e-3, (damp, off)
    check_standing_equations(ls, ('plain fallback', damp))
    print("\tDAMP %.4f: fell back to Gauss-Newton cycles, end point %.1e s.u."
          " from it" % (damp, off))


def exercise_damping():
  """ DAMP's damping moves the path, not the minimum; the s.u. are those of
  the undamped equations however the run ends. """
  for flavour in ('plain', 'twin'):
    ref = converged_gauss_newton(flavour)
    ref_su = su_of_fresh_build(ref)
    ls = ls_for(flavour)
    cycles = kept_matrix.kept_matrix_iterations(
      ls, n_max_iterations=40, convergence_as_shift_over_esd=1e-4,
      damping_value=0.0007)
    assert cycles.converged and cycles.passes[-1]['why'] == 'closing'
    off = flex.max(flex.abs((ls.parameter_vector() - ref.parameter_vector())
                            /ref_su))
    assert off < 1e-3, (flavour, off)
    check_standing_equations(ls, (flavour, 'damped'))
    ls = ls_for(flavour)
    kept_matrix.kept_matrix_iterations(ls, n_max_iterations=2,
                                       damping_value=0.0007)
    check_standing_equations(ls, (flavour, 'damped, 2 cycles'))
    print("\t%-10s damped: end point %.1e s.u. from Gauss-Newton, s.u. "
          "undamped" % (flavour, off))


def exercise_shelx_weights():
  """ Weights that depend on the scale factor: the closing build is weighted
  with the scale of the pass before, so agreement is to that difference. """
  w = least_squares.mainstream_shelx_weighting(a=0.1, b=0)
  for n in (2, 40):
    ls = ls_for('plain', weighting=w)
    kept_matrix.kept_matrix_iterations(ls, n_max_iterations=n)
    worst = check_standing_equations(ls, n, eps=1e-3)
    print("\tSHELX weights, %2d cycles: s.u. fresh to %.1e" % (n, worst))


def exercise_refuses_likelihood():
  ls = ls_for('plain')
  ls.ml_target = 'MLF'
  try:
    kept_matrix.kept_matrix_iterations(ls)
  except RuntimeError as e:
    assert 'likelihood' in str(e)
  else:
    raise AssertionError("a likelihood target was not refused")


def run():
  for f in (exercise_kept_factor,
            exercise_gradient_pass_matches_build,
            exercise_converges_where_gauss_newton_does,
            exercise_cycle_limit,
            exercise_interrupt,
            exercise_refusals,
            exercise_plain_fallback,
            exercise_damping,
            exercise_shelx_weights,
            exercise_refuses_likelihood):
    print(f.__name__)
    f()
  print("OK")


if __name__ == '__main__':
  run()
