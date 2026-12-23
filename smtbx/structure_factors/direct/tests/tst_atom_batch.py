from __future__ import absolute_import, division, print_function

""" The sum over atoms in batches (atom_batch.h) against the scalar one """

import math
import random
from fractions import Fraction

from cctbx import adptbx, crystal, miller, sgtbx, xray
from cctbx.anharmonic import gram_charlier
from cctbx.array_family import flex
from libtbx.test_utils import Exception_expected
from smtbx.structure_factors import direct
from six.moves import range, zip

# P1; centric with the inversion at the origin and off it; centred, without
# and with a centre; high symmetry: 24 operations, inversion off the origin
space_groups = ("P 1", "P -1", "P n n n :1", "P 21 21 21", "F d d 2",
                "C 1 2/c 1", "I 41/a :1", "F d -3 m :1", "I a -3 d")

two_pi = 2*math.pi


def functors(xs):
  scalar = direct.f_calc_modulus_squared(xs)
  batched = direct.f_calc_modulus_squared(xs)
  assert not scalar.batched
  batched.batched = True
  assert batched.batched
  return scalar, batched


def random_structure(space_group_symbol, n_scatterers):
  """ Isotropic and anisotropic atoms, atoms which are both or neither, on
  general and special positions, with and without f' and f'', and with
  different sets of refined parameters. A few need the scalar code. """
  sgi = sgtbx.space_group_info(space_group_symbol)
  xs = xray.structure(crystal.special_position_settings(
    sgi.any_compatible_crystal_symmetry(volume=2000)))
  special = [(0, 0, 0), (0.5, 0, 0), (0.25, 0.25, 0.25), (0.125,)*3,
             (0, 0.25, 0.125)]
  for i in range(n_scatterers):
    if random.random() < 0.25:
      site = random.choice(special)
    else:
      site = [random.uniform(-1.5, 1.5) for j in range(3)]
    u = random.uniform(0.01, 0.1)
    if random.random() < 0.5:
      u_cart = [u, 1.2*u, 0.8*u] + [random.uniform(-0.2, 0.2)*u
                                    for j in range(3)]
      u = adptbx.u_cart_as_u_star(xs.unit_cell(), u_cart)
    sc = xray.scatterer(
      label="a%i" % i, site=site, u=u,
      occupancy=random.choice((1, 0.5, 0.37, 0)),
      scattering_type=random.choice(("H", "C", "O", "S", "Br")))
    if random.random() < 0.5:
      sc.fp, sc.fdp = random.uniform(-2, 0.5), random.uniform(0, 4)
      sc.flags.set_use_fp_fdp(True)
    xs.add_scatterer(sc)
  for i, sc in enumerate(xs.scatterers()):
    f = sc.flags
    refined = lambda: random.random() < 0.8
    if i % 11 == 3: # both kinds of ADP
      if f.use_u_iso(): sc.u_star = (0,)*6
      else: sc.u_iso = 0.02
      f.set_use_u(iso=True, aniso=True)
    if i % 11 == 7: # none
      f.set_use_u(iso=False, aniso=False)
    f.set_grad_site(refined())
    f.set_grad_u_iso(f.use_u_iso() and refined())
    f.set_grad_u_aniso(f.use_u_aniso() and refined())
    f.set_grad_occupancy(refined())
    if i % 11 == 9 and f.use_u_aniso():
      sc.anharmonic_adp = gram_charlier(
        flex.double([random.uniform(-1e-5, 1e-5) for j in range(10)]))
    if i % 11 == 5 and f.use_fp_fdp():
      f.set_grad_fp(True)
      f.set_grad_fdp(i % 2 == 0)
  return xs


def parameters(xs):
  """ (scatterer index, attribute, component), in the order of the gradients
  """
  result = []
  for i, sc in enumerate(xs.scatterers()):
    f = sc.flags
    if f.grad_site(): result.extend((i, "site", j) for j in range(3))
    if f.use_u_iso() and f.grad_u_iso(): result.append((i, "u_iso", None))
    if f.use_u_aniso() and f.grad_u_aniso():
      result.extend((i, "u_star", j) for j in range(6))
      if sc.is_anharmonic_adp():
        result.extend((i, "anharmonic", j) for j in range(10))
    if f.grad_occupancy(): result.append((i, "occupancy", None))
    if f.grad_fp(): result.append((i, "fp", None))
    if f.grad_fdp(): result.append((i, "fdp", None))
  return result


def scales(xs, params, contribution, h):
  """ Bounds of the sums over symmetry operations which make Fc and its
  gradients: what rounding errors are proportional to """
  h_max = max(abs(x) for op in xs.space_group().smx() for x in h * op.r())
  d_star_sq = xs.unit_cell().d_star_sq(h)
  contribution.at_d_star_sq(d_star_sq)
  factor = {"site": two_pi*h_max, "u_star": two_pi**2*h_max**2,
            "u_iso": two_pi**2/2*d_star_sq, "occupancy": 1, "fp": 1, "fdp": 1,
            "anharmonic": (two_pi*h_max)**3}
  z = xs.space_group().order_z()
  atoms = [z*sc.weight_without_occupancy()*max(1, abs(contribution.get(i, h)))
           for i, sc in enumerate(xs.scatterers())]
  return sum(atoms), flex.double([atoms[i]*factor[a] for i, a, j in params])


def some_indices(xs, n, d_min=0.6):
  indices = miller.build_set(xs, anomalous_flag=True, d_min=d_min).indices()
  return indices.select(flex.random_permutation(indices.size())[:n])


def exercise_against_scalar(space_group_symbol, n_scatterers, n_indices=60):
  xs = random_structure(space_group_symbol, n_scatterers)
  scalar, batched = functors(xs)
  params = parameters(xs)
  contribution = direct.ext.isotropic_scatterer_contribution(
    xs.scatterers(), xs.scattering_type_registry())
  worst = 0
  # +-(0,0,0) and large indices as well as the ordinary ones
  indices = list(some_indices(xs, n_indices)) + [(0, 0, 0), (57, -80, 101)]
  for h in indices:
    scale, grad_scales = scales(xs, params, contribution, h)
    scalar.evaluate(h)
    batched.evaluate(h)
    worst = max(worst, abs(scalar.f_calc - batched.f_calc)/scale)
    scalar.linearise(h)
    batched.linearise(h)
    worst = max(worst, abs(scalar.f_calc - batched.f_calc)/scale)
    assert batched.grad_f_calc.size() == len(params)
    grad_scales.set_selected(grad_scales == 0, 1) # h = (0,0,0)
    worst = max(worst, flex.max(
      flex.abs(scalar.grad_f_calc - batched.grad_f_calc)/grad_scales))
    worst = max(worst, flex.max(
      flex.abs(scalar.grad_observable - batched.grad_observable)
      /(2*scale*grad_scales)))
    if (xs.space_group().is_origin_centric()
        and not any(sc.flags.use_fp_fdp() for sc in xs.scatterers())):
      assert batched.f_calc.imag == 0
  assert worst < 1e-12, (space_group_symbol, n_scatterers, worst)
  return worst


def exercise_finite_differences(space_group_symbol, n_scatterers=9):
  xs = random_structure(space_group_symbol, n_scatterers)
  _, f = functors(xs)
  params = parameters(xs)
  contribution = direct.ext.isotropic_scatterer_contribution(
    xs.scatterers(), xs.scattering_type_registry())
  steps = {"site": 1e-5, "u_iso": 1e-5, "u_star": 1e-7, "occupancy": 1e-4,
           "fp": 1e-4, "fdp": 1e-4}
  for h in some_indices(xs, 4, d_min=1.2):
    scale, grad_scales = scales(xs, params, contribution, h)
    f.linearise(h)
    grads = f.grad_observable.deep_copy()
    for (i, attribute, j), grad, grad_scale in zip(params, grads, grad_scales):
      if attribute == "anharmonic": continue # the scalar code's
      sc = xs.scatterers()[i]
      x0 = getattr(sc, attribute)
      y = []
      for step in (steps[attribute], -steps[attribute]):
        if j is None:
          x = x0 + step
        else:
          x = list(x0)
          x[j] += step
        setattr(sc, attribute, x)
        f.evaluate(h)
        y.append(f.observable)
      setattr(sc, attribute, x0)
      diff = (y[0] - y[1])/(2*steps[attribute])
      assert abs(diff - grad) < 1e-6*2*scale*max(1, grad_scale), (
        space_group_symbol, h, i, attribute, j, diff, grad)


def one_atom(site=(0, 0, 0), u=0.):
  xs = xray.structure(crystal.special_position_settings(
    crystal.symmetry((10, 10, 10, 90, 90, 90), "P 1")))
  xs.add_scatterer(xray.scatterer(site=site, u=u, scattering_type="const"))
  return xs


def exercise_exp_and_trigonometry():
  """ One atom of form factor 1: Fc is the Debye-Waller factor times
  exp(i 2pi h.x), over all the arguments that can occur """
  u_iso = one_atom()
  u_aniso = one_atom(u=(0,)*6)
  for xs in (u_iso, u_aniso):
    sc = xs.scatterers()[0]
    f = functors(xs)[1]
    h = (30, 0, 0)
    for i in range(2000):
      arg = random.uniform(*random.choice(
        ((-1, 0), (-50, 0), (-700, 0), (-1e6, -700), (0, 49.99))))
      if xs is u_iso: # exp(-2 pi^2 d*^2 u)
        sc.u_iso = -arg/(two_pi**2/2*9)
      else:
        sc.u_star = (-arg/(two_pi**2/2*900), 0, 0, 0, 0, 0)
      f.evaluate(h)
      # the exponent itself is known to a few rounding errors only
      expected = math.exp(arg)
      assert abs(f.f_calc - expected) <= (
        1e-300 + 1e-15*(1 + abs(arg))*expected), arg

  xs = one_atom()
  sc = xs.scatterers()[0]
  f = functors(xs)[1]
  for i in range(2000):
    k = random.choice((1, 10, 100, 1000))
    h = (k, 0, 0)
    sc.site = (random.uniform(-3, 3), 0, 0)
    if i % 10 == 0: # multiples of pi/4
      sc.site = (random.randrange(-16, 17)/8, 0, 0)
    x = sc.site[0]*k
    t = float(Fraction(x) - int(round(x)))
    f.evaluate(h)
    # h x is rounded before it gets to the kernel
    tolerance = 5e-16 + two_pi*abs(x)*2.3e-16
    assert abs(f.f_calc.real - math.cos(two_pi*t)) < tolerance, x
    assert abs(f.f_calc.imag - math.sin(two_pi*t)) < tolerance, x


def exercise_limits():
  """ What is beyond the kernel ends as it does in the scalar code """
  h = (30, 0, 0)
  # arg_limit exceeded; the atom with the wrong ADP is one of many
  for u in (-0.3, (-0.003, 0, 0, 0, 0, 0)):
    messages = []
    xs = one_atom()
    for i in range(20):
      xs.add_scatterer(xray.scatterer(u=0.01, scattering_type="const"))
    xs.add_scatterer(xray.scatterer(u=u, scattering_type="const"))
    for i in range(20):
      xs.add_scatterer(xray.scatterer(u=(0.0001,)*3 + (0,)*3,
                                      scattering_type="const"))
    for f in functors(xs):
      for compute in (f.evaluate, f.linearise):
        try: compute(h)
        except RuntimeError as e: messages.append(str(e))
        else: raise Exception_expected
      f.evaluate((0, 0, 0)) # still usable
      assert abs(f.f_calc - 42) < 1e-12
    assert "arg_limit exceeded" in messages[0]
    assert len(set(messages)) == 1, messages
  # an argument the kernel cannot reduce, and nonsense
  xs = one_atom(site=(1e9 + 1/3, 0, 0))
  scalar, batched = functors(xs)
  scalar.evaluate(h)
  batched.evaluate(h)
  assert scalar.f_calc == batched.f_calc
  xs.scatterers()[0].site = (float("nan"), 0, 0)
  batched.evaluate(h)
  assert batched.f_calc != batched.f_calc


def exercise_switch():
  xs = one_atom()
  assert not direct.batched_by_default
  direct.batched_by_default = True
  try:
    assert direct.f_calc_modulus_squared(xs).batched
    assert direct.f_calc_modulus(xs).batched
  finally:
    direct.batched_by_default = False
  assert not direct.f_calc_modulus_squared(xs).batched


def run():
  f = direct.f_calc_modulus_squared(one_atom())
  f.batched = True
  if not f.batched:
    print("No AVX2 and FMA on this processor: nothing to test")
    print("OK")
    return
  random.seed(1)
  flex.set_random_seed(1)
  exercise_switch()
  exercise_exp_and_trigonometry()
  exercise_limits()
  for symbol in space_groups:
    # around the sizes of a vector and of a batch
    worst = max(exercise_against_scalar(symbol, n)
                for n in (1, 2, 4, 5, 33, 80))
    print("%-12s largest relative deviation %.1e" % (symbol, worst))
    exercise_finite_differences(symbol)
  print("OK")


if __name__ == "__main__":
  run()
