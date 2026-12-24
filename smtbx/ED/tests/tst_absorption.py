from __future__ import absolute_import, division, print_function

"""Absorption in the dynamical calculators (a_dyn_calculator::decompose).

The absorptive potential of Colmey, Doherty, Malik & Midgley, Acta Cryst.
(2026). A82, doi:10.1107/S2053273326009459. On a 13-beam problem built from
cubic CsPbBr3 at 200 keV, where absorption is strong, for the default and the
2015 matrix:

  - f'(s, B) in closed form against a brute-force quadrature of its integral;
  - absorption 1 and 2 with no absorptive potential give absorption 0;
  - absorption 2 against numpy's exp(i pi t A/K) e0 on the built matrix;
  - dI/dp and dI/dt of all three against central differences. The derivative
    of absorption 1 includes the c_k^H B c_k following the eigenvectors of H,
    and both leave out dU'/dp, so U' is held fixed here too.

Absorption 2 needs fast_linalg (zgeev); without it those checks are skipped.
"""

import math

import numpy
from cctbx import crystal, miller, xray
from cctbx.array_family import flex
from scitbx import matrix
import smtbx_ed_data_ext as ext
from smtbx.ED.absorption import absorptive_form_factor
from smtbx.ED.absorption import absorptive_structure_factors
from smtbx.ED.absorption import relativistic_gamma

LAMBDA = 0.025079   # 200 keV
THICK = 500.0       # A


def structure():
  cs = crystal.symmetry(unit_cell=(5.87, 5.87, 5.87, 90, 90, 90),
    space_group_symbol="Pm-3m")
  xs = xray.structure(crystal_symmetry=cs, scatterers=flex.xray_scatterer([
    xray.scatterer("Pb", site=(0, 0, 0), u=0.015),
    xray.scatterer("Br", site=(0.5, 0, 0), u=0.040),
    xray.scatterer("Cs", site=(0.5, 0.5, 0.5), u=0.035)]))
  xs.scattering_type_registry(table="electron")
  return xs


def problem(n_beams=12):
  """the n_beams beams nearest the Ewald sphere off-zone, and the matrices of
  U and U' over them as utils::build_Ug_matrix and add_absorptive_potential
  lay them out: element (r, c) is U(h_r - h_c), h_0 = 000"""
  xs = structure()
  uc = xs.unit_cell()
  Kl = 1/LAMBDA
  a, b = math.radians(23.0), math.radians(37.0)
  Rx = matrix.sqr((1, 0, 0, 0, math.cos(a), -math.sin(a),
    0, math.sin(a), math.cos(a)))
  Ry = matrix.sqr((math.cos(b), 0, math.sin(b), 0, 1, 0,
    -math.sin(b), 0, math.cos(b)))
  RMf = Ry*Rx*matrix.sqr(uc.fractionalization_matrix()).transpose()
  cand = []
  for h in range(-6, 7):
    for k in range(-6, 7):
      for l in range(-6, 7):
        g = RMf*matrix.col((h, k, l))
        if (h, k, l) != (0, 0, 0) and g.length() <= 1.6:
          Sg = (Kl*Kl - (matrix.col((0, 0, Kl)) + g).length_sq())/(2*Kl)
          cand.append((abs(Sg), (h, k, l)))
  beams = [c[1] for c in sorted(cand)[:n_beams]]
  hs = [(0, 0, 0)] + beams
  diff = lambda u, v: tuple(x - y for x, y in zip(u, v))
  need = sorted(set(diff(u, v) for u in hs for v in hs) - set([(0, 0, 0)]))
  ms = miller.set(xs.crystal_symmetry(), flex.miller_index(need),
    anomalous_flag=True)
  Fc = ms.structure_factors_from_scatterers(xs, algorithm="direct").f_calc()
  Fa, F000a = absorptive_structure_factors(xs, flex.miller_index(need), LAMBDA)
  Fc2Ug = relativistic_gamma(LAMBDA)/(math.pi*uc.volume())
  U = dict(zip(need, [f*Fc2Ug for f in Fc.data()]))
  Ua = dict(zip(need, [f*Fc2Ug for f in Fa]))
  n = len(hs)
  A_el = numpy.zeros((n, n), dtype=complex)
  A_ab = numpy.zeros((n, n), dtype=complex)
  for r in range(n):
    A_ab[r, r] = F000a*Fc2Ug
    for c in range(r + 1, n):
      d = diff(hs[r], hs[c])
      A_el[r, c], A_el[c, r] = U[d], U[d].conjugate()
      A_ab[r, c], A_ab[c, r] = Ua[d], Ua[d].conjugate()
  return dict(beams=flex.miller_index(beams), K=(0, 0, Kl), Kl=Kl,
    RMf=RMf.elems, A_el=A_el, A_tot=A_el + 1j*A_ab)


def to_flex(m):
  f = flex.complex_double(list(m.ravel()))
  f.reshape(flex.grid(m.shape))
  return f


def calc(p, mtype, mode, m, thick=THICK):
  dc = ext.dyn_calculator_factory(mtype, mode).make(p["beams"], p["K"],
    (0, 0, 1), thick)
  ext.reset_for_test(dc, to_flex(m), p["RMf"])
  return dc


def intensities(p, mtype, mode, m, thick=THICK):
  dc = calc(p, mtype, mode, m, thick)
  return numpy.abs(numpy.array(list(dc.calc_amps(len(p["beams"]), False))))**2


def built(p, mtype, mode, m):
  f = calc(p, mtype, mode, m).matrix()
  return numpy.array(list(f), dtype=complex).reshape(f.focus())


def exercise_form_factor():
  g = structure().scattering_type_registry().gaussian_not_optional("Pb")
  B = 8*math.pi**2*0.015
  x = numpy.linspace(-6, 6, 801)
  X, Y = numpy.meshgrid(x, x)
  fe = lambda q2: sum(a*numpy.exp(-b*q2)
    for a, b in zip(g.array_of_a(), g.array_of_b()))
  pre = 2*relativistic_gamma(LAMBDA)*LAMBDA*(x[1] - x[0])**2
  for s in (0.0, 0.3, 0.8):
    quad = pre*(fe(X**2 + Y**2)*fe((X - s)**2 + Y**2)
      *(1 - numpy.exp(-2*B*(X**2 + Y**2 - X*s)))).sum()
    closed = absorptive_form_factor(g, B, [s], LAMBDA)[0]
    assert abs(closed - quad) < 1e-6*closed, (s, closed, quad)


def exercise_modes(p, mtype, exact):
  modes = (0, 1, 2) if exact else (0, 1)
  I0 = intensities(p, mtype, 0, p["A_el"])
  for mode in modes[1:]:
    # an absorbing calculator without an absorptive potential is the elastic one
    assert numpy.abs(intensities(p, mtype, mode, p["A_el"]) - I0).max() < 1e-12
  if exact and mtype == 10:
    A = built(p, mtype, 2, p["A_tot"])
    w, V = numpy.linalg.eig(A)
    e0 = numpy.eye(A.shape[0])[0]
    ref = (V @ (numpy.exp(1j*math.pi*THICK*w/p["Kl"])
      *numpy.linalg.solve(V, e0)))[1:]
    assert numpy.abs(intensities(p, mtype, 2, p["A_tot"])
      - numpy.abs(ref)**2).max() < 1e-12
  rng = numpy.random.RandomState(7)
  n = p["A_el"].shape[0]
  scale = numpy.abs(p["A_el"]).max()
  Ds = []
  for k in range(2):
    d = numpy.triu((rng.randn(n, n) + 1j*rng.randn(n, n))*scale, 1)
    Ds.append(d + d.conj().T)
  num = len(p["beams"]) - 1
  for mode in modes:
    m = p["A_el"] if mode == 0 else p["A_tot"]
    # the calculators take dA/dp on the built matrix, linear in the potential
    D_eff = [to_flex(built(p, mtype, mode, m + d) - built(p, mtype, mode, m))
      for d in Ds]
    for idx in (0, 3):
      a, D = ext.calc_amps_ext_for_test(calc(p, mtype, mode, m), D_eff, True,
        num, idx)
      D = numpy.array(list(D)).reshape(D.focus())
      rows = slice(idx - 1, idx) if idx else slice(0, D.shape[0])
      for k, d in enumerate(Ds):
        eps = 1e-6
        fd = (intensities(p, mtype, mode, m + eps*d)
          - intensities(p, mtype, mode, m - eps*d))[rows]/(2*eps)
        err = numpy.abs(D[:, k] - fd).max()/numpy.abs(fd).max()
        assert err < 1e-6, (mtype, mode, idx, k, err)
      dt = 1e-3
      fd = (intensities(p, mtype, mode, m, THICK + dt)
        - intensities(p, mtype, mode, m, THICK - dt))[rows]/(2*dt)
      err = numpy.abs(D[:, -1] - fd).max()/numpy.abs(fd).max()
      assert err < 1e-6, (mtype, mode, idx, "t", err)


def run():
  import fast_linalg
  exact = fast_linalg.env.initialised
  if not exact:
    print("fast_linalg is not initialised: absorption 2 not exercised")
  exercise_form_factor()
  p = problem()
  for mtype in (10, 1):   # the default and the 2015 matrix
    exercise_modes(p, mtype, exact)
  print("OK")


if __name__ == "__main__":
  run()
