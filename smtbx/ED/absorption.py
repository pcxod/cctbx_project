from __future__ import absolute_import, division, print_function

"""Absorption in dynamical electron diffraction: the absorptive potential.

Thermal diffuse scattering takes electrons out of the Bragg beams. In the
Einstein model this is an imaginary part of the crystal potential,
U(g) + i U'(g), with U'(g) built exactly like U(g) but from the absorptive
form factor f'(s, B) of each atom in place of f(s), under the same
Debye-Waller factor (Bird & King, Acta Cryst. (1990). A46, 202-208), as
Colmey, Doherty, Malik & Midgley use it for 3D ED dynamical refinement
(Acta Cryst. (2026). A82, doi:10.1107/S2053273326009459). a_dyn_calculator
adds i U' to the scattering matrix, to first order or exactly
(refinement_params.absorption).

For f(s) = sum_i a_i exp(-b_i s^2), s = sin(theta)/lambda,

  f'(s, B) = 2 gamma lambda Int f(s') f(|s - s'|) [1 - exp(-2B(s'^2 - s'.s))] d2s'

and every term of the double sum over Gaussians is a Gaussian integral over
the plane, so f' comes out in closed form:

  f'(s, B) = 2 pi gamma lambda sum_ij a_i a_j [
    exp(-b_i b_j s^2/(b_i + b_j))/(b_i + b_j)
    - exp(((b_j + B)^2/alpha - b_j) s^2)/alpha ],   alpha = b_i + b_j + 2B

f' is in the units of the tabulated f, so U'(g) = Fc2Ug F'(g) as U(g) = Fc2Ug
F(g), and U'(000) is the mean absorption: the intensity of a beam decays as
exp(-2 pi U'(000) t / K) on top of everything else.
"""

import math

import numpy

from cctbx import adptbx
from cctbx.array_family import flex


def relativistic_gamma(wavelength):
  """gamma of an electron of the given wavelength (A), as ACED's Fc2Ug has it"""
  h, c, m = 6.62606957e-34, 2.99762458e8, 9.10938291e-31
  return math.sqrt(1 + (h/(c*m*wavelength*1e-10))**2)


def absorptive_form_factor(gaussian, b_iso, s, wavelength):
  """f'(s, B) of one atom, in A, for an array of s = sin(theta)/lambda.

  @param gaussian the atom's electron scattering factor, a cctbx gaussian with
    no constant term (Peng's electron table has none)
  @param b_iso the atom's isotropic B, 8 pi^2 U_eq, in A^2
  @param wavelength in A
  """
  assert gaussian.c() == 0
  a, b = gaussian.array_of_a(), gaussian.array_of_b()
  s_sq = numpy.asarray(s, dtype=float)**2
  rv = numpy.zeros_like(s_sq)
  for i in range(len(a)):
    for j in range(len(a)):
      bij = b[i] + b[j]
      alpha = bij + 2*b_iso
      rv += a[i]*a[j]*(numpy.exp(-b[i]*b[j]/bij*s_sq)/bij
        - numpy.exp(((b[j] + b_iso)**2/alpha - b[j])*s_sq)/alpha)
  return 2*math.pi*relativistic_gamma(wavelength)*wavelength*rv


def absorptive_structure_factors(xray_structure, indices, wavelength,
                                 table="electron"):
  """F'(h) for the indices and F'(000): the structure factors with f'(s, B_eq)
  in place of f(s), under each atom's own Debye-Waller factor.

  B_eq of an anisotropic atom only enters f'; its Debye-Waller factor is the
  anisotropic one, as for F.

  @return (flex.complex_double F'(h), F'(000))
  """
  reg = xray_structure.scattering_type_registry(table=table)
  uc = xray_structure.unit_cell()
  idx = numpy.array(indices, dtype=float).reshape(-1, 3)
  s = numpy.sqrt(numpy.array(uc.stol_sq(indices)))
  h, k, l = idx[:, 0], idx[:, 1], idx[:, 2]
  rv = numpy.zeros(len(idx), dtype=complex)
  F000 = 0.0
  p1 = xray_structure.expand_to_p1()
  # f' depends on the atom only through its type and B_eq, both shared by its
  # symmetry copies, so it is computed once per atom of the asymmetric unit
  fp_cache = {}
  for sc in p1.scatterers():
    b_iso = adptbx.u_as_b(sc.u_iso_or_equiv(uc))
    key = (sc.scattering_type, b_iso)
    fp = fp_cache.get(key)
    if fp is None:
      g = reg.gaussian_not_optional(sc.scattering_type)
      fp = fp_cache[key] = (absorptive_form_factor(g, b_iso, s, wavelength),
        absorptive_form_factor(g, b_iso, [0.0], wavelength)[0])
    if sc.flags.use_u_aniso():
      u = sc.u_star
      dw = numpy.exp(-2*math.pi**2*(u[0]*h*h + u[1]*k*k + u[2]*l*l
        + 2*(u[3]*h*k + u[4]*h*l + u[5]*k*l)))
    else:
      dw = numpy.exp(-adptbx.u_as_b(sc.u_iso)*s*s)
    x = sc.site
    rv += sc.occupancy*fp[0]*dw*numpy.exp(2j*math.pi*(h*x[0] + k*x[1] + l*x[2]))
    F000 += sc.occupancy*fp[1]
  return flex.complex_double(list(rv)), F000


def set_absorption(data, xray_structure, wavelength, table="electron"):
  """Hands the absorptive potential on data.indices to data, an
  N_beam_shared_data; whether and how it is used is refinement_params'
  absorption (0 none, 1 first order, 2 exact).

  The potential is computed for the model as it is now and stays as it is,
  through a refinement too: the derivatives leave dU'/dp out (see
  a_dyn_calculator::absorption), so call this again between cycles to follow
  the model.
  """
  Fs, F000 = absorptive_structure_factors(xray_structure, data.indices,
    wavelength, table=table)
  data.set_absorption(Fs, F000)
