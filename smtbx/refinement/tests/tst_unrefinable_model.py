from __future__ import absolute_import, division, print_function
from cctbx import crystal, xray, adp_restraints
from cctbx.array_family import flex
from smtbx.refinement import constraints
import smtbx.refinement.constraints.all as _ # import dependency
import smtbx.refinement.constraints.geometrical.hydrogens as hydrogens
from smtbx.refinement import restraints
import smtbx.utils


def structure():
  return xray.structure(
    crystal_symmetry=crystal.symmetry(
      unit_cell=(10, 11, 12, 90, 95, 90), space_group_symbol='P1'),
    scatterers=flex.xray_scatterer((
      xray.scatterer('C1', site=(0.10, 0.10, 0.10), u=0.02),
      xray.scatterer('C2', site=(0.22, 0.12, 0.11), u=0.02),
      xray.scatterer('C3', site=(0.05, 0.22, 0.12), u=0.02),
      xray.scatterer('C4', site=(0.04, 0.03, 0.20), u=0.02),
      xray.scatterer('H1', site=(0.05, 0.03, 0.02), u=0.03))))


def reparametrisation(xs, h_site_refined):
  for sc in xs.scatterers():
    sc.flags.set_grad_site(sc.label == 'H1' and h_site_refined)
    sc.flags.set_use_u_iso(True)
    sc.flags.set_grad_u_iso(True)
  ct = smtbx.utils.connectivity_table(xs)
  return constraints.reparametrisation(
    xs, [hydrogens.tertiary_xh_site(pivot=0, constrained_site_indices=(4,))],
    ct, temperature=20)


def exercise_riding_h_on_fixed_pivots():
  # flags still ask for H1's site although everything it rides on is fixed
  r = reparametrisation(structure(), h_site_refined=True)
  try:
    r.parameter_map()
  except RuntimeError as e:
    assert 'H1' in str(e) and 'fixed' in str(e), str(e)
  else:
    raise AssertionError("no error for a riding H on fixed pivots")
  r = reparametrisation(structure(), h_site_refined=False)
  assert r.parameter_map().n_parameters == len(r.mapping_to_grad_fc_all)


def exercise_isor_on_fixed_u():
  xs = structure()
  r = reparametrisation(xs, h_site_refined=False)
  xs.scatterers()[1].flags.set_grad_u_iso(False)
  pm = xray.parameter_map(xs.scatterers())
  proxies = adp_restraints.shared_isotropic_adp_proxy()
  proxies.append(adp_restraints.isotropic_adp_proxy(i_seqs=(1,), weight=1))
  try:
    restraints.check_fixed_adp(xs, pm, (("ISOR", proxies),))
  except RuntimeError as e:
    assert 'ISOR' in str(e) and 'C2' in str(e), str(e)
  else:
    raise AssertionError("no error for ISOR on a fixed U")
  xs.scatterers()[1].flags.set_grad_u_iso(True)
  restraints.check_fixed_adp(
    xs, xray.parameter_map(xs.scatterers()), (("ISOR", proxies),))


def run():
  exercise_riding_h_on_fixed_pivots()
  exercise_isor_on_fixed_u()
  print("OK")


if __name__ == '__main__':
  run()
