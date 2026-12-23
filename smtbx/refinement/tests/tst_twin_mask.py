"""The solvent mask at a twin component's index: symmetry and Friedel's law change its phase.

Atoms A + B without a mask and atoms A with f_mask = Fcalc(B) are the same
crystal, so the twinned Fc^2 must agree for every reflection.
"""
from __future__ import absolute_import, division, print_function
from cctbx import crystal, miller, sgtbx, xray
from cctbx.array_family import flex
from smtbx.refinement import constraints, least_squares
import smtbx.utils

atoms = [('C', (.11, .23, .31)), ('O', (.27, .08, .44)), ('N', (.38, .41, .13))]
solvent = [('C', (.62, .17, .29)), ('O', (.71, .33, .07))]

inversion = (-1,0,0, 0,-1,0, 0,0,-1)
about_a = (1,0,0, 0,-1,0, 0,0,-1)
about_ab = (0,1,0, 1,0,0, 0,0,-1)

cases = (
  ('P1', (7,8,9,81,97,103), inversion),
  ('P222', (7,8,9,90,90,90), inversion),
  ('P212121', (7,8,9,90,90,90), inversion),
  ('P21', (7,8,9,90,90,90), about_a),
  ('P21', (7,8,9,90,90,90), inversion),
  ('P41', (7,7,9,90,90,90), about_ab),
  ('Pna21', (7,8,9,90,90,90), inversion),
  ('P-1', (7,8,9,90,90,90), about_a),
  ('P21/c', (7,8,9,90,90,90), about_a),
  ('I41/a', (7,7,9,90,90,90), about_ab),
  ('P31', (7,7,9,90,90,120), inversion),
)

def structure(symmetry, atom_list):
  xs = xray.structure(crystal_symmetry=symmetry)
  for i, (element, site) in enumerate(atom_list):
    xs.add_scatterer(xray.scatterer(
      '%s%d' % (element, i), site=site, u=0.02, scattering_type=element))
  xs.scattering_type_registry(table='it1992')
  return xs

def f_calc(miller_set, xs):
  return miller_set.structure_factors_from_scatterers(
    xs, algorithm='direct').f_calc()

def fc_sq(xs, observations, twin_fractions, twin_components, f_mask=None):
  reparametrisation = constraints.reparametrisation(
    xs, [], smtbx.utils.connectivity_table(xs),
    twin_fractions=twin_fractions + twin_components)
  ls = least_squares.crystallographic_ls(
    observations, reparametrisation, f_mask=f_mask,
    weighting_scheme=least_squares.unit_weighting(), initial_scale_factor=1.)
  ls.build_up(objective_only=True)
  return ls.fc_sq.data()

def check(label, expected, got):
  delta = flex.max(flex.abs(expected - got))/flex.mean(expected)
  assert delta < 1e-6, "%s: %d of %d reflections wrong, largest %.2g of the mean" % (
    label, (flex.abs(expected - got) > 1e-6*flex.mean(expected)).count(True),
    expected.size(), delta)

def as_intensities(f):
  fo_sq = f.as_intensity_array()
  return fo_sq.customized_copy(
    sigmas=flex.double(fo_sq.size(), 1.)).set_observation_type_xray_intensity()

def setup(symbol, cell, anomalous_flag):
  symmetry = crystal.symmetry(unit_cell=cell, space_group_symbol=symbol)
  return (miller.build_set(symmetry, anomalous_flag=anomalous_flag, d_min=1.0),
          structure(symmetry, atoms + solvent), structure(symmetry, atoms),
          structure(symmetry, solvent))

def exercise_merohedral():
  for symbol, cell, law in cases:
    for anomalous_flag in (False, True):
      ms, full, part, void = setup(symbol, cell, anomalous_flag)
      if anomalous_flag and ms.space_group().is_centric(): continue
      f_mask = f_calc(ms, void)
      # what Olex2 does with a mask made on merged data
      bijvoet = f_calc(miller.build_set(ms, anomalous_flag=False, d_min=1.0), void)
      if anomalous_flag:
        bijvoet = bijvoet.generate_bijvoet_mates()
      # the same reflections listed twice, the copies as symmetry equivalents
      p1 = f_mask.expand_to_p1()
      twice = f_mask.customized_copy(
        indices=f_mask.indices().concatenate(p1.indices()),
        data=f_mask.data().concatenate(p1.data()))
      # and with no index in the asymmetric unit first
      moved = f_mask.customized_copy(
        indices=p1.indices().reversed(), data=p1.data().reversed())
      fo_sq = as_intensities(f_calc(ms, full))
      for law_ in (None, law):
        tc = () if law_ is None else (
          xray.twin_component(sgtbx.rot_mx(law_), 0.4, False),)
        obs = fo_sq.as_xray_observations(twin_components=tc)
        expected = fc_sq(full, obs, (), tc)
        # both Friedel mates given, each at its own asymmetric index
        mates = bijvoet if not anomalous_flag else bijvoet.map_to_asu()
        for name, mask in (('as measured', f_mask), ('bijvoet', bijvoet),
                           ('mates in the asu', mates),
                           ('listed twice', twice), ('moved', moved)):
          check("%s, twin law %s, anomalous %s, mask %s" % (
            symbol, law_, anomalous_flag, name),
            expected, fc_sq(part, obs, (), tc, mask))

def exercise_hklf5():
  """ Two domains, every index as measured, i.e. outside the asymmetric unit. """
  for symbol, cell, law in cases:
    ms, full, part, void = setup(symbol, cell, False)
    p1 = f_calc(ms, full).expand_to_p1()
    law = sgtbx.rot_mx(law)
    indices, data, batch = flex.miller_index(), flex.double(), flex.int()
    for h, f in list(zip(p1.indices(), p1.data()))[::3]:
      h_twin = miller_mate(h, law)
      indices.extend(flex.miller_index((h_twin, h)))
      data.extend(flex.double((abs(f)**2,)*2))
      batch.extend(flex.int((-2, 1)))
    fo_sq = miller.array(
      miller.set(crystal_symmetry=ms, indices=indices, anomalous_flag=False),
      data=data, sigmas=flex.double(data.size(), 1.)
    ).set_observation_type_xray_intensity()
    fractions = (xray.twin_fraction(0.3, False),)
    obs = fo_sq.as_xray_observations(scale_indices=batch, twin_fractions=fractions)
    check("%s, HKLF 5" % symbol, fc_sq(full, obs, fractions, ()),
          fc_sq(part, obs, fractions, (), f_calc(ms, void)))

def miller_mate(h, law):
  r = law.num()
  return tuple(sum(h[i]*r[3*i + j] for i in range(3)) for j in range(3))

def exercise_missing_index():
  """ A component the mask was never computed for has no solvent: it neither
  stops the refinement nor picks up another reflection's. """
  ms, full, part, void = setup('P21/c', (7,8,9,90,90,90), False)
  law = xray.twin_component(sgtbx.rot_mx(about_a), 0.4, False)
  obs = as_intensities(f_calc(ms, full)).as_xray_observations(
    twin_components=(law,))
  complete = f_calc(ms, void)
  kept = flex.bool(complete.size(), True)
  for i in range(0, kept.size(), 7): kept[i] = False
  zeroed = complete.customized_copy(
    data=complete.data().deep_copy().set_selected(~kept, 0j))
  check("missing index", fc_sq(part, obs, (), (law,), zeroed),
        fc_sq(part, obs, (), (law,), complete.select(kept)))

def run():
  exercise_merohedral()
  exercise_hklf5()
  exercise_missing_index()
  print('OK')

if __name__ == '__main__':
  run()
