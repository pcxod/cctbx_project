""" Gauss-Newton with a kept normal matrix (Lukas Seifert's schedule K2).

A Gauss-Newton cycle builds and factorises the normal matrix A at every point.
Close to the minimum A barely changes from one cycle to the next while the
right hand side b still does, so most of those builds are spent recomputing
something already known. Here one full build is kept: the cycles after it take
b from a gradient pass (structure factors and their derivatives, no matrix,
c.f. cgls.matrix_free_problem) and solve with the kept Cholesky factor. The
last step and the change of b along it measure the true curvature in that
direction, and the step is corrected by it (ritz mixing, one step remembered).

What is solved is b(p) = 0 with today's right hand side: the weights take the
scale factor of the pass before, the restraints the normalisation the least
squares object keeps. So a converged run ends where Gauss-Newton ends. The
proof is the closing full build, whose own step must be below
convergence_as_shift_over_esd in units of its own s.u.; that build is what the
covariance matrix is taken from.

The next pass is a full build instead of a gradient pass when
  drift      the parameters are more than `drift` s.u. (rms) from where the kept
             matrix was built,
  overshoot  the curvature measured along the last step is above `overshoot`
             times the kept matrix's,
  growth     the step grew by more than `growth` in one cycle (rebuilt in place),
  stall      a large step did not shrink to `stall` times the last (in place),
  refused    a pass raised or wR2 rose by more than `wr2_jump`: back to the last
             good point, with a build there or half the step,
  gate       the next step is expected to be small enough: the certificate,
  plain      steps straight from a full build grew twice in a row: Gauss-Newton
             itself oscillates, so every cycle is a full build until they
             shrink again.

Every way out of the loop that is not a passed certificate -- the cycle limit,
an interrupt between cycles, a run of refused passes -- ends on a full build at
the parameters the run finished on, without damping, so the standard
uncertainties always come from the normal matrix of the reported model.

Not ported from Lukas's harness: K3 (stored single-precision design matrix),
Anderson mixing, the per-rotor curvature correction, and his per-parameter
shift cap; the shift limit here scales the whole step, as the Gauss-Newton
path of Olex2 does. DAMP's damping term is applied to the kept matrix as
Gauss-Newton applies it, and a run on damped equations ends on an undamped build.
"""
from __future__ import absolute_import, division, print_function

import math
from scitbx.array_family import flex
from scitbx.lstbx import normal_eqns_solving
from smtbx.refinement import cgls


class gradient_problem(cgls.matrix_free_problem):
  """ One pass over the reflections for b, without the preconditioner blocks
  the conjugate gradients need and this does not. """

  def parameter_blocks(self, ls, max_block_size=24):
    return []


class kept_matrix_iterations(normal_eqns_solving.iterations):

  n_max_iterations = 20
  # the certificate: a full build whose own step is below this many of its s.u.
  convergence_as_shift_over_esd = 1e-2
  # SHELXL's DAMP, second argument: the whole step is scaled down to it
  max_shift_over_esd = 15
  mix = 1                 # steps remembered for the curvature correction
  drift = 1.5             # rms s.u. from the kept build
  overshoot = 1.9         # curvature ratio; the kept iteration diverges at 2
  overshoot_plain = 1.6   # the same without mixing
  overshoot_drift = 0.05  # rms s.u.: closer than this a new matrix is the old one
  overshoot_max = 10      # passes with an overshoot since the last build
  growth = 2.0
  stall = 0.5
  wr2_jump = 1.2
  grown = 0.1             # rms s.u.: growth after a mixed step left to the next
  gate = 0.5              # of the criterion
  left = 5.0              # of the criterion
  q_min = 0.3
  mix_on = 1.0            # rms s.u.: larger steps are neither mixed nor remembered
  mix_trust = 3.0         # max s.u. of a mixed step (or the plain one if larger)
  theta_min = 0.2
  gram_min = 1e-4
  max_refusals = 10
  # SHELXL's DAMP, first argument: the kept matrix's diagonal times 1 + this
  damping_value = 0.0
  plain_after = 2         # steps from a fresh matrix that grew, in a row
  verbose = False
  log = None

  def do(self):
    import numpy as np
    self.np = np
    ls = self.non_linear_ls.actual
    self.check_problem(ls)
    self.n_iterations = 0
    self.n_full_builds = 0
    self.n_gradient_passes = 0
    self.passes = []
    self.latest_step = None
    self.kept_su = None
    self.converged = False
    self.equations_damped = False
    crit = self.convergence_as_shift_over_esd
    overshoot = self.overshoot if self.mix else self.overshoot_plain
    vec = lambda: ls.parameter_vector().as_numpy_array().copy()
    # weights from a wrong scale factor make a matrix not worth keeping, so the
    # first full build takes the scale of an objective-only pass
    self.prepare_build()
    self.non_linear_ls.build_up(objective_only=True)
    kw = ls.scale_factor()
    kind, why = 'full', 'start'
    hist, kept_p, good = [], None, None
    halved = grown = over = bad_full_steps = 0
    last_mixed = plain = False
    last_kind = None
    lag_drift = self.overshoot_drift
    last_fmax = last_fm = None
    # passes that move nothing (refusals, rebuilds in place) are bounded too
    max_passes = 3*self.n_max_iterations + self.max_refusals + 2
    n_passes = 0
    while self.n_iterations < self.n_max_iterations and n_passes < max_passes:
      n_passes += 1
      bad = None
      try:
        P = self.full_pass(kw) if kind == 'full' else self.gradient_pass(kw)
        if not (math.isfinite(P.wr2) and np.isfinite(P.f).all()):
          bad = "not finite"
        elif good is not None and P.wr2 > self.wr2_jump*good.wr2:
          bad = "wR2 %.4f after %.4f" % (P.wr2, good.wr2)
      except RuntimeError as e:
        if 'external_interrupt' in str(e): raise
        bad = str(e)
      record = dict(kind=kind, why=why, k_weights=kw)
      if bad:
        if good is None:
          raise RuntimeError("the first pass of the kept-matrix refinement "
                             "failed: %s" % bad)
        record['refused'] = bad
        self.passes.append(record)
        self.say(record)
        halved = halved + 1 if good.fresh else 0
        if halved > self.max_refusals or why == 'refused':
          # the build at the good point itself failed: so would the next
          ls.apply_shifts(flex.double(good.p - vec()))
          break
        hist = hist[-1:] if good.fresh else []
        if good.fresh:
          ls.apply_shifts(flex.double(good.p + good.step*0.5**halved - vec()))
          kw, why = good.k, 'refused, half the step'
        else:
          ls.apply_shifts(flex.double(good.p - vec()))
          kw, kind, why = good.kw, 'full', 'refused'
        continue
      halved = 0
      p = vec()
      if kind == 'full':
        kept_p = p
      su = self.kept_su
      rms = lambda x: float(np.sqrt(((x/su)**2).mean()))
      f, b = P.f, P.b
      if good is not None and rms(p - good.p) > self.mix_on:
        hist = []
      hist = hist[-max(self.mix, 3):] + [(p, b)]
      rel = np.abs(f/su)
      fmax = float(rel.max())
      fm = float(math.sqrt(max(float(b.dot(f)), 0.)))
      record.update(wr2=P.wr2, f_max=fmax, f_rms=rms(f))
      self.passes.append(record)
      if kind == 'full' and fmax < crit:
        # the certificate: these equations, at these parameters, stay standing
        record['stop'] = 'certificate'
        self.say(record)
        self.converged = True
        break

      step, theta = f, np.empty(0)
      if rms(f) < self.mix_on:
        step, theta = self.mixed(f, b, hist)
        if why == 'overshoot' and kind == 'full' and theta.size:
          lag_drift = (10*lag_drift if theta[-1] > overshoot
                       else self.overshoot_drift)
        extra = (step - f)/su
        trust = max(self.mix_trust, fmax)
        if self.mix and np.abs(step/su).max() > trust:
          on = extra != 0
          room = np.maximum(trust - np.sign(extra[on])*(f/su)[on], 0)
          step = f + min(1., float((room/np.abs(extra[on])).min()))*(step - f)
      mixed_max = float(np.abs(step/su).max())
      step = self.scale_shifts(step, su)

      over = 0 if kind == 'full' else over + bool(theta.size
                                                   and theta[-1] > overshoot)
      q = (min(max(fmax/last_fmax, self.q_min), 0.95) if last_fmax
           else 0.95)
      left = q*(mixed_max if self.mix and theta.size else fmax/(1 - q))
      away = rms(p + step - kept_p)
      next_kind, why, in_place = 'gradient', '', False
      grown = grown + 1 if last_fm and fm > self.growth*last_fm else 0
      if kind != 'full' and grown > (last_mixed and rms(f) < self.grown):
        next_kind, why, in_place = 'full', 'growth', True
      elif (kind != 'full' and last_fm and rms(f) > self.mix_on
            and fm > self.stall*last_fm):
        next_kind, why, in_place = 'full', 'stall', True
      elif self.drift and away > self.drift:
        next_kind, why = 'full', 'drift'
      elif (theta.size and theta[-1] > overshoot
            and (away > lag_drift or over >= self.overshoot_max)):
        next_kind, why = 'full', 'overshoot'
      elif q*fmax < self.gate*crit and left < self.left*crit:
        next_kind, why = 'full', 'gate'
      # a step from a fresh matrix that already grows is Gauss-Newton itself
      # oscillating, not the kept matrix aging: a gradient pass in between then
      # only adds a pass per cycle, so cycle as Gauss-Newton until full steps
      # shrink again
      if kind != 'full' and last_kind == 'full':
        bad_full_steps = bad_full_steps + 1 if in_place else 0
        plain = plain or bad_full_steps >= self.plain_after
      elif plain and kind == 'full' and last_kind == 'full' and last_fm \
           and fm < self.stall*last_fm:
        plain, bad_full_steps = False, 0
      if plain and next_kind == 'gradient':
        next_kind, why = 'full', 'plain'
      record.update(theta=[float(t) for t in theta], next=why or next_kind,
                    away=away)
      self.say(record)
      good = _point(p=p, k=P.k, kw=kw, wr2=P.wr2, step=step,
                    fresh=kind == 'full')
      last_fmax, last_fm, last_kind = fmax, fm, kind
      kind, last_mixed = next_kind, bool(self.mix and theta.size)
      if in_place:
        # the same point, with the same weights
        hist.pop()
        continue
      kw = P.k
      self.begin_cycle()
      ls.apply_shifts(flex.double(step))
      self.latest_step = flex.double(step)
      self.n_iterations += 1
      self.end_cycle()

    if not self.converged or self.equations_damped:
      # cycle limit, interrupt or refusals, or a certificate from damped
      # equations: the s.u. come from an undamped full build of the model the
      # run finished on
      self.full_pass(kw, solve=False)
      self.passes.append(dict(kind='full', why='closing'))
    # the covariance matrix describes these parameters and no others
    assert (self.parameters_of_equations == vec()).all(), \
      "kept-matrix refinement: the standing normal equations are not those " \
      "of the reported model"

  def full_pass(self, kw, solve=True):
    """ A full build at the current parameters, weighted with scale kw. """
    np = self.np
    ls = self.non_linear_ls.actual
    self.prepare_build()
    ls.overridden_scale_factor = kw
    self.non_linear_ls.build_up()
    self.n_full_builds += 1
    self.parameters_of_equations = ls.parameter_vector().as_numpy_array().copy()
    self.equations_damped = False
    if not solve:
      return None
    b = ls.step_equations().right_hand_side().as_numpy_array().copy()
    if self.damping_value:
      # DAMP as Gauss-Newton applies it: it is what holds a near-singular pair
      # (a disordered atom and its partner) from swinging cycle after cycle
      self.do_damping(self.damping_value)
      self.equations_damped = True
    self.non_linear_ls.solve()
    f = ls.step().as_numpy_array().copy()
    self.kept_su = flex.sqrt(self.non_linear_ls.covariance_matrix()
      .matrix_packed_u_diagonal()).as_numpy_array().copy()
    return _point(wr2=ls.wR2(), k=ls.scale_factor(), b=b, f=f)

  def gradient_pass(self, kw):
    """ b at the current parameters without the matrix, solved with the
    factor of the kept build. """
    ls = self.non_linear_ls.actual
    self.prepare_build()
    problem = gradient_problem(ls, kw)
    cgls.report_state(problem, ls)
    self.n_gradient_passes += 1
    b = problem.right_hand_side()
    f = ls.step_equations().solve_with_factor(b)
    # the floating origin is held by the restraint in the kept matrix, as
    # Gauss-Newton holds it, not projected out as cgls does: with a mask the
    # two end at different points
    return _point(wr2=ls.wR2(), k=problem.scale_factor,
                  b=b.as_numpy_array().copy(),
                  f=f.as_numpy_array().copy())

  def times(self, X):
    """ A X with the kept factor, column by column. """
    np = self.np
    equations = self.non_linear_ls.actual.step_equations()
    return np.column_stack([
      equations.normal_matrix_times(flex.double(x.copy())).as_numpy_array()
      for x in X.T])

  def ritz(self, hist, m):
    """ The curvature of b along the last m steps relative to the kept matrix:
    (theta, Z), Z orthonormal in that matrix. """
    np = self.np
    m = min(m, len(hist) - 1)
    if m < 1:
      return np.empty(0), None
    dP = np.column_stack([hist[-i][0] - hist[-i - 1][0] for i in range(1, m + 1)])
    Y = np.column_stack([hist[-i - 1][1] - hist[-i][1] for i in range(1, m + 1)])
    G = dP.T.dot(self.times(dP))
    d = 1/np.sqrt(G.diagonal())
    g, V = np.linalg.eigh(d[:, None]*G*d)
    keep = g > self.gram_min*g[-1]
    C = d[:, None]*V[:, keep]/np.sqrt(g[keep])
    T = C.T.dot(dP.T.dot(Y)).dot(C)
    theta, Q = np.linalg.eigh((T + T.T)/2)
    return theta, dP.dot(C.dot(Q))

  def mixed(self, f, b, hist):
    """ The step f = A^-1 b with A replaced by the measured curvature in the
    space of the remembered steps; a direction of negative curvature keeps its
    downhill sense. """
    np = self.np
    if not self.mix:
      return f, self.ritz(hist, 3)[0]
    theta, Z = self.ritz(hist, self.mix)
    if not theta.size:
      return f, theta
    c = Z.T.dot(b)
    return f + Z.dot(c*(1/np.maximum(np.abs(theta), self.theta_min) - 1)), theta

  def scale_shifts(self, step, su):
    """ Hold the largest shift/su to max_shift_over_esd, the whole step
    scaled, as DAMP does on the Gauss-Newton path. """
    if not self.max_shift_over_esd:
      return step
    ratio = self.np.abs(step/su)
    largest = float(ratio.max())
    if largest > self.max_shift_over_esd:
      scale = self.max_shift_over_esd/largest
      self.report_scaled_step(scale, largest, int(ratio.argmax()))
      return step*scale
    return step

  def check_problem(self, ls):
    """ The gradient pass accumulates with a separable scale factor, which a
    likelihood target has already absorbed into alpha. """
    if getattr(ls, 'ml_target', None) is not None:
      raise RuntimeError("the kept-matrix refinement has no maximum "
                         "likelihood target; use Gauss-Newton or CGLS-J")

  def say(self, record):
    if not self.verbose: return
    import sys
    out = self.log or sys.stdout
    print("kept matrix: %-8s %-24s %s" % (
      record['kind'], record.get('why', ''),
      ' '.join('%s=%s' % (k, ('%.3g' % v) if isinstance(v, float) else v)
               for k, v in record.items() if k not in ('kind', 'why', 'theta'))),
      file=out)

  # hooks for a caller that reports on each cycle, c.f. cgls_iterations
  def prepare_build(self): pass
  def begin_cycle(self): pass
  def end_cycle(self): pass
  def report_scaled_step(self, scale, largest, index): pass

  def __str__(self):
    return "Gauss-Newton with a kept normal matrix"


class _point(object):
  def __init__(self, **kw):
    self.__dict__.update(kw)
