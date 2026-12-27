"""What a user would tell an agent about each physics target: the quantity, the inputs and a few expectations.

No formulas. Every target takes inputs in the unit cube; ``u1, u2, ...`` are the columns of ``X``.
'log' means that the physical parameter is ``lo * (hi / lo) ** u``, 'linear' that it is ``lo + u * (hi - lo)``.
"""

DESCRIPTIONS = {
    'resonance_xsec': """
Quantity: log10 of the cross-section for pp -> mediator -> dark matter pair (invisible) at a 13 TeV proton-proton
collider, in a simplified dark-matter model with an s-channel mediator that couples to quarks and to dark matter.
Inputs (4):
  u1: mediator mass M, 200 GeV to 5 TeV, log
  u2: dark-matter mass m, 10 GeV to 2.5 TeV, log
  u3: mediator coupling to quarks g_q, 0.05 to 1, linear
  u4: mediator coupling to dark matter g_chi, 0.1 to 1.5, linear
What I expect: the cross-section varies over many orders of magnitude, mostly because the parton luminosity falls
steeply with the mediator mass. The mediator can only decay to dark matter if M > 2 m; below that there is only a
strongly suppressed off-shell contribution. The mediator also decays to quarks, so a branching ratio enters.
""",
    'dilepton_spectrum': """
Quantity: log10 of the differential cross-section d sigma / d m_ll for pp -> lepton pair at 13 TeV, with a Z' boson
that interferes with the Standard Model continuum.
Inputs (4):
  u1: dilepton invariant mass m_ll, 500 GeV to 5 TeV, log
  u2: Z' mass M, 1 TeV to 4.5 TeV, linear
  u3: Z' coupling g, 0.1 to 1, linear
  u4: extra (invisible) width of the Z', as a multiple of its width to visible particles, 0 to 3, linear
What I expect: a resonance peak where m_ll is at the Z' mass, with a relative width between half a percent and about
ten percent that grows with the coupling squared and with the extra width, and an interference dip below the peak.
All of this sits on a continuum that falls steeply with m_ll.
""",
    'jet_spectrum': """
Quantity: log10 of the inclusive jet cross-section d sigma / d p_T d y at a 13 TeV proton-proton collider.
Inputs (4):
  u1: jet transverse momentum p_T, 50 GeV to 2 TeV, log
  u2: jet rapidity as a fraction of its upper limit; the limit is 3 or the kinematic limit for that p_T,
      whichever is smaller
  u3: the strong coupling alpha_s(M_Z), 0.110 to 0.125, linear
  u4: renormalisation scale divided by p_T, 0.5 to 2, log
What I expect: close to a power law in p_T over most of the range, with a steep fall towards the kinematic limit
at large rapidity and large p_T. The dependence on alpha_s and on the scale is mild and comes from the running
coupling and a K-factor.
""",
    'oscillation_probability': """
Quantity: the neutrino oscillation probability P(nu_mu -> nu_e) at a baseline of 1300 km in matter of constant
density (three flavours, the solar parameters fixed).
Inputs (5):
  u1: neutrino energy E, 0.3 to 6 GeV, log
  u2: theta_23, 0.67 to 0.90 rad, linear
  u3: theta_13, 0.13 to 0.17 rad, linear
  u4: delta_CP, 0 to 2 pi, linear
  u5: Delta m^2_31, 2.3e-3 to 2.7e-3 eV^2, linear
What I expect: oscillations in the energy that get faster towards low energies, a value between 0 and about 0.1.
""",
    'branching_ratio': """
Quantity: the invisible branching ratio of a Higgs-like scalar S, which decays to Standard Model fermions (b, tau,
top), to W bosons, to gluons, and to a pair of dark fermions (the invisible channel).
Inputs (5):
  u1: scalar mass m_S, 20 GeV to 1 TeV, log
  u2: a common scale factor for the couplings to fermions kappa_f, 0.1 to 2, linear
  u3: a scale factor for the coupling to vector bosons kappa_V, 0.1 to 2, linear
  u4: coupling to the dark fermion g_chi, 0.01 to 0.3, linear
  u5: dark fermion mass m_chi, 5 to 400 GeV, log
What I expect: a number between 0 and 1, which is zero where the decay to dark fermions is kinematically closed.
The other channels open at their own thresholds.
""",
    'loop_decay_width': """
Quantity: log10 of the partial width of a scalar S into two photons, which is loop-induced: W loop, top loop, and
the loop of a new heavy charged fermion.
Inputs (4):
  u1: scalar mass m_S, 50 GeV to 1 TeV, log
  u2: scale factor of the top coupling c_t, -2 to 2, linear
  u3: scale factor of the W coupling c_V, 0 to 2, linear
  u4: mass of the new charged fermion m_F, 100 to 600 GeV, log
What I expect: the three loop amplitudes interfere, so there can be deep valleys where they cancel, and something
happens where the scalar mass crosses twice the mass of a particle in the loop.
""",
    'relic_density': """
Quantity: log10 of the dark-matter relic density Omega h^2 from thermal freeze-out. The dark matter annihilates
through an s-channel mediator, and into pairs of mediators where that is kinematically open.
Inputs (4):
  u1: dark-matter mass m, 10 GeV to 1 TeV, log
  u2: mediator mass m_A, 20 GeV to 2 TeV, log
  u3: coupling g, 0.05 to 2, log
  u4: mediator width divided by mediator mass, 0.005 to 0.1, log
What I expect: several orders of magnitude of variation, with a deep and narrow resonance region.
""",
    'neutralino_mass': """
Quantity: the mass of the lightest neutralino of the MSSM in GeV, at tree level (the smallest absolute eigenvalue
of the 4 x 4 neutralino mass matrix).
Inputs (4):
  u1: bino mass parameter M_1, 50 GeV to 1 TeV, log
  u2: wino mass parameter M_2, 100 GeV to 1 TeV, log
  u3: higgsino mass parameter mu, 100 GeV to 1 TeV, log
  u4: tan beta, 2 to 50, linear
What I expect: mostly smooth, with a weak dependence on tan beta.
""",
    'eft_signal_strength': """
Quantity: a Higgs signal strength mu = (sigma x BR) / (sigma x BR)_SM in an effective field theory, for one
production mode and one decay channel out of three.
Inputs (6): six Wilson coefficients, c_i = 2 u_i - 1, each between -1 and 1.
What I expect: smooth. The production cross-section and each partial width come from squared amplitudes with
linear and quadratic terms in the coefficients, and all coefficients enter all of them.
""",
    'signal_yield_mc': """
Quantity: log10 of the expected number of signal events in a search region at the LHC, for pair production of a
heavy particle that decays to a lighter invisible particle plus visible particles. It is estimated from a Monte
Carlo simulation with 10 000 events per parameter point, so it is noisy; the noise is given to the learner.
Inputs (4):
  u1: parent mass m_1, 300 GeV to 1.5 TeV, linear
  u2: daughter mass divided by parent mass, 0 to 0.97, linear
  u3: branching ratio b of the parent into the visible channel, 0.05 to 1, linear
  u4: jet-energy-scale nuisance parameter, -2 to 2 standard deviations, linear
What I expect: the production cross-section falls steeply with the parent mass. The selection efficiency turns on
with the mass splitting between parent and daughter and is small for compressed spectra. Both parents decay, so
the branching ratio enters up to second order.
""",
    'global_fit_loglike': """
Quantity: the total log-likelihood of a toy global fit of a dark-matter model, which saturates smoothly at -40
for very bad points.
Inputs (10):
  u1: dark-matter mass m, 100 GeV to 2 TeV, log
  u2: coupling g, 0.1 to 2, linear
  u3: coupling lambda, 0 to 1, linear
  u4: top mass, 170.6 to 174.8 GeV, linear
  u5: alpha_s, 0.115 to 0.121, linear
  u6: luminosity nuisance, -3 to 3 standard deviations, linear
  u7, u8: two background nuisances, -3 to 3 standard deviations, linear
  u9: signal efficiency nuisance, -3 to 3 standard deviations, linear
  u10: local dark-matter density, 0.2 to 0.6 GeV/cm^3, linear
What I expect: a sum of terms: Poisson likelihoods of three LHC search regions (signal on top of background), the
relic density as an upper limit, a direct-detection limit, a precision observable like the W mass, and Gaussian
constraints on the nuisance parameters, which also enter the predictions.
""",
}
