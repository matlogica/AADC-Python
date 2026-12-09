"""A small 0-D cardiovascular right-hand side, in the shape of a physiological
ODE model. A helper, not an example: the leading underscore keeps
tools/build_snippets.py from running it as one (it is listed, not run).

It keeps the constructs such right-hand sides use, which are the ones a
forward-Jacobian kernel has to get right:

* a cardiac PHASE state read through ``aadc.math.floor`` (``t_c = chi -
  floor(chi / T) * T``), then ``cos`` of it -- the elastance drive;
* ``aadc.iif`` on a comparison (systole vs diastole);
* ``aadc.math.max`` valves (open / closed), i.e. kinks;
* one state (the phase) every chamber reads -- a dense column of J -- and a
  chain of vessel segments -- a banded block.

States ``y``: ``chi`` (phase), ``V_lv``, ``V_ao``, ``V_seg[0..n_seg-1]``,
``V_ven``. Parameters ``p``: ``[T, E_max, R_sys]``; the rest are literals.
``rhs(y, p)`` returns ``dy/dt`` as a list of the same length. It is plain
arithmetic, so it records on AADC and runs on floats alike. Shared by the
forward-Jacobian chapter example and the tutorial notebooks.
"""

import aadc

E_MIN, V0, C_AO, C_SEG, C_VEN = 0.05, 10.0, 1.5, 0.8, 30.0
R_AV, R_MV, R_SEG = 0.01, 0.02, 0.05
T_SYS = 0.3
PARAMS = [1.0, 2.5, 1.0]   # t_cyc, e_max, r_sys


def n_states(n_seg):
    return 4 + n_seg


def rhs(y, p):
    """dy/dt for the state list ``y`` and the parameter list ``p``."""
    t_cyc, e_max, r_sys = p
    chi, v_lv, v_ao = y[0], y[1], y[2]
    v_seg = y[3:-1]
    v_ven = y[-1]
    # Cardiac phase in [0, t_cyc): floor is RECORDED (aadc.math.floor), so a
    # replay at another chi re-evaluates it rather than reading a frozen value.
    t_c = chi - aadc.math.floor(chi / t_cyc) * t_cyc
    drive = 0.5 * (1.0 - aadc.math.cos(2.0 * 3.141592653589793 * t_c / T_SYS))
    e = aadc.iif(t_c <= T_SYS, drive, 0.0)            # systole / diastole
    p_lv = (E_MIN + (e_max - E_MIN) * e) * (v_lv - V0)
    p_ao = v_ao / C_AO
    p_ven = v_ven / C_VEN
    q_av = aadc.math.max(p_lv - p_ao, 0.0) / R_AV     # aortic valve
    q_mv = aadc.math.max(p_ven - p_lv, 0.0) / R_MV    # mitral valve
    # Vessel chain: aorta -> seg[0] -> ... -> seg[n-1] -> veins.
    p_prev = p_ao
    q_in = []
    for v in v_seg:
        p_i = v / C_SEG
        q_in.append((p_prev - p_i) / R_SEG)
        p_prev = p_i
    q_out = (p_prev - p_ven) / r_sys
    # dchi/dt = 1/T: active through the parameter, so it marks as an output
    # like every other rate (and is 1.0 at the default T).
    dy = [1.0 / t_cyc, q_mv - q_av, q_av - (q_in[0] if q_in else q_out)]
    for i in range(len(v_seg)):
        nxt = q_in[i + 1] if i + 1 < len(v_seg) else q_out
        dy.append(q_in[i] - nxt)
    dy.append(q_out - q_mv)
    return dy


def point(n_seg, chi=0.1):
    """A plausible state vector (systole when chi=0.1, diastole when chi=0.5)."""
    return [chi, 120.0, 90.0] + [40.0 + 2.0 * i for i in range(n_seg)] + [300.0]
