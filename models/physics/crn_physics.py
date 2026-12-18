# CRN（Courtemanche 1998）离子模型的 21 状态右端 CRNPhysics、从网络状态读出物理状态的 PhysicalStateReadout，以及无监督路线用的初态锚点和物理残差损失。
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F


EPS = 1e-10
CONCENTRATION_FLOOR = 1e-12
EXP_LIMIT = 60.0


def norm_scales(device=None, dtype=torch.float64):
    return torch.tensor([150.] + [1.] * 15 + [15., 150., .0012, 2., 2.],
                        device=device, dtype=dtype)


def positive_extension(value):
    floor = CONCENTRATION_FLOOR
    denominator = 2. - (value / floor).clamp_max(1.)
    return torch.where(value >= floor, value, floor / denominator)


def removable_ratio(offset, numerator, denominator, limit):
    singular = offset.abs() < EPS
    safe_denominator = torch.where(singular, torch.ones_like(denominator), denominator)
    return torch.where(singular, torch.full_like(offset, limit), numerator / safe_denominator)


def _stage_diagnostics(states, reactions):
    """Detached statistics of the actual evaluated states and kinetic stages."""
    with torch.no_grad():
        concentrations = [state[..., [16, 17, 18, 19, 20]] for state in states]
        infs = [reaction[2] for reaction in reactions]
        taus = [reaction[3] + EPS for reaction in reactions]
        exponents = [value for reaction in reactions for value in reaction[1]]
        finite = torch.stack([torch.isfinite(value).all() for value in
                              (*states, *(reaction[0] for reaction in reactions), *infs, *taus, *exponents)]).all()
        kinetics_admissible = torch.stack([
            torch.isfinite(inf).all() & torch.isfinite(tau).all() &
            ((inf >= 0.) & (inf <= 1.)).all() & (tau > 0.).all()
            for inf, tau in zip(infs, taus)]).all()
        concentrations_positive = torch.stack([(value > 0.).all() for value in concentrations]).all()
        dtype = states[0].dtype
        return {
            'finite': finite,
            'kinetics_admissible': kinetics_admissible,
            'concentrations_positive': concentrations_positive,
            'physics_admissible': finite & kinetics_admissible & concentrations_positive,
            'minimum_tau_plus_eps': torch.stack([value.amin() for value in taus]).amin(),
            'minimum_gate_inf': torch.stack([value.amin() for value in infs]).amin(),
            'maximum_gate_inf': torch.stack([value.amax() for value in infs]).amax(),
            'minimum_concentration': torch.stack([value.amin() for value in concentrations]).amin(),
            'maximum_exponent': torch.stack([value.amax() for value in exponents]).amax(),
            'maximum_nonpositive_tau_fraction': torch.stack([
                (value <= 0.).to(dtype).mean() for value in taus]).amax(),
            'maximum_gate_inf_outside_unit_fraction': torch.stack([
                ((value < 0.) | (value > 1.)).to(dtype).mean() for value in infs]).amax(),
            'maximum_nonpositive_concentration_fraction': torch.stack([
                (value <= 0.).to(dtype).mean() for value in concentrations]).amax(),
            'maximum_concentration_below_floor_fraction': torch.stack([
                (value < CONCENTRATION_FLOOR).to(dtype).mean() for value in concentrations]).amax(),
            'maximum_exponent_above_60_fraction': torch.stack([
                torch.stack([(value > EXP_LIMIT).to(dtype).mean() for value in reaction[1]]).mean()
                for reaction in reactions]).amax(),
        }


def _merge_stage_diagnostics(*diagnostics):
    merged = {}
    for key in diagnostics[0]:
        values = torch.stack([item[key] for item in diagnostics])
        if values.dtype == torch.bool:
            merged[key] = values.all()
        elif key.startswith('minimum_'):
            merged[key] = values.amin()
        else:
            merged[key] = values.amax()
    return merged


def micro_map_defect(left21, right21, nodes, physical_lap, physics, dt_ms=.02):
    """Training-only split-map defect between two learned physical path points."""
    current = left21.float()
    voltage = current[..., 0]
    diffusion = torch.sparse.mm(physical_lap.to(voltage), voltage.transpose(0, 1)).transpose(0, 1)
    diffused = (voltage + dt_ms * diffusion).clamp(-100., 50.)
    selected = current[:, nodes]
    staged = torch.cat((diffused[:, nodes, None], selected[..., 1:]), dim=-1)
    mapped = physics.ionic_step(staged, dt_ms)
    defect = ((right21[:, nodes].double() - mapped.double())
              / (dt_ms * norm_scales(right21.device)))
    component = defect.square().mean(dim=(0, 1))
    parts = {'field_mse': component[[0, 18]].mean(),
             'gate_mse': component[1:16].mean(),
             'concentration_mse': component[[16, 17, 19, 20]].mean(),
             'component_mse': component,
             'max_abs_scaled_defect': defect.abs().max()}
    return parts['field_mse'] + parts['gate_mse'] + parts['concentration_mse'], parts


def exponential_midpoint_defect(left21, right21, nodes, physical_lap, physics, dt_ms=.02):
    """Training-only midpoint defect, distinct from the generator split map.

    Both prescribed fields are learned predictions. Ionic hidden-state updates
    use exponential gates and explicit midpoint concentrations; V/Ca instead
    satisfy a midpoint reaction/diffusion residual. No diffusion pre-step,
    voltage clipping, output projection, or deployment solver is introduced.
    Fractions in diagnostics are maxima over the actually evaluated stages;
    concentration statistics also include the companion output states.
    """
    left, right = left21.double(), right21.double()
    selected_left, selected_right = left[:, nodes], right[:, nodes]
    left_field, right_field = selected_left[..., [0, 18]], selected_right[..., [0, 18]]
    mapped, mapped_diagnostics = physics.companion_step(
        selected_left, right_field, dt_ms, return_diagnostics=True)
    midpoint, midpoint_diagnostics = physics.companion_step(
        selected_left, .5 * (left_field + right_field), .5 * dt_ms, return_diagnostics=True)
    middle_reaction = physics._reaction(midpoint, True, return_kinetics=True)
    middle_rhs = middle_reaction[0]
    middle_voltage = .5 * (left[..., 0] + right[..., 0])
    diffusion = torch.sparse.mm(physical_lap.to(middle_voltage), middle_voltage.transpose(0, 1)).transpose(0, 1)
    field_rhs = middle_rhs[..., [0, 18]] + torch.stack(
        (diffusion[:, nodes], torch.zeros_like(diffusion[:, nodes])), dim=-1)
    field_defect = (right_field - left_field) / dt_ms - field_rhs
    hidden_defect = (selected_right - mapped) / dt_ms
    defect = torch.cat((field_defect[..., :1], hidden_defect[..., 1:18],
                        field_defect[..., 1:2], hidden_defect[..., 19:]), dim=-1)
    defect = defect / norm_scales(right.device)
    component = defect.square().mean(dim=(0, 1))
    parts = {'field_mse': component[[0, 18]].mean(),
             'gate_mse': component[1:16].mean(),
             'concentration_mse': component[[16, 17, 19, 20]].mean(),
             'component_mse': component,
             'max_abs_scaled_defect': defect.abs().max()}
    diagnostics = _merge_stage_diagnostics(mapped_diagnostics, midpoint_diagnostics,
        _stage_diagnostics((midpoint, selected_right), (middle_reaction,)))
    loss = parts['field_mse'] + parts['gate_mse'] + parts['concentration_mse']
    with torch.no_grad():
        diagnostics['finite'] = (diagnostics['finite'] & torch.isfinite(diffusion).all() &
                                 torch.isfinite(defect).all() & torch.isfinite(component).all() &
                                 torch.isfinite(loss))
        diagnostics['physics_admissible'] = diagnostics['physics_admissible'] & diagnostics['finite']
    parts.update(diagnostics)
    return loss, parts


class CRNPhysics(nn.Module):
    """Generator CRN ionic RHS; no spatial diffusion or prediction clipping.

    Concentrations below 1e-12 use a C1 positive extension inside the RHS.
    exp(x) above x=60 uses its C1 linear continuation. Domain statistics expose
    both extensions; the original state, including observable V/Ca, is unchanged.
    """

    def __init__(self):
        super().__init__()
        values = [
            100., 8.3143, 310., 96.4867, 140., 5.4, 1.8,
            7.8, .09, .1652, .029411765, .12941176,
            .12375, .0006744375, .001131, 0.,
            .59933874, 10., 1.5,
            1600., .35, 87.5, 1.38, .1,
            .275, 30., 180.,
            .005, .00092, 15.,
            .05, .00238, .07, .0005,
            10., .8, 20100., 3.,
        ]
        self.register_buffer('params', torch.tensor(values, dtype=torch.float32).double())

    def forward(self, state, calcium_conductance_scale=None):
        return self._reaction(state, False, calcium_conductance_scale=calcium_conductance_scale)[0]

    def ionic_step(self, physical, dt_ms, calcium_conductance_scale=None):
        ionic = physical.double()
        coefficient = None if calcium_conductance_scale is None else calcium_conductance_scale.double()
        first = self(ionic, coefficient)
        second = self(ionic + .5 * dt_ms * first, coefficient)
        third = self(ionic + .5 * dt_ms * second, coefficient)
        fourth = self(ionic + dt_ms * third, coefficient)
        return (ionic + (dt_ms / 6.) * (first + 2. * second + 2. * third + fourth)).float()

    def companion_step(self, state21, next_field_phys, dt_ms, return_diagnostics=False):
        """Exponential midpoint step under linearly interpolated prescribed V/Ca.

        Gate coefficients, including Fn-dependent u/v, are frozen at the
        midpoint approximation; this is not an exact ionic flow. Concentration
        midpoint/end updates are explicit, with no positivity projection.
        The optional diagnostics cover both actual reaction stages and output.
        """
        current_gates = state21[..., 1:16]
        current_concentrations = state21[..., [16, 17, 19, 20]]
        current_field = state21[..., [0, 18]]
        first_rhs, first_exponents, first_inf, first_tau = self._reaction(
            state21, return_diagnostics, return_kinetics=True)
        half_gates = first_inf + (current_gates - first_inf) * torch.exp(-.5 * dt_ms / (first_tau + EPS))
        half_concentrations = current_concentrations + .5 * dt_ms * first_rhs[..., [16, 17, 19, 20]]
        half_field = .5 * (current_field + next_field_phys)
        midpoint = torch.cat((half_field[..., :1], half_gates, half_concentrations[..., :2],
                              half_field[..., 1:2], half_concentrations[..., 2:]), dim=-1)
        middle_rhs, middle_exponents, middle_inf, middle_tau = self._reaction(
            midpoint, return_diagnostics, return_kinetics=True)
        gates = middle_inf + (current_gates - middle_inf) * torch.exp(-dt_ms / (middle_tau + EPS))
        concentrations = current_concentrations + dt_ms * middle_rhs[..., [16, 17, 19, 20]]
        result = torch.cat((next_field_phys[..., :1], gates, concentrations[..., :2],
                            next_field_phys[..., 1:2], concentrations[..., 2:]), dim=-1)
        if return_diagnostics:
            diagnostics = _stage_diagnostics((state21, midpoint, result),
                ((first_rhs, first_exponents, first_inf, first_tau),
                 (middle_rhs, middle_exponents, middle_inf, middle_tau)))
            return result, diagnostics
        return result

    def domain_loss(self, state):
        concentrations = state[..., [16, 17, 18, 19, 20]]
        scales = norm_scales(state.device, state.dtype)[[16, 17, 18, 19, 20]]
        return F.relu((CONCENTRATION_FLOOR - concentrations) / scales).square().mean()

    def domain_statistics(self, state, calcium_conductance_scale=None):
        _, exponents = self._reaction(state, True, calcium_conductance_scale=calcium_conductance_scale)
        concentrations = state[..., [16, 17, 18, 19, 20]]
        return {
            'concentration_below_floor_fraction': (concentrations < CONCENTRATION_FLOOR).to(state.dtype).mean(),
            'minimum_concentration': concentrations.amin(),
            'exponent_above_60_fraction': torch.stack([(value > EXP_LIMIT).to(state.dtype).mean()
                                                       for value in exponents]).mean(),
            'maximum_exponent': torch.stack([value.amax() for value in exponents]).amax(),
        }

    def _reaction(self, state, collect_exponents, return_kinetics=False, calcium_conductance_scale=None):
        exponents = []

        def exp(value):
            if collect_exponents:
                exponents.append(value)
            capped = value.clamp_max(EXP_LIMIT)
            return capped.exp() * (1. + F.relu(value - EXP_LIMIT))

        def expm1(value):
            if collect_exponents:
                exponents.append(value)
            capped = value.clamp_max(EXP_LIMIT)
            return torch.expm1(capped) + capped.exp() * F.relu(value - EXP_LIMIT)

        Cm, R, T, Faraday, Na_o, K_o, Ca_o = self.params[:7].unbind()
        g_Na, g_K1, g_to, g_Kr, g_Ks = self.params[7:12].unbind()
        g_Ca_L, g_B_Na, g_B_Ca, g_B_K = self.params[12:16].unbind()
        i_NaK_max, Km_Na_i, Km_K_o = self.params[16:19].unbind()
        I_NaCa_max, gamma, K_mNa, K_mCa, K_sat = self.params[19:24].unbind()
        i_CaP_max, K_rel, tau_tr = self.params[24:27].unbind()
        I_up_max, K_up, Ca_up_max = self.params[27:30].unbind()
        CMDN_max, Km_CMDN, TRPN_max, Km_TRPN = self.params[30:34].unbind()
        CSQN_max, Km_CSQN, V_cell, K_Q1 = self.params[34:38].unbind()
        V, m, h, j, oa, oi, ua, ui, xr, xs, d, f, f_Ca, u, v, w, Na_i, K_i, Ca_i, Ca_up, Ca_rel = state.unbind(-1)
        Na_i, K_i, Ca_i, Ca_up, Ca_rel = (positive_extension(value)
                                         for value in (Na_i, K_i, Ca_i, Ca_up, Ca_rel))
        E_Na = (R * T / Faraday) * torch.log(Na_o / (Na_i + EPS))
        E_K = (R * T / Faraday) * torch.log(K_o / (K_i + EPS))
        E_Ca = (R * T / (2. * Faraday)) * torch.log(Ca_o / (Ca_i + EPS))

        offset = V + 47.13
        am = removable_ratio(offset, .32 * offset, -expm1(-.1 * offset) + EPS, 3.2)
        bm = .08 * exp(-V / 11.)
        ah = torch.where(V < -40., .135 * exp((V + 80.) / -6.8), torch.zeros_like(V))
        bh = torch.where(V < -40., 3.56 * exp(.079 * V) + 3.1e5 * exp(.35 * V),
                         1. / (.13 * (1. + exp((V + 10.66) / -11.1)) + EPS))
        aj_low = ((-1.2714e5 * exp(.2444 * V) - 3.474e-5 * exp(-.04391 * V)) * (V + 37.78))
        aj_low = aj_low / (1. + exp(.311 * (V + 79.23)) + EPS)
        aj = torch.where(V < -40., aj_low, torch.zeros_like(V))
        bj = torch.where(V < -40., .1212 * exp(-.01052 * V) / (1. + exp(-.1378 * (V + 40.14)) + EPS),
                         .3 * exp(-2.535e-7 * V) / (1. + exp(-.1 * (V + 32.)) + EPS))
        m_inf, tau_m = am / (am + bm + EPS), 1. / (am + bm + EPS)
        h_inf, tau_h = ah / (ah + bh + EPS), 1. / (ah + bh + EPS)
        j_inf, tau_j = aj / (aj + bj + EPS), 1. / (aj + bj + EPS)

        a_oa = .65 / (exp((V + 10.) / -8.5) + exp((V + 10. - 40.) / -59.) + EPS)
        b_oa = .65 / (2.5 + exp((V + 10. + 72.) / 17.) + EPS)
        oa_inf = 1. / (1. + exp((V + 10. + 10.47) / -17.54) + EPS)
        tau_oa = 1. / (a_oa + b_oa + EPS) / K_Q1
        a_oi = 1. / (18.53 + exp((V + 10. + 103.7) / 10.95) + EPS)
        b_oi = 1. / (35.56 + exp((V + 10. - 8.74) / -7.44) + EPS)
        oi_inf = 1. / (1. + exp((V + 10. + 33.1) / 5.3) + EPS)
        tau_oi = 1. / (a_oi + b_oi + EPS)
        g_Kur = .005 + .05 / (1. + exp((V - 15.) / -13.) + EPS)
        a_ua = .65 / (exp((V + 10.) / -8.5) + exp((V + 10. - 40.) / -59.) + EPS)
        b_ua = .65 / (2.5 + exp((V + 10. + 72.) / 17.) + EPS)
        ua_inf = 1. / (1. + exp((V + 10. + 20.3) / -9.6) + EPS)
        tau_ua = 1. / (a_ua + b_ua + EPS) / K_Q1
        a_ui = 1. / (21. + exp((V + 10. - 195.) / -28.) + EPS)
        b_ui = 1. / (exp((V + 10. - 168.) / -16.) + EPS)
        ui_inf = 1. / (1. + exp((V + 10. - 109.45) / 27.48) + EPS)
        tau_ui = 1. / (a_ui + b_ui + EPS)

        offset = V + 14.1
        a_xr = removable_ratio(offset, .0003 * offset, -expm1(offset / -5.) + EPS, .0015)
        offset = V - 3.3328
        b_xr = removable_ratio(offset, .000073898 * offset, expm1(offset / 5.1237) + EPS, .00037836118)
        xr_inf = 1. / (1. + exp((V + 14.1) / -6.5) + EPS)
        tau_xr = 1. / (a_xr + b_xr + EPS)
        offset = V - 19.9
        a_xs = removable_ratio(offset, .00004 * offset, -expm1(offset / -17.) + EPS, .00068)
        b_xs = removable_ratio(offset, .000035 * offset, expm1(offset / 9.) + EPS, .000315)
        xs_inf = torch.sqrt(1. / (1. + exp((V - 19.9) / -12.7) + EPS))
        tau_xs = .5 / (a_xs + b_xs + EPS)
        d_inf = 1. / (1. + exp((V + 10.) / -8.) + EPS)
        offset = V + 10.
        tau_d_limit = 4.579 / (1. + exp(offset / -6.24) + EPS)
        singular = offset.abs() < EPS
        denominator = .035 * offset * (1. + exp(offset / -6.24)) + EPS
        denominator = torch.where(singular, torch.ones_like(denominator), denominator)
        tau_d = torch.where(singular, tau_d_limit, -expm1(offset / -6.24) / denominator)
        f_inf = exp(-(V + 28.) / 6.9) / (1. + exp(-(V + 28.) / 6.9) + EPS)
        tau_f = 9. / (.0197 * exp(-.0337 ** 2 * (V + 10.) ** 2) + .02 + EPS)
        fCa_inf, tau_fCa = 1. / (1. + Ca_i / (.00035 + EPS) + EPS), 2.

        i_Na = Cm * g_Na * m ** 3 * h * j * (V - E_Na)
        i_K1 = Cm * g_K1 * (V - E_K) / (1. + exp(.07 * (V + 80.)) + EPS)
        i_to = Cm * g_to * oa ** 3 * oi * (V - E_K)
        i_Kur = Cm * g_Kur * ua ** 3 * ui * (V - E_K)
        i_Kr = Cm * g_Kr * xr * (V - E_K) / (1. + exp((V + 15.) / 22.4) + EPS)
        i_Ks = Cm * g_Ks * xs ** 2 * (V - E_K)
        i_CaL = Cm * g_Ca_L * d * f * f_Ca * (V - E_Ca)
        if calcium_conductance_scale is not None:
            i_CaL = i_CaL * calcium_conductance_scale
        i_BNa, i_BCa = Cm * g_B_Na * (V - E_Na), Cm * g_B_Ca * (V - E_Ca)
        i_BK = Cm * g_B_K * (V - E_K)
        sigma = (exp(Na_o / 67.3) - 1.) / 7.
        f_NaK = 1. / (1. + .1245 * exp(-.1 * V * Faraday / (R * T))
                      + .0365 * sigma * exp(-V * Faraday / (R * T)) + EPS)
        i_NaK = Cm * i_NaK_max * f_NaK / (1. + (Km_Na_i / (Na_i + EPS)) ** 1.5 + EPS)
        i_NaK = i_NaK * K_o / (Km_K_o + K_o + EPS)
        exchange_exp = exp((gamma - 1.) * V * Faraday / (R * T))
        i_NaCa = Cm * I_NaCa_max * (exp(gamma * V * Faraday / (R * T)) * Na_i ** 3 * Ca_o
                                   - exchange_exp * Na_o ** 3 * Ca_i)
        i_NaCa = i_NaCa / ((K_mNa ** 3 + Na_o ** 3) * (K_mCa + Ca_o)
                           * (1. + K_sat * exchange_exp) + EPS)
        i_CaP = Cm * i_CaP_max * Ca_i / (.0005 + Ca_i + EPS)
        i_rel = K_rel * u ** 2 * v * w * (Ca_rel - Ca_i)
        i_tr = (Ca_up - Ca_rel) / (tau_tr + EPS)
        i_up = I_up_max / (1. + K_up / (Ca_i + EPS) + EPS)
        i_upL = I_up_max * Ca_up / (Ca_up_max + EPS)
        V_i, V_rel, V_up = V_cell * .68, .0048 * V_cell, .0552 * V_cell
        B2 = 1. + TRPN_max * Km_TRPN / ((Ca_i + Km_TRPN) ** 2 + EPS)
        B2 = B2 + CMDN_max * Km_CMDN / ((Ca_i + Km_CMDN) ** 2 + EPS)
        Fn = 1e3 * (1e-15 * V_rel * i_rel - (1e-15 / (2. * Faraday)) * (.5 * i_CaL - .2 * i_NaCa))
        B1 = (2. * i_NaCa - (i_CaP + i_CaL + i_BCa)) / (2. * V_i * Faraday + EPS)
        B1 = B1 + (V_up * (i_upL - i_up) + i_rel * V_rel) / (V_i + EPS)
        u_inf = 1. / (1. + exp(-(Fn - 3.4175e-13) / 1.367e-15) + EPS)
        tau_u = 8.
        tau_v = 1.91 + 2.09 / (1. + exp(-(Fn - 3.4175e-13) / 1.367e-15) + EPS)
        v_inf = 1. - 1. / (1. + exp(-(Fn - 6.835e-14) / 1.367e-15) + EPS)
        offset = V - 7.9
        tau_w = removable_ratio(offset, -6. * expm1(-offset / 5.),
                               (1. + .3 * exp(-offset / 5.)) * offset + EPS, 6. * .2 / 1.3)
        w_inf = 1. - 1. / (1. + exp(-(V - 40.) / 17.) + EPS)
        I_total = i_Na + i_K1 + i_to + i_Kur + i_Kr + i_Ks + i_CaL + i_BNa + i_BCa
        I_total = I_total + i_NaK + i_NaCa + i_CaP + i_BK
        derivatives = (
            -I_total / Cm,
            (m_inf - m) / (tau_m + EPS), (h_inf - h) / (tau_h + EPS),
            (j_inf - j) / (tau_j + EPS), (oa_inf - oa) / (tau_oa + EPS),
            (oi_inf - oi) / (tau_oi + EPS), (ua_inf - ua) / (tau_ua + EPS),
            (ui_inf - ui) / (tau_ui + EPS), (xr_inf - xr) / (tau_xr + EPS),
            (xs_inf - xs) / (tau_xs + EPS), (d_inf - d) / (tau_d + EPS),
            (f_inf - f) / (tau_f + EPS), (fCa_inf - f_Ca) / (tau_fCa + EPS),
            (u_inf - u) / (tau_u + EPS), (v_inf - v) / (tau_v + EPS),
            (w_inf - w) / (tau_w + EPS),
            (-3. * i_NaK - 3. * i_NaCa - i_BNa - i_Na) / (V_i * Faraday + EPS),
            (2. * i_NaK - i_K1 - i_to - i_Kur - i_Kr - i_Ks - i_BK) / (V_i * Faraday + EPS),
            B1 / (B2 + EPS),
            i_up - (i_upL + i_tr * V_rel / (V_up + EPS)),
            (i_tr - i_rel) / (1. + CSQN_max * Km_CSQN / ((Ca_rel + Km_CSQN) ** 2 + EPS) + EPS),
        )
        rhs = torch.stack(derivatives, dim=-1)
        if return_kinetics:
            gate_inf = torch.stack((m_inf, h_inf, j_inf, oa_inf, oi_inf, ua_inf, ui_inf, xr_inf,
                                    xs_inf, d_inf, f_inf, fCa_inf, u_inf, v_inf, w_inf), dim=-1)
            gate_tau = torch.stack((tau_m, tau_h, tau_j, tau_oa, tau_oi, tau_ua, tau_ui, tau_xr,
                                    tau_xs, tau_d, tau_f, torch.full_like(V, tau_fCa),
                                    torch.full_like(V, tau_u), tau_v, tau_w), dim=-1)
            return rhs, exponents, gate_inf, gate_tau
        return rhs, exponents


class CoupledCRNStep(nn.Module):
    """Generator-style split step with physical V/Ca and learned h/H feedback.

    physical_lap includes D=.08, as in load_physical_graph.
    q is [N,21]; state is the Pure packed tensor for one case. Diffusion and
    its original V clip precede ionic RK4. The closure factor and explicit
    h/H rates use these diffused fields and the old learned states; the
    factor stays fixed within the ionic stages without detaching its graph.
    Ionic stages are float64 and physical endpoints are float32. h/H use
    Euler, so this is a coupled splitting approximation, not joint RK4.
    A zero closure gives this port's base CRN step, not the original Pure ODE.
    """

    def __init__(self, physics=None):
        super().__init__()
        self.physics = CRNPhysics() if physics is None else physics

    def forward(self, ode, state, q, coords, adjacency, physical_lap, dt_ms, closure_head):
        current = q.float()
        voltage = current[:, :1]
        diffused = (voltage + dt_ms * torch.sparse.mm(physical_lap.to(dtype=voltage.dtype), voltage)).clamp(-100., 50.)
        physical = torch.cat((diffused, current[:, 1:]), dim=-1)
        scale = state.new_tensor([150., .0012])
        minimum = state.new_tensor([-100., 0.])
        field = ((physical[:, [0, 18]].to(state) - minimum) / scale).unsqueeze(0)
        local = state[:, :ode.node_count, 2:]
        memory = ode.global_state(state)
        staged = ode.pack(torch.cat((field, local), dim=-1), memory)
        tangent = ode.rhs(staged, coords, adjacency)
        local_next = local + dt_ms * tangent[:, :ode.node_count, 2:]
        memory_next = memory + dt_ms * ode.global_state(tangent)
        regional = (field.new_zeros(*field.shape[:-1], ode.memory_dim) if ode.memory_mode == 'none'
                    else memory.index_select(1, ode.region_index))
        factor = 1. + .1 * closure_head(torch.cat((field, local, regional), dim=-1)).tanh()[0, :, 0]
        next_q = self.physics.ionic_step(physical, dt_ms, factor)
        next_field = ((next_q[:, [0, 18]].to(state) - minimum) / scale).unsqueeze(0)
        next_state = ode.pack(torch.cat((next_field, local_next), dim=-1), memory_next)
        return next_state, next_q, factor


class PhysicalStateReadout(nn.Module):
    """Decode physical ions without relabelling learned h/H as CRN gates."""

    def __init__(self, ode, dictionary_states):
        super().__init__()
        dictionary = torch.as_tensor(dictionary_states, dtype=torch.float64).reshape(-1, 21)
        means = dictionary.mean(0)
        self.register_buffer('concentration_scale', means[[16, 17, 19, 20]].float())
        self.head = nn.Sequential(nn.Linear(2 + ode.width + ode.memory_dim, 64), nn.SiLU(), nn.Linear(64, 19))
        nn.init.zeros_(self.head[-1].weight)
        with torch.no_grad():
            self.head[-1].bias[:15].copy_(torch.logit(means[1:16].clamp(1e-6, 1. - 1e-6)).float())
            self.head[-1].bias[15:].fill_(float(torch.log(torch.expm1(torch.tensor(1.)))))
        self.to(device=ode.field_rate_scale.device, dtype=ode.field_rate_scale.dtype)

    def forward(self, state, ode, return_logits=False):
        field = ode.field(state)
        local = state[..., :ode.node_count, 2:]
        if ode.memory_mode == 'none':
            memory = field.new_zeros(*field.shape[:-1], ode.memory_dim)
        else:
            memory = ode.global_state(state).index_select(-2, ode.region_index)
        raw = self.head(torch.cat((field, local, memory), dim=-1))
        gates = raw[..., :15].sigmoid()
        concentrations = F.softplus(raw[..., 15:]) * self.concentration_scale
        voltage = field[..., :1] * 150. - 100.
        calcium = field[..., 1:2] * .0012
        physical = torch.cat((voltage, gates, concentrations[..., :2], calcium, concentrations[..., 2:]), dim=-1)
        if return_logits:
            return physical, raw[..., :15]
        return physical


def ionic_anchor(dictionary, history, scaler):
    observed = scaler.decode(history[0, 0].detach().cpu().numpy())
    scale = np.array([150., .0012])
    _, nearest = cKDTree(dictionary["observed_keys"] / scale).query(observed / scale)
    return torch.as_tensor(dictionary["full_state"][nearest], device=history.device, dtype=history.dtype)


def anchor_loss(model, head, history, reference, nodes, fixed_state=None, gate_loss="mse"):
    state = model.initial_state(history[:, :1]) if fixed_state is None else fixed_state
    lifted, logits = head(state, model, return_logits=True)
    lifted = lifted[0].index_select(0, nodes)
    target = reference.index_select(0, nodes)
    error = (lifted - target) / norm_scales(lifted.device, lifted.dtype)
    if gate_loss == "bce":
        gates = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[0].index_select(0, nodes), target[:, 1:16])
        concentrations = error[:, [16, 17, 19, 20]].square().mean()
        return (15 * gates + 4 * concentrations) / 19
    return error[:, [index for index in range(21) if index not in (0, 18)]].square().mean()


def physical_terms(model, head, crn, state, data, nodes, create_graph=True):
    tangent = model.rhs(state, data["coords"], data["adjacency"])
    lifted, derivative = torch.autograd.functional.jvp(
        lambda value: head(value, model), state, tangent, create_graph=create_graph)
    selected = lifted[0].index_select(0, nodes).double()
    actual = derivative[0].index_select(0, nodes).double()
    reaction = crn(selected)
    voltage = lifted[0, :, 0:1]
    diffusion = torch.sparse.mm(data["physical_laplacian"].to(voltage.dtype), voltage)
    spatial = torch.zeros_like(reaction)
    spatial[:, 0] = diffusion.index_select(0, nodes)[:, 0].double()
    residual = (actual - reaction - spatial) / norm_scales(selected.device)
    robust = torch.log1p((10. * residual).square()).mean()
    domain = crn.domain_loss(selected)
    stats = {name: float(value.detach()) for name, value in crn.domain_statistics(selected).items()}
    return robust, domain, {**stats, "scaled_residual_rms": float(residual.detach().square().mean().sqrt())}


def load_physical_graph(path, device):
    with np.load(path) as graph:
        neighbors = graph["neighbors"]
    count = len(neighbors)
    rows = np.repeat(np.arange(count), neighbors.shape[1])
    indices = torch.from_numpy(np.stack((np.r_[rows, np.arange(count)],
                                        np.r_[neighbors.ravel(), np.arange(count)]))).to(device)
    values = torch.from_numpy(np.r_[np.full(len(rows), .08, dtype=np.float32),
                                    np.full(count, -.08 * neighbors.shape[1], dtype=np.float32)]).to(device)
    return torch.sparse_coo_tensor(indices, values, (count, count), device=device).coalesce()
