#include "cellsight/ekf.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cellsight {
namespace {

void require(bool ok, const char* msg)
{
    if (!ok) {
        throw std::invalid_argument(msg);
    }
}

void require_finite(const Eigen::VectorXd& values, const char* name)
{
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        require(std::isfinite(values(i)), name);
    }
}

EkfState apply_correction(const EkfState& state,
                          const EkfCorrection& corr,
                          double R)
{
    EkfState next;
    // A real cell cannot hold less than 0% or more than 100% charge. Outside that
    // range the voltage table stays flat, so nothing would pull the estimate back.
    next.x.soc = std::clamp(state.x.soc + corr.K(0) * corr.innovation, 0.0, 1.0);
    next.x.v1 = state.x.v1 + corr.K(1) * corr.innovation;
    next.x.v2 = state.x.v2 + corr.K(2) * corr.innovation;

    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d A = I - corr.K * corr.H;
    const Eigen::Matrix3d P_upd =
        A * state.P * A.transpose() + corr.K * R * corr.K.transpose();
    next.P = 0.5 * (P_upd + P_upd.transpose());
    return next;
}

struct RcPartials {
    double a;        // dv_next / dv_prev = exp(-dt / tau)
    double dv_dsoc;  // dv_next / dsoc
};

RcPartials rc_partials(double r,
                       double c,
                       double dr_dsoc,
                       double dc_dsoc,
                       double v,
                       double i_a,
                       double dt_s)
{
    require(std::isfinite(r) && r > 0.0, "rc_r");
    require(std::isfinite(c) && c > 0.0, "rc_c");
    require(std::isfinite(dr_dsoc) && std::isfinite(dc_dsoc), "rc_deriv");

    const double tau = r * c;
    const double a = std::exp(-dt_s / tau);
    const double g = -std::expm1(-dt_s / tau);
    const double dtau_dsoc = dr_dsoc * c + r * dc_dsoc;
    const double da_dsoc = a * (dt_s / (tau * tau)) * dtau_dsoc;
    const double dv_dsoc = da_dsoc * (v - r * i_a) + dr_dsoc * g * i_a;
    return {a, dv_dsoc};
}

}  // namespace

Eigen::Matrix3d ekf_state_jacobian(const EcmParams& p,
                                   const EcmState& x,
                                   double i_a,
                                   double temp_c,
                                   double dt_s)
{
    require(std::isfinite(i_a), "current");
    require(std::isfinite(temp_c), "temp");
    require(std::isfinite(x.soc) && std::isfinite(x.v1) && std::isfinite(x.v2),
            "state");
    require(std::isfinite(dt_s) && dt_s > 0.0, "dt");

    const RcPartials rc1 = rc_partials(
        p.r1(x.soc, temp_c), p.c1(x.soc, temp_c),
        p.r1.d_dx(x.soc, temp_c), p.c1.d_dx(x.soc, temp_c),
        x.v1, i_a, dt_s);
    const RcPartials rc2 = rc_partials(
        p.r2(x.soc, temp_c), p.c2(x.soc, temp_c),
        p.r2.d_dx(x.soc, temp_c), p.c2.d_dx(x.soc, temp_c),
        x.v2, i_a, dt_s);

    Eigen::Matrix3d F = Eigen::Matrix3d::Zero();
    F(0, 0) = 1.0;
    F(1, 0) = rc1.dv_dsoc;
    F(1, 1) = rc1.a;
    F(2, 0) = rc2.dv_dsoc;
    F(2, 2) = rc2.a;
    return F;
}

EkfState ekf_predict(const EcmParams& p,
                     const EkfConfig& cfg,
                     const EkfState& state,
                     double i_a,
                     double temp_c,
                     double dt_s,
                     double cap_scale,
                     double r0_scale)
{
    require(state.P.allFinite(), "P");
    require(cfg.Q.allFinite(), "Q");

    EkfState next;
    next.x = ecm_step(p, state.x, i_a, temp_c, dt_s, cap_scale, r0_scale);

    const Eigen::Matrix3d F = ekf_state_jacobian(p, state.x, i_a, temp_c, dt_s);
    const Eigen::Matrix3d P_pred = F * state.P * F.transpose() + cfg.Q;
    next.P = 0.5 * (P_pred + P_pred.transpose());
    return next;
}

Eigen::RowVector3d ekf_measurement_jacobian(const EcmParams& p,
                                            const EcmState& x,
                                            double i_a,
                                            double temp_c,
                                            double r0_scale)
{
    require(std::isfinite(i_a), "current");
    require(std::isfinite(temp_c), "temp");
    require(std::isfinite(x.soc) && std::isfinite(x.v1) && std::isfinite(x.v2),
            "state");
    require(std::isfinite(r0_scale) && r0_scale > 0.0, "r0_scale");

    const double h0 = p.ocv.d_dx(x.soc, temp_c) -
                      p.r0.d_dx(x.soc, temp_c) * r0_scale * i_a;
    return Eigen::RowVector3d(h0, -1.0, -1.0);
}

EkfCorrection ekf_compute_gain(const EcmParams& p,
                               const EkfConfig& cfg,
                               const EkfState& state,
                               double i_a,
                               double temp_c,
                               double v_meas,
                               double cap_scale,
                               double r0_scale)
{
    require(std::isfinite(v_meas), "v_meas");
    require(state.P.allFinite(), "P");
    require(std::isfinite(cfg.R) && cfg.R > 0.0, "R");

    EkfCorrection out;
    out.v_pred = terminal_voltage(p, state.x, i_a, temp_c, cap_scale, r0_scale);
    out.innovation = v_meas - out.v_pred;
    out.H = ekf_measurement_jacobian(p, state.x, i_a, temp_c, r0_scale);

    const double S = (out.H * state.P * out.H.transpose())(0, 0) + cfg.R;
    require(std::isfinite(S) && S > 0.0, "S");

    // K = [K_soc, K_v1, K_v2]^T
    out.K = (state.P * out.H.transpose()) / S;
    return out;
}

EkfState ekf_update(const EcmParams& p,
                    const EkfConfig& cfg,
                    const EkfState& state,
                    double i_a,
                    double temp_c,
                    double v_meas,
                    double cap_scale,
                    double r0_scale)
{
    const EkfCorrection corr = ekf_compute_gain(
        p, cfg, state, i_a, temp_c, v_meas, cap_scale, r0_scale);
    return apply_correction(state, corr, cfg.R);
}

EkfResult run_ekf(const EcmParams& p,
                  const EkfConfig& cfg,
                  const EkfState& init,
                  const Eigen::VectorXd& current_a,
                  const Eigen::VectorXd& temp_c,
                  const Eigen::VectorXd& voltage_v,
                  double dt_s,
                  double cap_scale,
                  double r0_scale)
{
    const Eigen::Index n_steps = current_a.size();
    require(n_steps > 0, "empty");
    require(temp_c.size() == n_steps && voltage_v.size() == n_steps, "length");
    require(std::isfinite(dt_s) && dt_s > 0.0, "dt");
    require(std::isfinite(cap_scale) && cap_scale > 0.0, "cap_scale");
    require(std::isfinite(r0_scale) && r0_scale > 0.0, "r0_scale");
    require(std::isfinite(init.x.soc) && std::isfinite(init.x.v1) &&
                std::isfinite(init.x.v2),
            "init_state");
    require(init.P.allFinite(), "P");
    require(cfg.Q.allFinite(), "Q");
    require(std::isfinite(cfg.R) && cfg.R > 0.0, "R");

    require_finite(current_a, "current");
    require_finite(temp_c, "temp");
    require_finite(voltage_v, "voltage");

    validate(p);

    EkfResult out;
    out.states.resize(n_steps, 3);
    out.p_diag.resize(n_steps, 3);
    out.voltage_pred.resize(n_steps);

    EkfState state = init;
    for (Eigen::Index k = 0; k < n_steps; ++k) {
        const double i_k = current_a(k);
        const double t_k = temp_c(k);
        const double v_k = voltage_v(k);

        const EkfCorrection corr = ekf_compute_gain(
            p, cfg, state, i_k, t_k, v_k, cap_scale, r0_scale);
        out.voltage_pred(k) = corr.v_pred;

        state = apply_correction(state, corr, cfg.R);
        out.states(k, 0) = state.x.soc;
        out.states(k, 1) = state.x.v1;
        out.states(k, 2) = state.x.v2;
        out.p_diag(k, 0) = state.P(0, 0);
        out.p_diag(k, 1) = state.P(1, 1);
        out.p_diag(k, 2) = state.P(2, 2);

        if (k + 1 < n_steps) {
            state = ekf_predict(p, cfg, state, i_k, t_k, dt_s,
                                cap_scale, r0_scale);
        }
    }

    out.final_state = state;
    return out;
}

}  // namespace cellsight
