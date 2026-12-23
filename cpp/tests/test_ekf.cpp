#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cellsight/ekf.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using cellsight::EcmParams;
using cellsight::EcmState;
using cellsight::EkfConfig;
using cellsight::EkfCorrection;
using cellsight::EkfResult;
using cellsight::EkfState;
using cellsight::Lut2D;
using cellsight::ecm_step;
using cellsight::ekf_compute_gain;
using cellsight::ekf_measurement_jacobian;
using cellsight::ekf_predict;
using cellsight::ekf_state_jacobian;
using cellsight::ekf_update;
using cellsight::run_ekf;
using cellsight::terminal_voltage;

namespace {

// Cell with non-constant SOC- and temperature-dependent tables so every
// off-diagonal Jacobian term (including d(v_i)/d(soc)) is non-zero.
EcmParams make_nonlinear_cell()
{
    const std::vector<double> soc = {0.0, 0.25, 0.5, 0.75, 1.0};
    const std::vector<double> temp = {0.0, 25.0, 45.0};

    Eigen::MatrixXd ocv(5, 3);
    ocv << 3.00, 3.05, 3.08,
           3.52, 3.55, 3.57,
           3.72, 3.74, 3.76,
           3.95, 3.97, 3.98,
           4.18, 4.20, 4.21;

    Eigen::MatrixXd r0(5, 3);
    r0 << 0.055, 0.032, 0.024,
          0.042, 0.024, 0.018,
          0.036, 0.020, 0.015,
          0.038, 0.021, 0.016,
          0.044, 0.025, 0.019;

    Eigen::MatrixXd r1(5, 3);
    r1 << 0.028, 0.016, 0.012,
          0.020, 0.012, 0.009,
          0.016, 0.010, 0.008,
          0.018, 0.011, 0.009,
          0.024, 0.014, 0.011;

    Eigen::MatrixXd c1(5, 3);
    c1 << 900.0,  1100.0, 1250.0,
          1200.0, 1450.0, 1600.0,
          1500.0, 1800.0, 2000.0,
          1350.0, 1650.0, 1850.0,
          1000.0, 1250.0, 1400.0;

    Eigen::MatrixXd r2(5, 3);
    r2 << 0.040, 0.024, 0.018,
          0.030, 0.018, 0.014,
          0.025, 0.015, 0.012,
          0.028, 0.017, 0.013,
          0.035, 0.021, 0.016;

    Eigen::MatrixXd c2(5, 3);
    c2 << 8000.0,  10000.0, 11500.0,
          11000.0, 13000.0, 14500.0,
          13000.0, 15500.0, 17000.0,
          12000.0, 14000.0, 15500.0,
          9500.0,  11500.0, 13000.0;

    return EcmParams{
        Lut2D(soc, temp, ocv),
        Lut2D(soc, temp, r0),
        Lut2D(soc, temp, r1),
        Lut2D(soc, temp, c1),
        Lut2D(soc, temp, r2),
        Lut2D(soc, temp, c2),
        3.0,
        0.99,
    };
}

Eigen::Vector3d to_vec(const EcmState& s)
{
    return Eigen::Vector3d(s.soc, s.v1, s.v2);
}

EcmState from_vec(const Eigen::Vector3d& v)
{
    return EcmState{v(0), v(1), v(2)};
}

}  // namespace

TEST_CASE("ekf_state_jacobian matches central finite differences")
{
    const EcmParams params = make_nonlinear_cell();
    const EcmState x0{0.37, 0.045, -0.022};
    constexpr double temp_c = 18.5;
    constexpr double eps = 1e-7;

    for (double i_a : {-4.5, 0.0, 6.0}) {
        for (double dt_s : {0.5, 2.0, 15.0}) {
            const Eigen::Matrix3d F_analytic =
                ekf_state_jacobian(params, x0, i_a, temp_c, dt_s);

            Eigen::Matrix3d F_fd;
            const Eigen::Vector3d base = to_vec(x0);
            for (int col = 0; col < 3; ++col) {
                Eigen::Vector3d plus = base;
                Eigen::Vector3d minus = base;
                plus(col) += eps;
                minus(col) -= eps;

                const Eigen::Vector3d f_plus =
                    to_vec(ecm_step(params, from_vec(plus), i_a, temp_c, dt_s));
                const Eigen::Vector3d f_minus =
                    to_vec(ecm_step(params, from_vec(minus), i_a, temp_c, dt_s));
                F_fd.col(col) = (f_plus - f_minus) / (2.0 * eps);
            }

            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    REQUIRE(F_analytic(r, c) ==
                            Catch::Approx(F_fd(r, c)).epsilon(0.0).margin(1e-7));
                }
            }
        }
    }
}

TEST_CASE("ekf_predict advances state identically to ecm_step and keeps P SPD")
{
    const EcmParams params = make_nonlinear_cell();

    EkfConfig cfg;
    cfg.Q = Eigen::Vector3d(1e-7, 1e-6, 1e-6).asDiagonal();

    EkfState state;
    state.x = EcmState{0.62, 0.03, 0.015};
    state.P = Eigen::Vector3d(1e-2, 1e-4, 1e-4).asDiagonal();

    const EkfState next = ekf_predict(params, cfg, state, 5.0, 25.0, 1.0, 0.9, 1.2);
    const EcmState expected = ecm_step(params, state.x, 5.0, 25.0, 1.0, 0.9, 1.2);

    REQUIRE(next.x.soc == expected.soc);
    REQUIRE(next.x.v1 == expected.v1);
    REQUIRE(next.x.v2 == expected.v2);

    // Symmetry and positive-definiteness via Cholesky (LLT).
    REQUIRE((next.P - next.P.transpose()).norm() == 0.0);
    Eigen::LLT<Eigen::Matrix3d> llt(next.P);
    REQUIRE(llt.info() == Eigen::Success);
    REQUIRE(next.P(0, 0) > state.P(0, 0));
}

TEST_CASE("ekf_predict allocates zero heap memory")
{
    const EcmParams params = make_nonlinear_cell();
    EkfConfig cfg;
    cfg.Q = Eigen::Vector3d(1e-8, 1e-7, 1e-7).asDiagonal();

    EkfState state;
    state.x = EcmState{0.80, 0.0, 0.0};
    state.P = Eigen::Vector3d(1e-2, 1e-4, 1e-4).asDiagonal();

    Eigen::internal::set_is_malloc_allowed(false);
    for (int k = 0; k < 1000; ++k) {
        state = ekf_predict(params, cfg, state, 2.0, 25.0, 1.0);
    }
    Eigen::internal::set_is_malloc_allowed(true);

    REQUIRE(state.x.soc < 0.80);
    REQUIRE(state.P.allFinite());
}

TEST_CASE("ekf_predict and ekf_state_jacobian reject invalid inputs")
{
    const EcmParams params = make_nonlinear_cell();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    EkfConfig cfg;
    EkfState state;
    state.x = EcmState{0.5, 0.0, 0.0};

    REQUIRE_THROWS_AS(ekf_state_jacobian(params, state.x, 1.0, 25.0, 0.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(ekf_state_jacobian(params, state.x, nan, 25.0, 1.0),
                      std::invalid_argument);

    EkfState bad_p = state;
    bad_p.P(0, 0) = nan;
    REQUIRE_THROWS_AS(ekf_predict(params, cfg, bad_p, 1.0, 25.0, 1.0),
                      std::invalid_argument);

    EkfConfig bad_q = cfg;
    bad_q.Q(1, 1) = nan;
    REQUIRE_THROWS_AS(ekf_predict(params, bad_q, state, 1.0, 25.0, 1.0),
                      std::invalid_argument);
}

TEST_CASE("ekf_measurement_jacobian matches central finite differences")
{
    const EcmParams params = make_nonlinear_cell();
    const EcmState x0{0.37, 0.045, -0.022};
    constexpr double temp_c = 18.5;
    constexpr double r0_scale = 1.3;
    constexpr double eps = 1e-7;

    for (double i_a : {-4.5, 0.0, 6.0}) {
        const Eigen::RowVector3d H_analytic =
            ekf_measurement_jacobian(params, x0, i_a, temp_c, r0_scale);

        Eigen::RowVector3d H_fd;
        const Eigen::Vector3d base = to_vec(x0);
        for (int col = 0; col < 3; ++col) {
            Eigen::Vector3d plus = base;
            Eigen::Vector3d minus = base;
            plus(col) += eps;
            minus(col) -= eps;

            const double v_plus = terminal_voltage(
                params, from_vec(plus), i_a, temp_c, 1.0, r0_scale);
            const double v_minus = terminal_voltage(
                params, from_vec(minus), i_a, temp_c, 1.0, r0_scale);
            H_fd(col) = (v_plus - v_minus) / (2.0 * eps);
        }

        for (int col = 0; col < 3; ++col) {
            REQUIRE(H_analytic(col) ==
                    Catch::Approx(H_fd(col)).epsilon(0.0).margin(1e-7));
        }
    }
}

TEST_CASE("ekf_compute_gain returns exact error and Kalman gains [K_soc, K_v1, K_v2]")
{
    const EcmParams params = make_nonlinear_cell();

    EkfState state;
    state.x = EcmState{0.50, 0.02, 0.01};
    state.P = Eigen::Vector3d(0.04, 1e-4, 1e-4).asDiagonal();

    EkfConfig cfg;
    cfg.R = 1e-4;

    constexpr double i_a = 3.0;
    constexpr double temp_c = 25.0;
    const double v_pred_expected = terminal_voltage(params, state.x, i_a, temp_c);
    const double v_meas = v_pred_expected + 0.10;

    Eigen::internal::set_is_malloc_allowed(false);
    const EkfCorrection corr =
        ekf_compute_gain(params, cfg, state, i_a, temp_c, v_meas);
    Eigen::internal::set_is_malloc_allowed(true);

    REQUIRE(corr.v_pred == Catch::Approx(v_pred_expected).epsilon(0.0).margin(1e-12));
    REQUIRE(corr.innovation == Catch::Approx(0.10).epsilon(0.0).margin(1e-12));

    const double h0 = corr.H(0);
    const double S_expected = h0 * h0 * 0.04 + 1e-4 + 1e-4 + 1e-4;
    REQUIRE(corr.K(0) == Catch::Approx(h0 * 0.04 / S_expected).epsilon(0.0).margin(1e-12));
    REQUIRE(corr.K(1) == Catch::Approx(-1e-4 / S_expected).epsilon(0.0).margin(1e-12));
    REQUIRE(corr.K(2) == Catch::Approx(-1e-4 / S_expected).epsilon(0.0).margin(1e-12));
    REQUIRE(corr.K(0) > 0.0);
    REQUIRE(corr.K(1) < 0.0);
    REQUIRE(corr.K(2) < 0.0);
}

TEST_CASE("ekf_update corrects soc, v1, v2 and keeps P symmetric SPD")
{
    const EcmParams params = make_nonlinear_cell();

    EkfState state;
    state.x = EcmState{0.50, 0.02, 0.01};
    state.P = Eigen::Vector3d(0.04, 1e-4, 1e-4).asDiagonal();

    EkfConfig cfg;
    cfg.R = 1e-4;

    constexpr double i_a = 3.0;
    constexpr double temp_c = 25.0;
    const double v_before = terminal_voltage(params, state.x, i_a, temp_c);
    const double v_meas = v_before + 0.10;

    const EkfState updated =
        ekf_update(params, cfg, state, i_a, temp_c, v_meas);

    // Positive voltage innovation pushes SOC up and RC voltage drops slightly down.
    REQUIRE(updated.x.soc > state.x.soc);
    REQUIRE(updated.x.v1 < state.x.v1);
    REQUIRE(updated.x.v2 < state.x.v2);

    // Post-update predicted voltage moves sharply closer to v_meas.
    const double v_after = terminal_voltage(params, updated.x, i_a, temp_c);
    REQUIRE(std::abs(v_meas - v_after) < 0.1 * std::abs(v_meas - v_before));

    // Covariance shrinks and remains symmetric positive-definite (Joseph form).
    REQUIRE(updated.P(0, 0) < state.P(0, 0));
    REQUIRE((updated.P - updated.P.transpose()).norm() == 0.0);
    Eigen::LLT<Eigen::Matrix3d> llt(updated.P);
    REQUIRE(llt.info() == Eigen::Success);

    // Rejects invalid measurement / sensor noise.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(ekf_update(params, cfg, state, i_a, temp_c, nan),
                      std::invalid_argument);
    EkfConfig bad_r = cfg;
    bad_r.R = 0.0;
    REQUIRE_THROWS_AS(ekf_update(params, bad_r, state, i_a, temp_c, v_meas),
                      std::invalid_argument);
}

TEST_CASE("ekf predict and update allocate zero heap memory over 10,000 steps")
{
    const EcmParams params = make_nonlinear_cell();
    EkfConfig cfg;
    cfg.Q = Eigen::Vector3d(1e-8, 1e-7, 1e-7).asDiagonal();
    cfg.R = 1e-4;

    EkfState est;
    est.x = EcmState{0.50, 0.0, 0.0};
    est.P = Eigen::Vector3d(0.05, 1e-4, 1e-4).asDiagonal();

    EcmState truth{0.80, 0.0, 0.0};

    Eigen::internal::set_is_malloc_allowed(false);
    for (int k = 0; k < 10000; ++k) {
        const double i_a = (k % 200 < 100) ? 1.5 : -1.0;
        const double v_meas = terminal_voltage(params, truth, i_a, 25.0);
        est = ekf_update(params, cfg, est, i_a, 25.0, v_meas);
        est = ekf_predict(params, cfg, est, i_a, 25.0, 1.0);
        truth = ecm_step(params, truth, i_a, 25.0, 1.0);
    }
    Eigen::internal::set_is_malloc_allowed(true);

    REQUIRE(est.x.soc == Catch::Approx(truth.soc).epsilon(0.0).margin(1e-3));
    REQUIRE((est.P - est.P.transpose()).norm() == 0.0);
    Eigen::LLT<Eigen::Matrix3d> llt(est.P);
    REQUIRE(llt.info() == Eigen::Success);
}

namespace {

// Realistic steep NMC cell (11 SOC points x 3 temps).
EcmParams make_nmc_cell()
{
    const std::vector<double> soc = {
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    const std::vector<double> temp = {0.0, 25.0, 45.0};

    const std::vector<double> ocv_25 = {
        3.00, 3.42, 3.55, 3.63, 3.69, 3.76, 3.84, 3.93, 4.02, 4.11, 4.20};

    Eigen::MatrixXd ocv(11, 3);
    Eigen::MatrixXd r0(11, 3);
    Eigen::MatrixXd r1(11, 3);
    Eigen::MatrixXd c1(11, 3);
    Eigen::MatrixXd r2(11, 3);
    Eigen::MatrixXd c2(11, 3);

    for (int i = 0; i < 11; ++i) {
        const double s = soc[static_cast<std::size_t>(i)];
        const double r_mult = 1.0 + 0.5 * std::pow(1.0 - s, 2.0);
        for (int j = 0; j < 3; ++j) {
            const double t_scale = (j == 0) ? 1.8 : ((j == 1) ? 1.0 : 0.75);
            ocv(i, j) = ocv_25[static_cast<std::size_t>(i)] + (j - 1) * 0.01;
            r0(i, j) = 0.022 * r_mult * t_scale;
            r1(i, j) = 0.012 * r_mult * t_scale;
            c1(i, j) = 1600.0 / t_scale;
            r2(i, j) = 0.018 * r_mult * t_scale;
            c2(i, j) = 14000.0 / t_scale;
        }
    }

    return EcmParams{
        Lut2D(soc, temp, ocv),
        Lut2D(soc, temp, r0),
        Lut2D(soc, temp, r1),
        Lut2D(soc, temp, c1),
        Lut2D(soc, temp, r2),
        Lut2D(soc, temp, c2),
        3.0,
        0.995,
    };
}

// Realistic flat-plateau LFP cell (steep knees <15% and >85%, nearly flat 20%-80%).
EcmParams make_lfp_cell()
{
    const std::vector<double> soc = {
        0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 1.0};
    const std::vector<double> temp = {0.0, 25.0, 45.0};

    const std::vector<double> ocv_25 = {
        2.50, 3.05, 3.20, 3.275, 3.285, 3.295, 3.305, 3.315, 3.34, 3.42, 3.60};

    Eigen::MatrixXd ocv(11, 3);
    Eigen::MatrixXd r0(11, 3);
    Eigen::MatrixXd r1(11, 3);
    Eigen::MatrixXd c1(11, 3);
    Eigen::MatrixXd r2(11, 3);
    Eigen::MatrixXd c2(11, 3);

    for (int i = 0; i < 11; ++i) {
        const double s = soc[static_cast<std::size_t>(i)];
        const double r_mult = 1.0 + 0.4 * std::pow(1.0 - s, 2.0);
        for (int j = 0; j < 3; ++j) {
            const double t_scale = (j == 0) ? 1.8 : ((j == 1) ? 1.0 : 0.75);
            ocv(i, j) = ocv_25[static_cast<std::size_t>(i)] + (j - 1) * 0.005;
            r0(i, j) = 0.022 * r_mult * t_scale;
            r1(i, j) = 0.012 * r_mult * t_scale;
            c1(i, j) = 1600.0 / t_scale;
            r2(i, j) = 0.018 * r_mult * t_scale;
            c2(i, j) = 14000.0 / t_scale;
        }
    }

    return EcmParams{
        Lut2D(soc, temp, ocv),
        Lut2D(soc, temp, r0),
        Lut2D(soc, temp, r1),
        Lut2D(soc, temp, c1),
        Lut2D(soc, temp, r2),
        Lut2D(soc, temp, c2),
        3.0,
        0.995,
    };
}

}  // namespace

TEST_CASE("run_ekf recovers from 30% wrong initial SOC under Gaussian noise")
{
    const EcmParams nmc = make_nmc_cell();
    constexpr Eigen::Index n_steps = 1800;
    constexpr double dt_s = 1.0;

    Eigen::VectorXd current(n_steps);
    Eigen::VectorXd temp = Eigen::VectorXd::Constant(n_steps, 25.0);
    Eigen::VectorXd voltage_noisy(n_steps);
    Eigen::VectorXd true_soc(n_steps);

    std::mt19937_64 rng(42);
    std::normal_distribution<double> v_noise(0.0, 0.010);  // 10 mV sensor noise

    EcmState truth{0.80, 0.0, 0.0};
    for (Eigen::Index k = 0; k < n_steps; ++k) {
        // Dynamic pulse profile (discharge, rest, regen).
        const int phase = static_cast<int>(k % 180);
        if (phase < 90) {
            current(k) = 2.5;
        } else if (phase < 130) {
            current(k) = 0.0;
        } else {
            current(k) = -1.2;
        }
        true_soc(k) = truth.soc;
        voltage_noisy(k) = terminal_voltage(nmc, truth, current(k), temp(k)) + v_noise(rng);
        truth = ecm_step(nmc, truth, current(k), temp(k), dt_s);
    }

    EkfConfig cfg;
    cfg.Q = Eigen::Vector3d(1e-7, 1e-6, 1e-6).asDiagonal();
    cfg.R = 1e-4;  // (10 mV)^2

    EkfState init;
    init.x = EcmState{0.50, 0.0, 0.0};  // 30% wrong initial guess (0.50 vs 0.80)
    init.P = Eigen::Vector3d(0.10, 1e-3, 1e-3).asDiagonal();

    const EkfResult res = run_ekf(nmc, cfg, init, current, temp, voltage_noisy, dt_s);

    REQUIRE(res.states.rows() == n_steps);
    REQUIRE(res.p_diag.rows() == n_steps);
    REQUIRE(res.voltage_pred.size() == n_steps);

    const double final_err = std::abs(res.states(n_steps - 1, 0) - true_soc(n_steps - 1));
    REQUIRE(final_err < 0.01);

    // Uncertainty shrinks strongly compared to initial std (~0.316).
    const double final_std = std::sqrt(res.p_diag(n_steps - 1, 0));
    REQUIRE(final_std < 0.02);
    REQUIRE(res.final_state.x.soc == res.states(n_steps - 1, 0));
}

TEST_CASE("run_ekf beats open-loop Coulomb counting under +50 mA current bias")
{
    const EcmParams nmc = make_nmc_cell();
    constexpr Eigen::Index n_steps = 7200;  // 2 hours at 1 Hz
    constexpr double dt_s = 1.0;
    constexpr double bias_a = 0.050;  // +50 mA current sensor bias

    Eigen::VectorXd i_true(n_steps);
    Eigen::VectorXd i_biased(n_steps);
    Eigen::VectorXd temp = Eigen::VectorXd::Constant(n_steps, 25.0);
    Eigen::VectorXd v_meas(n_steps);
    Eigen::VectorXd true_soc(n_steps);

    std::mt19937_64 rng(7);
    std::normal_distribution<double> v_noise(0.0, 0.005);

    EcmState truth{0.85, 0.0, 0.0};
    EcmState cc{0.85, 0.0, 0.0};  // open-loop Coulomb counting starting at exact truth
    for (Eigen::Index k = 0; k < n_steps; ++k) {
        const int phase = static_cast<int>(k % 240);
        i_true(k) = (phase < 140) ? 1.5 : ((phase < 180) ? 0.0 : -1.0);
        i_biased(k) = i_true(k) + bias_a;

        true_soc(k) = truth.soc;
        v_meas(k) = terminal_voltage(nmc, truth, i_true(k), temp(k)) + v_noise(rng);

        truth = ecm_step(nmc, truth, i_true(k), temp(k), dt_s);
        cc = ecm_step(nmc, cc, i_biased(k), temp(k), dt_s);
    }

    EkfConfig cfg;
    cfg.Q = Eigen::Vector3d(1e-6, 1e-6, 1e-6).asDiagonal();
    cfg.R = 2.5e-5;

    EkfState init;
    init.x = EcmState{0.85, 0.0, 0.0};
    init.P = Eigen::Vector3d(1e-3, 1e-4, 1e-4).asDiagonal();

    const EkfResult res = run_ekf(nmc, cfg, init, i_biased, temp, v_meas, dt_s);

    const double cc_final_err = std::abs(cc.soc - truth.soc);
    const double ekf_final_err =
        std::abs(res.states(n_steps - 1, 0) - true_soc(n_steps - 1));

    // +50 mA over 2 hours on a 3 Ah cell drifts open-loop CC by ~3.3% SOC.
    REQUIRE(cc_final_err > 0.03);
    REQUIRE(ekf_final_err < 0.008);
    REQUIRE(ekf_final_err < 0.25 * cc_final_err);
}

TEST_CASE("run_ekf keeps a full battery at rest between 0 and 100% charge")
{
    constexpr Eigen::Index n_steps = 3600;  // 1 hour at 1 Hz
    constexpr double dt_s = 1.0;

    const Eigen::VectorXd current = Eigen::VectorXd::Zero(n_steps);  // at rest
    const Eigen::VectorXd temp = Eigen::VectorXd::Constant(n_steps, 25.0);

    // Same filter settings as the drift test in examples/ekf_demo.py.
    EkfConfig cfg;
    cfg.Q = Eigen::Vector3d(1e-6, 1e-6, 1e-6).asDiagonal();
    cfg.R = 1e-4;  // (10 mV)^2

    EkfState init;
    init.x = EcmState{1.0, 0.0, 0.0};  // the correct starting charge: 100%
    init.P = Eigen::Vector3d(0.12, 1e-3, 1e-3).asDiagonal();

    for (const EcmParams& cell : {make_nmc_cell(), make_lfp_cell()}) {
        // The true voltage never changes. Only the sensor noise does.
        const double v_true = terminal_voltage(cell, init.x, 0.0, 25.0);
        std::mt19937_64 rng(42);
        std::normal_distribution<double> v_noise(0.0, 0.010);  // 10 mV

        Eigen::VectorXd voltage(n_steps);
        for (Eigen::Index k = 0; k < n_steps; ++k) {
            voltage(k) = v_true + v_noise(rng);
        }

        const EkfResult res = run_ekf(cell, cfg, init, current, temp, voltage, dt_s);

        CHECK(res.states.col(0).maxCoeff() <= 1.0);
        CHECK(res.states.col(0).minCoeff() > 0.95);  // never more than 5 points off
    }
}

TEST_CASE("NMC vs LFP observability: LFP plateau exhibits wider SOC uncertainty")
{
    const EcmParams nmc = make_nmc_cell();
    const EcmParams lfp = make_lfp_cell();

    constexpr Eigen::Index n_steps = 3600;
    constexpr double dt_s = 1.0;

    // Gentle discharge traversing from 0.75 down across the 0.20-0.80 plateau
    // and into the steep lower knee (<0.15).
    Eigen::VectorXd current = Eigen::VectorXd::Constant(n_steps, 2.0);
    Eigen::VectorXd temp = Eigen::VectorXd::Constant(n_steps, 25.0);
    Eigen::VectorXd v_nmc(n_steps);
    Eigen::VectorXd v_lfp(n_steps);

    std::mt19937_64 rng_nmc(123);
    std::mt19937_64 rng_lfp(123);
    std::normal_distribution<double> v_noise(0.0, 0.008);

    EcmState truth_nmc{0.75, 0.0, 0.0};
    EcmState truth_lfp{0.75, 0.0, 0.0};
    for (Eigen::Index k = 0; k < n_steps; ++k) {
        v_nmc(k) = terminal_voltage(nmc, truth_nmc, current(k), temp(k)) + v_noise(rng_nmc);
        v_lfp(k) = terminal_voltage(lfp, truth_lfp, current(k), temp(k)) + v_noise(rng_lfp);
        truth_nmc = ecm_step(nmc, truth_nmc, current(k), temp(k), dt_s);
        truth_lfp = ecm_step(lfp, truth_lfp, current(k), temp(k), dt_s);
    }

    EkfConfig cfg;
    cfg.Q = Eigen::Vector3d(1e-7, 1e-6, 1e-6).asDiagonal();
    cfg.R = 6.4e-5;  // (8 mV)^2

    EkfState init;
    init.x = EcmState{0.60, 0.0, 0.0};  // 15% initial error
    init.P = Eigen::Vector3d(0.04, 1e-4, 1e-4).asDiagonal();

    const EkfResult res_nmc = run_ekf(nmc, cfg, init, current, temp, v_nmc, dt_s);
    const EkfResult res_lfp = run_ekf(lfp, cfg, init, current, temp, v_lfp, dt_s);

    // Mid-plateau step (k = 1500 -> true SOC ~ 0.47):
    // LFP has tiny dOCV/dSOC, so its posterior SOC std stays far wider than NMC's.
    const double nmc_plateau_std = std::sqrt(res_nmc.p_diag(1500, 0));
    const double lfp_plateau_std = std::sqrt(res_lfp.p_diag(1500, 0));
    REQUIRE(lfp_plateau_std > 2.5 * nmc_plateau_std);

    // By the end (k = 3599 -> true SOC ~ 0.08, on LFP's steep lower knee),
    // LFP observability returns and its SOC uncertainty drops sharply.
    const double lfp_knee_std = std::sqrt(res_lfp.p_diag(n_steps - 1, 0));
    REQUIRE(lfp_knee_std < 0.5 * lfp_plateau_std);
}

TEST_CASE("run_ekf rejects invalid inputs")
{
    const EcmParams nmc = make_nmc_cell();
    EkfConfig cfg;
    EkfState init;
    init.x = EcmState{0.5, 0.0, 0.0};

    Eigen::VectorXd empty(0);
    Eigen::VectorXd one = Eigen::VectorXd::Constant(1, 1.0);
    Eigen::VectorXd two = Eigen::VectorXd::Constant(2, 1.0);

    REQUIRE_THROWS_AS(run_ekf(nmc, cfg, init, empty, empty, empty, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(run_ekf(nmc, cfg, init, one, two, one, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(run_ekf(nmc, cfg, init, one, one, two, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(run_ekf(nmc, cfg, init, one, one, one, 0.0),
                      std::invalid_argument);
}
