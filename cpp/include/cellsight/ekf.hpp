#pragma once

#include <cellsight/ecm.hpp>

#include <Eigen/Dense>

namespace cellsight {

// Extended Kalman Filter state over x = [soc, v1, v2]^T and its 3x3 covariance.
struct EkfState {
    EcmState x{};
    Eigen::Matrix3d P = Eigen::Matrix3d::Identity() * 1e-4;
};

// Tuning parameters: 3x3 process noise Q and scalar voltage noise variance R (V^2).
struct EkfConfig {
    Eigen::Matrix3d Q = Eigen::Matrix3d::Zero();
    double R = 1e-4;
};

// Exact analytical 3x3 state-transition Jacobian F_k = df / dx evaluated at x.
Eigen::Matrix3d ekf_state_jacobian(
    const EcmParams& p,
    const EcmState& x,
    double i_a,
    double temp_c,
    double dt_s);

// EKF time-update (predict) step using fixed-size stack Eigen matrices (zero heap allocation).
EkfState ekf_predict(
    const EcmParams& p,
    const EkfConfig& cfg,
    const EkfState& state,
    double i_a,
    double temp_c,
    double dt_s,
    double cap_scale = 1.0,
    double r0_scale = 1.0);

// Exact analytical 1x3 measurement Jacobian H_k = dV / dx evaluated at x.
Eigen::RowVector3d ekf_measurement_jacobian(
    const EcmParams& p,
    const EcmState& x,
    double i_a,
    double temp_c,
    double r0_scale = 1.0);

// Intermediate measurement step: predicted voltage, error y = v_meas - v_pred,
// measurement Jacobian H, and Kalman gain K = [K_soc, K_v1, K_v2]^T.
struct EkfCorrection {
    double v_pred = 0.0;
    double innovation = 0.0;
    Eigen::RowVector3d H = Eigen::RowVector3d::Zero();
    Eigen::Vector3d K = Eigen::Vector3d::Zero();
};

// Computes voltage error y = v_meas - v_pred and Kalman gains [K_soc, K_v1, K_v2].
EkfCorrection ekf_compute_gain(
    const EcmParams& p,
    const EkfConfig& cfg,
    const EkfState& state,
    double i_a,
    double temp_c,
    double v_meas,
    double cap_scale = 1.0,
    double r0_scale = 1.0);

// EKF measurement-update step: compares v_meas against predicted terminal_voltage,
// corrects [soc, v1, v2], and updates P using the symmetric Joseph form (zero heap allocation).
EkfState ekf_update(
    const EcmParams& p,
    const EkfConfig& cfg,
    const EkfState& state,
    double i_a,
    double temp_c,
    double v_meas,
    double cap_scale = 1.0,
    double r0_scale = 1.0);

// Batch profile output from run_ekf (aligned with simulate()'s step indexing:
// voltage_v[k] is measured at state x_k under current_a[k], temp_c[k] before stepping).
struct EkfResult {
    Eigen::MatrixXd states;        // (T, 3): posterior [soc, v1, v2] at each step k
    Eigen::MatrixXd p_diag;        // (T, 3): posterior diagonal variances of P at each step k
    Eigen::VectorXd voltage_pred;  // (T): pre-update predicted terminal voltage at step k
    EkfState final_state;          // posterior state and full 3x3 covariance at step T - 1
};

// Runs the closed-loop EKF over a recorded (current, temp, voltage) profile.
EkfResult run_ekf(
    const EcmParams& p,
    const EkfConfig& cfg,
    const EkfState& init,
    const Eigen::VectorXd& current_a,
    const Eigen::VectorXd& temp_c,
    const Eigen::VectorXd& voltage_v,
    double dt_s,
    double cap_scale = 1.0,
    double r0_scale = 1.0);

}  // namespace cellsight
