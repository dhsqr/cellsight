#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cellsight/ecm.hpp"
#include "cellsight/ekf.hpp"
#include "cellsight/lut2d.hpp"
#include "cellsight/simulate.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace cellsight;

PYBIND11_MODULE(_core, m)
{
    m.doc() = "CellSight C++17 lithium-ion cell ECM & zero-malloc EKF core";

    py::class_<Lut2D>(m, "Lut2D",
                      "2D bilinear lookup table indexed by (soc, temp_c).")
        .def(py::init<std::vector<double>, std::vector<double>, Eigen::MatrixXd>(),
             py::arg("x"), py::arg("y"), py::arg("table"))
        .def("__call__", &Lut2D::operator(), py::arg("x"), py::arg("y"),
             "Bilinearly interpolate the table at (x, y) with edge clamping.")
        .def("d_dx", &Lut2D::d_dx, py::arg("x"), py::arg("y"),
             "Exact partial derivative df/dx at (x, y).")
        .def_property_readonly("table", &Lut2D::table,
                               "Underlying 2D table values as a NumPy array.");

    py::class_<EcmParams>(m, "EcmParams",
                          "2-RC Thevenin equivalent-circuit cell parameters.")
        .def(py::init([](Lut2D ocv, Lut2D r0, Lut2D r1, Lut2D c1, Lut2D r2,
                         Lut2D c2, double q_ah, double eta_charge) {
                 return EcmParams{std::move(ocv), std::move(r0), std::move(r1),
                                  std::move(c1),  std::move(r2), std::move(c2),
                                  q_ah,           eta_charge};
             }),
             py::arg("ocv"), py::arg("r0"), py::arg("r1"), py::arg("c1"),
             py::arg("r2"), py::arg("c2"), py::arg("q_ah"),
             py::arg("eta_charge") = 1.0)
        .def_readwrite("ocv", &EcmParams::ocv)
        .def_readwrite("r0", &EcmParams::r0)
        .def_readwrite("r1", &EcmParams::r1)
        .def_readwrite("c1", &EcmParams::c1)
        .def_readwrite("r2", &EcmParams::r2)
        .def_readwrite("c2", &EcmParams::c2)
        .def_readwrite("q_ah", &EcmParams::q_ah)
        .def_readwrite("eta_charge", &EcmParams::eta_charge);

    py::class_<EcmState>(m, "EcmState",
                         "Dynamic cell state [soc, v1, v2].")
        .def(py::init([](double soc, double v1, double v2) {
                 return EcmState{soc, v1, v2};
             }),
             py::arg("soc") = 0.0, py::arg("v1") = 0.0, py::arg("v2") = 0.0)
        .def_readwrite("soc", &EcmState::soc)
        .def_readwrite("v1", &EcmState::v1)
        .def_readwrite("v2", &EcmState::v2)
        .def("__repr__", [](const EcmState& s) {
            std::ostringstream os;
            os << "EcmState(soc=" << s.soc << ", v1=" << s.v1
               << ", v2=" << s.v2 << ")";
            return os.str();
        });

    m.def("validate", &validate, py::arg("params"),
          "Validate all lookup tables and scalar parameters of an EcmParams.");

    m.def("ecm_step", &ecm_step,
          py::arg("params"), py::arg("state"), py::arg("i_a"),
          py::arg("temp_c"), py::arg("dt_s"),
          py::arg("cap_scale") = 1.0, py::arg("r0_scale") = 1.0,
          "Advance [soc, v1, v2] by one discrete timestep dt_s.");

    m.def("terminal_voltage", &terminal_voltage,
          py::arg("params"), py::arg("state"), py::arg("i_a"),
          py::arg("temp_c"), py::arg("cap_scale") = 1.0,
          py::arg("r0_scale") = 1.0,
          "Compute terminal voltage V = OCV - R0*r0_scale*I - v1 - v2.");

    py::class_<SimulateResult>(m, "SimulateResult",
                               "Output of multi-cell batch simulate().")
        .def_readwrite("voltage", &SimulateResult::voltage)
        .def_readwrite("final_state", &SimulateResult::final_state);

    m.def("simulate", &simulate,
          py::arg("params"), py::arg("current_a"), py::arg("temp_c"),
          py::arg("soc0"), py::arg("cap_scale"), py::arg("r0_scale"),
          py::arg("dt_s"), py::arg("record_every") = 1,
          "Simulate N independent cells over shared current and temperature profiles.");

    py::class_<EkfState>(m, "EkfState",
                         "EKF state estimate x = [soc, v1, v2] and 3x3 covariance P.")
        .def(py::init([](const EcmState& x, const Eigen::Matrix3d& P) {
                 return EkfState{x, P};
             }),
             py::arg("x") = EcmState{},
             py::arg("P") = Eigen::Matrix3d(Eigen::Matrix3d::Identity() * 1e-4))
        .def_readwrite("x", &EkfState::x)
        .def_readwrite("P", &EkfState::P)
        .def("__repr__", [](const EkfState& s) {
            std::ostringstream os;
            os << "EkfState(soc=" << s.x.soc << ", v1=" << s.x.v1
               << ", v2=" << s.x.v2 << ", soc_std=" << std::sqrt(std::max(0.0, s.P(0, 0)))
               << ")";
            return os.str();
        });

    py::class_<EkfConfig>(m, "EkfConfig",
                          "EKF noise tuning: 3x3 process noise Q and scalar voltage variance R.")
        .def(py::init([](const Eigen::Matrix3d& Q, double R) {
                 return EkfConfig{Q, R};
             }),
             py::arg("Q") = Eigen::Matrix3d(Eigen::Matrix3d::Zero()),
             py::arg("R") = 1e-4)
        .def_readwrite("Q", &EkfConfig::Q)
        .def_readwrite("R", &EkfConfig::R);

    py::class_<EkfCorrection>(m, "EkfCorrection",
                              "Intermediate measurement step: v_pred, innovation y, H, and K.")
        .def_readwrite("v_pred", &EkfCorrection::v_pred)
        .def_readwrite("innovation", &EkfCorrection::innovation)
        .def_readwrite("H", &EkfCorrection::H)
        .def_readwrite("K", &EkfCorrection::K);

    py::class_<EkfResult>(m, "EkfResult",
                          "Time-series output of run_ekf().")
        .def_readwrite("states", &EkfResult::states)
        .def_readwrite("p_diag", &EkfResult::p_diag)
        .def_readwrite("voltage_pred", &EkfResult::voltage_pred)
        .def_readwrite("final_state", &EkfResult::final_state);

    m.def("ekf_state_jacobian", &ekf_state_jacobian,
          py::arg("params"), py::arg("state"), py::arg("i_a"),
          py::arg("temp_c"), py::arg("dt_s"),
          "Exact analytical 3x3 state transition Jacobian F_k.");

    m.def("ekf_measurement_jacobian", &ekf_measurement_jacobian,
          py::arg("params"), py::arg("state"), py::arg("i_a"),
          py::arg("temp_c"), py::arg("r0_scale") = 1.0,
          "Exact analytical 1x3 measurement Jacobian H_k.");

    m.def("ekf_compute_gain", &ekf_compute_gain,
          py::arg("params"), py::arg("cfg"), py::arg("state"),
          py::arg("i_a"), py::arg("temp_c"), py::arg("v_meas"),
          py::arg("cap_scale") = 1.0, py::arg("r0_scale") = 1.0,
          "Compute predicted voltage, innovation y, Jacobian H, and Kalman gain K.");

    m.def("ekf_predict", &ekf_predict,
          py::arg("params"), py::arg("cfg"), py::arg("state"),
          py::arg("i_a"), py::arg("temp_c"), py::arg("dt_s"),
          py::arg("cap_scale") = 1.0, py::arg("r0_scale") = 1.0,
          "Run one zero-malloc EKF predict step.");

    m.def("ekf_update", &ekf_update,
          py::arg("params"), py::arg("cfg"), py::arg("state"),
          py::arg("i_a"), py::arg("temp_c"), py::arg("v_meas"),
          py::arg("cap_scale") = 1.0, py::arg("r0_scale") = 1.0,
          "Run one zero-malloc Joseph-form EKF update step.");

    m.def("run_ekf", &run_ekf,
          py::arg("params"), py::arg("cfg"), py::arg("init"),
          py::arg("current_a"), py::arg("temp_c"), py::arg("voltage_v"),
          py::arg("dt_s"), py::arg("cap_scale") = 1.0,
          py::arg("r0_scale") = 1.0,
          "Run closed-loop EKF over a recorded (current, temp, voltage) profile.");
}
