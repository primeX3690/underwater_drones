#include "subsea_core.hpp"

#include <algorithm>
#include <optional>
#include <tuple>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace subsea;

PYBIND11_MODULE(_native, module) {
    module.doc() = "Fixed-size C++17 kernels for the local subsea inspection SITL";
    module.def("depth_from_pressure", &depth_from_pressure, py::arg("pressure_pa"),
               py::arg("surface_pa") = 101325., py::arg("surface_density") = 1025.,
               py::arg("density_gradient") = 0.);
    module.def("two_way_range", &two_way_range, py::arg("elapsed_s"), py::arg("turnaround_s") = 0.);

    py::class_<Navigator>(module, "Navigator")
        .def(py::init<const Vec3&, const Quaternion&>())
        .def("step", [](Navigator& navigator, const Vec3& gyro, const Vec3& force, double depth,
                        const std::optional<Vec3>& dvl, double dt, const std::optional<Quaternion>& ahrs) {
            return navigator.step(gyro, force, depth, dvl ? &*dvl : nullptr, dt, ahrs ? &*ahrs : nullptr);
        }, py::arg("gyro"), py::arg("force"), py::arg("depth"), py::arg("dvl") = std::nullopt,
            py::arg("dt") = nav_period_s, py::arg("ahrs") = std::nullopt)
        .def("step_pressure", [](Navigator& navigator, const Vec3& gyro, const Vec3& force, double pressure,
                                 const std::optional<Vec3>& dvl, double surface, double density, double gradient,
                                 double dt, const std::optional<Quaternion>& ahrs) {
            return navigator.step_pressure(gyro, force, pressure, dvl ? &*dvl : nullptr, surface, density,
                                           gradient, dt, ahrs ? &*ahrs : nullptr);
        }, py::arg("gyro"), py::arg("force"), py::arg("pressure_pa"), py::arg("dvl") = std::nullopt,
            py::arg("surface_pa") = 101325., py::arg("surface_density") = 1025., py::arg("density_gradient") = 0.,
            py::arg("dt") = nav_period_s, py::arg("ahrs") = std::nullopt)
        .def("delayed_fix", &Navigator::delayed_fix)
        .def_property_readonly("state", &Navigator::state)
        .def_property_readonly("covariance", &Navigator::covariance)
        .def_property_readonly("attitude", &Navigator::attitude)
        .def_property_readonly("fix_count", &Navigator::fix_count)
        .def_property_readonly("dvl_locked", &Navigator::dvl_locked);

    py::class_<AcousticDsp>(module, "AcousticDsp")
        .def(py::init<>())
        .def("analyze", [](const AcousticDsp& dsp, py::array_t<double, py::array::c_style | py::array::forcecast> input) {
            if (input.ndim() != 1 || input.shape(0) != sample_count) {
                throw py::value_error("expected one block of 1024 hydrophone samples");
            }
            HydrophoneBlock block{};
            std::copy_n(input.data(), block.size(), block.begin());
            const auto result = dsp.analyze(block);
            return py::make_tuple(result.low, result.middle, result.snr_db);
        });

    module.def("evaluate_incident", [](std::uint16_t lost_node, const std::optional<Vec3>& gasp_data,
                 const py::sequence& rows) {
        if (rows.size() > max_witnesses) throw py::value_error("at most eight witnesses are supported");
        Witnesses witnesses{};
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto [node, low, middle, snr] = rows[i].cast<std::tuple<std::uint16_t, double, double, double>>();
            witnesses[i] = {node, {low, middle, snr}};
        }
        Gasp storage{};
        if (gasp_data) storage = {(*gasp_data)[0], (*gasp_data)[1], (*gasp_data)[2]};
        const Gasp* gasp = gasp_data ? &storage : nullptr;
        const auto report = fuse(lost_node, gasp, witnesses, rows.size());
        const auto frame = encode_diagnostic(lost_node, gasp, report);
        py::list nodes;
        py::list agreeing;
        for (std::size_t i = 0; i < report.count; ++i) {
            nodes.append(report.nodes[i]);
            if (report.agreement_mask & (1u << i)) agreeing.append(report.nodes[i]);
        }
        return py::make_tuple(static_cast<unsigned>(report.cause), nodes, agreeing,
                              py::bytes(reinterpret_cast<const char*>(frame.data()), frame.size()));
    });

    py::class_<SafetyStatus>(module, "SafetyStatus")
        .def_readonly("reasons", &SafetyStatus::reasons)
        .def_readonly("depth_warning", &SafetyStatus::depth_warning)
        .def_property_readonly("ascent_requested", &SafetyStatus::ascent_requested)
        .def_property_readonly("thruster_inhibit", &SafetyStatus::thruster_inhibit)
        .def_property_readonly("simulated_ballast_release", &SafetyStatus::simulated_ballast_release);
    py::class_<SafetyGuard>(module, "SafetyGuard")
        .def(py::init<double, double, double>())
        .def("update", &SafetyGuard::update)
        .def("reset", &SafetyGuard::reset);
    py::class_<DockAlignment>(module, "DockAlignment")
        .def_readonly("capture_ready", &DockAlignment::capture_ready)
        .def_readonly("inductive_ready", &DockAlignment::inductive_ready)
        .def_readonly("forward_request", &DockAlignment::forward_request)
        .def_readonly("yaw_request", &DockAlignment::yaw_request);
    module.def("align_dock", &align_dock);
}
