/**
 * @file flexiv_pybind.cpp
 * @brief Minimal pybind11 bindings for Flexiv RDK v0.8 (C++ headers + static
 * lib shipped in third_party/flexiv_rdk), built for Python 3.11.
 *
 * The official v0.8 prebuilt Python modules only cover CPython 3.8/3.10, and
 * the binding source is not public, so this module wraps only the subset of
 * the API needed by robots/flexiv/flexiv.py.
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "flexiv/Data.hpp"
#include "flexiv/Gripper.hpp"
#include "flexiv/Mode.hpp"
#include "flexiv/Robot.hpp"

namespace py = pybind11;

PYBIND11_MODULE(flexivrdk08, m)
{
    m.doc() = "Minimal Python bindings for Flexiv RDK v0.8";

    py::enum_<flexiv::Mode>(m, "Mode")
        .value("IDLE", flexiv::IDLE)
        .value("RT_JOINT_TORQUE", flexiv::RT_JOINT_TORQUE)
        .value("RT_JOINT_POSITION", flexiv::RT_JOINT_POSITION)
        .value("NRT_JOINT_POSITION", flexiv::NRT_JOINT_POSITION)
        .value("NRT_PLAN_EXECUTION", flexiv::NRT_PLAN_EXECUTION)
        .value("NRT_PRIMITIVE_EXECUTION", flexiv::NRT_PRIMITIVE_EXECUTION)
        .value("RT_CARTESIAN_MOTION_FORCE_BASE", flexiv::RT_CARTESIAN_MOTION_FORCE_BASE)
        .value("RT_CARTESIAN_MOTION_FORCE_TCP", flexiv::RT_CARTESIAN_MOTION_FORCE_TCP)
        .value("NRT_CARTESIAN_MOTION_FORCE_BASE", flexiv::NRT_CARTESIAN_MOTION_FORCE_BASE)
        .value("NRT_CARTESIAN_MOTION_FORCE_TCP", flexiv::NRT_CARTESIAN_MOTION_FORCE_TCP)
        .export_values();

    py::class_<flexiv::RobotStates>(m, "RobotStates")
        .def(py::init<>())
        .def_readwrite("q", &flexiv::RobotStates::q)
        .def_readwrite("theta", &flexiv::RobotStates::theta)
        .def_readwrite("dq", &flexiv::RobotStates::dq)
        .def_readwrite("tau", &flexiv::RobotStates::tau)
        .def_readwrite("tau_ext", &flexiv::RobotStates::tauExt)
        .def_readwrite("tcp_pose", &flexiv::RobotStates::tcpPose)
        .def_readwrite("tcp_pose_des", &flexiv::RobotStates::tcpPoseDes)
        .def_readwrite("tcp_vel", &flexiv::RobotStates::tcpVel)
        .def_readwrite("flange_pose", &flexiv::RobotStates::flangePose)
        .def_readwrite("ext_wrench_in_tcp", &flexiv::RobotStates::extWrenchInTcp)
        .def_readwrite("ext_wrench_in_base", &flexiv::RobotStates::extWrenchInBase);

    py::class_<flexiv::GripperStates>(m, "GripperStates")
        .def(py::init<>())
        .def_readwrite("width", &flexiv::GripperStates::width)
        .def_readwrite("force", &flexiv::GripperStates::force)
        .def_readwrite("max_width", &flexiv::GripperStates::maxWidth)
        .def_readwrite("is_moving", &flexiv::GripperStates::isMoving);

    py::class_<flexiv::Robot>(m, "Robot")
        .def(py::init<const std::string&, const std::string&>(),
            py::arg("robot_ip"), py::arg("local_ip"),
            py::call_guard<py::gil_scoped_release>())
        .def("enable", &flexiv::Robot::enable,
            py::call_guard<py::gil_scoped_release>())
        .def("stop", &flexiv::Robot::stop,
            py::call_guard<py::gil_scoped_release>())
        .def("is_operational", &flexiv::Robot::isOperational)
        .def("is_busy", &flexiv::Robot::isBusy)
        .def("is_connected", &flexiv::Robot::isConnected)
        .def("is_fault", &flexiv::Robot::isFault)
        .def("is_estop_released", &flexiv::Robot::isEstopReleased)
        .def("is_stopped", &flexiv::Robot::isStopped)
        .def("clear_fault", &flexiv::Robot::clearFault,
            py::call_guard<py::gil_scoped_release>())
        .def("set_mode", &flexiv::Robot::setMode, py::arg("mode"),
            py::call_guard<py::gil_scoped_release>())
        .def("get_robot_states", &flexiv::Robot::getRobotStates, py::arg("output"),
            py::call_guard<py::gil_scoped_release>())
        .def("send_joint_position", &flexiv::Robot::sendJointPosition,
            py::arg("positions"), py::arg("velocities"), py::arg("accelerations"),
            py::arg("max_vel"), py::arg("max_acc"),
            py::call_guard<py::gil_scoped_release>())
        .def("send_cartesian_motion_force", &flexiv::Robot::sendCartesianMotionForce,
            py::arg("pose"), py::arg("wrench") = std::vector<double>(6, 0.0),
            py::call_guard<py::gil_scoped_release>())
        .def("get_plan_name_list", &flexiv::Robot::getPlanNameList,
            py::call_guard<py::gil_scoped_release>())
        .def("execute_plan", py::overload_cast<const std::string&>(&flexiv::Robot::executePlan),
            py::arg("name"), py::call_guard<py::gil_scoped_release>())
        .def("execute_primitive", &flexiv::Robot::executePrimitive, py::arg("pt_cmd"),
            py::call_guard<py::gil_scoped_release>())
        .def("set_null_space_posture", &flexiv::Robot::setNullSpacePosture,
            py::arg("preferred_positions") = std::vector<double>(7, 0.0),
            py::call_guard<py::gil_scoped_release>());

    py::class_<flexiv::Gripper>(m, "Gripper")
        .def(py::init<const flexiv::Robot&>(), py::arg("robot"),
            py::call_guard<py::gil_scoped_release>(),
            py::keep_alive<1, 2>())
        .def("move", &flexiv::Gripper::move,
            py::arg("width"), py::arg("velocity"), py::arg("force_limit") = 0.0,
            py::call_guard<py::gil_scoped_release>())
        .def("grasp", &flexiv::Gripper::grasp, py::arg("force"),
            py::call_guard<py::gil_scoped_release>())
        .def("stop", &flexiv::Gripper::stop,
            py::call_guard<py::gil_scoped_release>())
        .def("get_gripper_states", &flexiv::Gripper::getGripperStates, py::arg("output"),
            py::call_guard<py::gil_scoped_release>());
}
