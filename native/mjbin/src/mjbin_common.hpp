#pragma once
#include <mujoco/mujoco.h>
#include <string>
#include "../third_party/json.hpp"

namespace mjbin {
using json = nlohmann::json;

struct LoadedXml {
    std::string xml;
    std::string sha256;
};

// Implemented by arch-core (vfs_loader / ops_verify / ops_settle / ops_step):
mjModel* compile_xml_from_string(const std::string& xml, std::string& error_out);
std::string sha256_hex(const std::string& data);
json run_doctor();
json run_verify(const std::string& xml, const json& params, int& cli_exit_code);
json run_settle(const std::string& xml, const json& params, int& cli_exit_code);
json run_step(const std::string& xml, const json& params, int& cli_exit_code);

// Implemented by physics-3d (ops_lift / ops_randomize / ops_spatial / cpu_raster):
json run_lift_check(const std::string& xml, const json& params, int& cli_exit_code);
json run_randomize(const std::string& xml, const json& params, int& cli_exit_code);
json run_spatial(const std::string& xml, const json& params, int& cli_exit_code);
json run_render(const std::string& xml, const json& params, int& cli_exit_code);
} // namespace mjbin
