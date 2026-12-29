#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using mjbin::json;

std::vector<std::string> split_csv(const std::string& raw) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= raw.size()) {
        std::size_t comma = raw.find(',', start);
        std::string item = (comma == std::string::npos)
            ? raw.substr(start)
            : raw.substr(start, comma - start);
        // trim whitespace
        std::size_t l = 0;
        while (l < item.size() && (item[l] == ' ' || item[l] == '\t' || item[l] == '\r' || item[l] == '\n')) {
            ++l;
        }
        std::size_t r = item.size();
        while (r > l && (item[r - 1] == ' ' || item[r - 1] == '\t' || item[r - 1] == '\r' || item[r - 1] == '\n')) {
            --r;
        }
        if (r > l) {
            out.push_back(item.substr(l, r - l));
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

std::vector<double> parse_double_csv(const std::string& raw) {
    std::vector<double> out;
    for (const auto& s : split_csv(raw)) {
        out.push_back(std::stod(s));
    }
    return out;
}

std::string read_all_stdin() {
    std::ostringstream oss;
    oss << std::cin.rdbuf();
    return oss.str();
}

std::string normalize_op(std::string op) {
    if (op == "lift_check") {
        return "lift-check";
    }
    return op;
}

void emit_json(const json& payload, bool pretty) {
    if (pretty) {
        std::cout << payload.dump(2) << "\n";
    } else {
        std::cout << payload.dump() << "\n";
    }
    std::cout.flush();
}

json dispatch_op(
    const std::string& raw_op,
    const std::string& xml,
    const json& params,
    int& cli_exit_code
) {
    const std::string op = normalize_op(raw_op);
    if (op == "doctor") {
        cli_exit_code = 0;
        return mjbin::run_doctor();
    }
    if (op == "verify") {
        return mjbin::run_verify(xml, params, cli_exit_code);
    }
    if (op == "settle") {
        return mjbin::run_settle(xml, params, cli_exit_code);
    }
    if (op == "lift-check") {
        return mjbin::run_lift_check(xml, params, cli_exit_code);
    }
    if (op == "randomize") {
        return mjbin::run_randomize(xml, params, cli_exit_code);
    }
    if (op == "spatial") {
        return mjbin::run_spatial(xml, params, cli_exit_code);
    }
    if (op == "step") {
        return mjbin::run_step(xml, params, cli_exit_code);
    }
    if (op == "render") {
        return mjbin::run_render(xml, params, cli_exit_code);
    }
    cli_exit_code = 1;
    return json{
        {"ok", false},
        {"error", "unknown op: " + raw_op}
    };
}

int run_serve_loop(std::size_t cache_capacity) {
    mjbin::global_model_cache().set_capacity(cache_capacity);
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string line;
    while (std::getline(std::cin, line)) {
        // Trim trailing CR/spaces
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        std::size_t first = 0;
        while (first < line.size() && (line[first] == ' ' || line[first] == '\t')) {
            ++first;
        }
        if (first >= line.size()) {
            continue;
        }

        const auto t0 = std::chrono::steady_clock::now();
        json req_id = nullptr;
        std::string op_str;

        try {
            json req = json::parse(line.begin() + static_cast<std::ptrdiff_t>(first), line.end());
            if (!req.is_object()) {
                throw std::runtime_error("request must be a JSON object");
            }
            if (req.contains("id")) {
                req_id = req["id"];
            }
            op_str = req.value("op", std::string());
            if (op_str.empty()) {
                throw std::runtime_error("missing required 'op' field");
            }

            const std::string norm_op = normalize_op(op_str);
            if (norm_op == "shutdown" || norm_op == "quit" || norm_op == "exit") {
                const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0
                ).count();
                json resp{
                    {"id", req_id},
                    {"ok", true},
                    {"op", op_str},
                    {"elapsed_us", dt},
                    {"cache_hit", false},
                    {"result", json{{"shutdown", true}}}
                };
                std::cout << resp.dump() << "\n";
                std::cout.flush();
                break;
            }

            json params = json::object();
            if (req.contains("params") && req["params"].is_object()) {
                params = req["params"];
            }

            std::string xml;
            bool cache_hit = false;
            if (norm_op != "doctor") {
                if (req.contains("xml") && req["xml"].is_string()) {
                    xml = req["xml"].get<std::string>();
                } else if (req.contains("xml_path") && req["xml_path"].is_string()) {
                    std::string f_err;
                    if (!mjbin::read_file_bytes(req["xml_path"].get<std::string>(), xml, f_err)) {
                        throw std::runtime_error(f_err);
                    }
                } else if (params.contains("xml") && params["xml"].is_string()) {
                    xml = params["xml"].get<std::string>();
                } else if (params.contains("xml_path") && params["xml_path"].is_string()) {
                    std::string f_err;
                    if (!mjbin::read_file_bytes(params["xml_path"].get<std::string>(), xml, f_err)) {
                        throw std::runtime_error(f_err);
                    }
                } else {
                    throw std::runtime_error("request requires 'xml' or 'xml_path'");
                }

                // Probe/prime cache so `cache_hit` accurately reflects whether model was already warm
                if (cache_capacity > 0) {
                    std::string sha = mjbin::sha256_hex(xml);
                    std::string probe_err;
                    auto handle = mjbin::global_model_cache().acquire_readonly(xml, sha, probe_err);
                    cache_hit = handle.cache_hit;
                }
            }

            int dummy_exit = 0;
            json result = dispatch_op(norm_op, xml, params, dummy_exit);

            bool op_ok = true;
            std::string err_msg;
            if (norm_op == "verify") {
                if (!result.value("compiled", false)) {
                    op_ok = false;
                    err_msg = result.value("error", std::string("MuJoCo compile failed"));
                }
            } else if (result.is_object() && result.contains("ok") && result["ok"].is_boolean() && !result["ok"].get<bool>()) {
                op_ok = false;
                err_msg = result.value("error", std::string("operation failed"));
            }

            const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0
            ).count();

            if (op_ok) {
                json resp{
                    {"id", req_id},
                    {"ok", true},
                    {"op", op_str},
                    {"elapsed_us", dt},
                    {"cache_hit", cache_hit},
                    {"cli_exit_code", dummy_exit},
                    {"result", std::move(result)}
                };
                std::cout << resp.dump() << "\n";
            } else {
                json resp{
                    {"id", req_id},
                    {"ok", false},
                    {"op", op_str},
                    {"elapsed_us", dt},
                    {"cache_hit", cache_hit},
                    {"error", err_msg},
                    {"result", std::move(result)}
                };
                std::cout << resp.dump() << "\n";
            }
            std::cout.flush();
        } catch (const std::exception& ex) {
            const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0
            ).count();
            json err_resp{
                {"id", req_id},
                {"ok", false},
                {"op", op_str},
                {"elapsed_us", dt},
                {"cache_hit", false},
                {"error", std::string(ex.what())}
            };
            std::cout << err_resp.dump() << "\n";
            std::cout.flush();
        } catch (...) {
            const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0
            ).count();
            json err_resp{
                {"id", req_id},
                {"ok", false},
                {"op", op_str},
                {"elapsed_us", dt},
                {"cache_hit", false},
                {"error", "unknown internal C++ exception"}
            };
            std::cout << err_resp.dump() << "\n";
            std::cout.flush();
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    // Route MuJoCo internal warnings to stderr so stdout always stays 100% clean JSON.
    mju_user_warning = [](const char* msg) {
        if (msg != nullptr) {
            std::cerr << "[mujoco-warn] " << msg << "\n";
        }
    };

    if (argc < 2) {
        emit_json(
            json{
                {"ok", false},
                {"error", "usage: mjbin <doctor|verify|settle|lift-check|randomize|spatial|step|render|serve> [xml_file|-] [options]"}
            },
            false
        );
        return 1;
    }

    const std::string raw_subcmd = argv[1];
    if (raw_subcmd == "--help" || raw_subcmd == "-h" || raw_subcmd == "help") {
        json info = mjbin::run_doctor();
        info["usage"] = "mjbin <doctor|verify|settle|lift-check|randomize|spatial|step|render|serve> [xml_file|-] [options]";
        emit_json(info, true);
        return 0;
    }
    if (raw_subcmd == "--version" || raw_subcmd == "-V" || raw_subcmd == "version") {
        emit_json(
            json{
                {"ok", true},
                {"version", "0.2.0"},
                {"mujoco_version", mj_versionString() ? std::string(mj_versionString()) : std::string("unknown")},
                {"static_build", true}
            },
            false
        );
        return 0;
    }

    const std::string op = normalize_op(raw_subcmd);
    bool pretty = false;
    std::size_t cache_models = 64;
    std::string xml_source;
    std::string inline_xml;
    bool has_inline_xml = false;
    json params = json::object();

    json req_dyn = json::array();
    json req_sup = json::array();
    json stationary_arr = json::array();
    json carried_arr = json::array();
    json target_bodies_arr = json::array();
    json cameras_arr = json::array();

    try {
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            auto require_next = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("missing value for argument " + flag);
                }
                return std::string(argv[++i]);
            };

            if (arg == "--pretty") {
                pretty = true;
            } else if (arg == "--cache-models") {
                int v = std::stoi(require_next(arg));
                cache_models = (v > 0) ? static_cast<std::size_t>(v) : 0;
            } else if (arg == "--xml-file") {
                xml_source = require_next(arg);
            } else if (arg == "--xml") {
                inline_xml = require_next(arg);
                has_inline_xml = true;
            } else if (arg == "--params-json") {
                json extra = json::parse(require_next(arg));
                if (!extra.is_object()) {
                    throw std::runtime_error("--params-json must be a JSON object");
                }
                for (auto it = extra.begin(); it != extra.end(); ++it) {
                    params[it.key()] = it.value();
                }
            } else if (arg == "--steps" || arg == "--settle-steps") {
                int v = std::stoi(require_next(arg));
                params["steps"] = v;
                params["settle_steps"] = v;
            } else if (arg == "--allow-static") {
                params["allow_static"] = true;
            } else if (arg == "--penetration-tol") {
                params["penetration_tol_m"] = std::stod(require_next(arg));
                params["collision_tol_m"] = params["penetration_tol_m"];
            } else if (arg == "--displacement-tol") {
                params["displacement_tol_m"] = std::stod(require_next(arg));
            } else if (arg == "--speed-tol") {
                params["speed_tol_mps"] = std::stod(require_next(arg));
            } else if (arg == "--require-dynamic") {
                for (const auto& item : split_csv(require_next(arg))) {
                    req_dyn.push_back(item);
                }
            } else if (arg == "--require-support") {
                for (const auto& item : split_csv(require_next(arg))) {
                    auto colon = item.find(':');
                    if (colon == std::string::npos || colon == 0 || colon + 1 >= item.size()) {
                        throw std::runtime_error("--require-support expects child:parent");
                    }
                    req_sup.push_back(json::array({item.substr(0, colon), item.substr(colon + 1)}));
                }
            } else if (arg == "--relax-penetration") {
                params["relax_penetration"] = true;
            } else if (arg == "--max-drop") {
                params["max_drop_m"] = std::stod(require_next(arg));
            } else if (arg == "--target-bodies") {
                for (const auto& item : split_csv(require_next(arg))) {
                    target_bodies_arr.push_back(item);
                }
            } else if (arg == "--out") {
                params["out"] = require_next(arg);
            } else if (arg == "--out-dir" || arg == "--render-dir") {
                std::string d = require_next(arg);
                params["out_dir"] = d;
                params["render_dir"] = d;
            } else if (arg == "--render") {
                params["render"] = true;
            } else if (arg == "--no-render") {
                params["render"] = false;
            } else if (arg == "--include-base64") {
                params["include_base64"] = true;
            } else if (arg == "--no-base64") {
                params["include_base64"] = false;
            } else if (arg == "--target") {
                params["target_body"] = require_next(arg);
            } else if (arg == "--stationary") {
                for (const auto& item : split_csv(require_next(arg))) {
                    stationary_arr.push_back(item);
                }
            } else if (arg == "--carried") {
                for (const auto& item : split_csv(require_next(arg))) {
                    carried_arr.push_back(item);
                }
            } else if (arg == "--height" || arg == "--lift-height") {
                double h = std::stod(require_next(arg));
                if (op == "render") {
                    params["height"] = static_cast<int>(h);
                } else {
                    params["lift_height_m"] = h;
                }
            } else if (arg == "--width") {
                params["width"] = std::stoi(require_next(arg));
            } else if (arg == "--image-height") {
                params["height"] = std::stoi(require_next(arg));
            } else if (arg == "--count") {
                params["count"] = std::stoi(require_next(arg));
            } else if (arg == "--seed") {
                params["seed"] = std::stoi(require_next(arg));
            } else if (arg == "--xy-jitter") {
                params["xy_jitter_m"] = std::stod(require_next(arg));
            } else if (arg == "--yaw-jitter") {
                params["yaw_jitter_deg"] = std::stod(require_next(arg));
            } else if (arg == "--max-attempts") {
                params["max_attempts"] = std::stoi(require_next(arg));
            } else if (arg == "--mass-scale") {
                auto vals = parse_double_csv(require_next(arg));
                if (vals.size() == 2) {
                    params["mass_scale_range"] = json::array({vals[0], vals[1]});
                } else {
                    throw std::runtime_error("--mass-scale expects min,max");
                }
            } else if (arg == "--friction-scale") {
                auto vals = parse_double_csv(require_next(arg));
                if (vals.size() == 2) {
                    params["friction_scale_range"] = json::array({vals[0], vals[1]});
                } else {
                    throw std::runtime_error("--friction-scale expects min,max");
                }
            } else if (arg == "--camera") {
                params["camera"] = require_next(arg);
            } else if (arg == "--cameras") {
                for (const auto& item : split_csv(require_next(arg))) {
                    cameras_arr.push_back(item);
                }
            } else if (arg == "--collision-tol") {
                params["collision_tol_m"] = std::stod(require_next(arg));
            } else if (arg == "--floating-tol") {
                params["floating_tol_m"] = std::stod(require_next(arg));
            } else if (arg == "--qpos") {
                params["qpos"] = parse_double_csv(require_next(arg));
            } else if (arg == "--qvel") {
                params["qvel"] = parse_double_csv(require_next(arg));
            } else if (arg == "--ctrl") {
                params["ctrl"] = parse_double_csv(require_next(arg));
            } else if (arg == "-" || arg.empty() || arg[0] != '-') {
                if (!xml_source.empty()) {
                    throw std::runtime_error("unexpected extra positional argument: " + arg);
                }
                xml_source = arg;
            } else {
                throw std::runtime_error("unknown flag: " + arg);
            }
        }

        if (!req_dyn.empty()) {
            params["required_dynamic"] = req_dyn;
        }
        if (!req_sup.empty()) {
            params["required_supports"] = req_sup;
        }
        if (!stationary_arr.empty()) {
            params["stationary_bodies"] = stationary_arr;
        }
        if (!carried_arr.empty()) {
            params["carried_bodies"] = carried_arr;
        }
        if (!target_bodies_arr.empty()) {
            params["target_bodies"] = target_bodies_arr;
        }
        if (!cameras_arr.empty()) {
            params["cameras"] = cameras_arr;
        }

        if (op == "serve") {
            return run_serve_loop(cache_models);
        }
        if (op == "doctor") {
            emit_json(mjbin::run_doctor(), pretty);
            return 0;
        }

        static const std::vector<std::string> kKnownOps = {
            "verify", "settle", "lift-check", "randomize", "spatial", "step", "render"
        };
        bool known = false;
        for (const auto& k : kKnownOps) {
            if (op == k) {
                known = true;
                break;
            }
        }
        if (!known) {
            emit_json(json{{"ok", false}, {"error", "unknown subcommand: " + raw_subcmd}}, pretty);
            return 1;
        }

        std::string xml;
        if (has_inline_xml) {
            xml = std::move(inline_xml);
        } else if (xml_source == "-") {
            xml = read_all_stdin();
        } else if (!xml_source.empty()) {
            std::string f_err;
            if (!mjbin::read_file_bytes(xml_source, xml, f_err)) {
                emit_json(json{{"ok", false}, {"error", f_err}}, pretty);
                return 1;
            }
        } else {
            emit_json(
                json{{"ok", false}, {"error", "missing XML input (pass file path, '-', --xml-file, or --xml)"}},
                pretty
            );
            return 1;
        }

        int exit_code = 0;
        json out = dispatch_op(op, xml, params, exit_code);
        emit_json(out, pretty);
        return exit_code;
    } catch (const std::exception& ex) {
        emit_json(json{{"ok", false}, {"error", std::string(ex.what())}}, pretty);
        return 1;
    }
}
