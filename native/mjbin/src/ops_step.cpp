#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

namespace mjbin {
namespace {

struct MjDataDeleter {
    void operator()(mjData* d) const {
        if (d != nullptr) {
            mj_deleteData(d);
        }
    }
};

double round_dec(double val, int decimals) {
    if (!std::isfinite(val)) {
        return 0.0;
    }
    double factor = std::pow(10.0, decimals);
    double r = std::round(val * factor) / factor;
    return (r == 0.0) ? 0.0 : r;
}

} // namespace

json run_step(const std::string& xml, const json& params, int& cli_exit_code) {
    std::string compile_err;
    CachedModelHandle handle = global_model_cache().acquire_readonly(xml, "", compile_err);
    if (handle.model == nullptr) {
        cli_exit_code = 1;
        return json{
            {"ok", false},
            {"error", "MuJoCo compile error: " + compile_err}
        };
    }
    const mjModel* model = handle.model;
    std::unique_ptr<mjData, MjDataDeleter> data(mj_makeData(model));
    if (!data) {
        cli_exit_code = 1;
        return json{
            {"ok", false},
            {"error", "mj_makeData returned null"}
        };
    }

    if (params.contains("qpos") && params["qpos"].is_array()) {
        const auto& arr = params["qpos"];
        if (static_cast<int>(arr.size()) != model->nq) {
            cli_exit_code = 1;
            return json{
                {"ok", false},
                {"error", "qpos length mismatch: expected " + std::to_string(model->nq) + ", got " + std::to_string(arr.size())}
            };
        }
        for (int i = 0; i < model->nq; ++i) {
            data->qpos[i] = static_cast<mjtNum>(arr[i].get<double>());
        }
    }

    if (params.contains("qvel") && params["qvel"].is_array()) {
        const auto& arr = params["qvel"];
        if (static_cast<int>(arr.size()) != model->nv) {
            cli_exit_code = 1;
            return json{
                {"ok", false},
                {"error", "qvel length mismatch: expected " + std::to_string(model->nv) + ", got " + std::to_string(arr.size())}
            };
        }
        for (int i = 0; i < model->nv; ++i) {
            data->qvel[i] = static_cast<mjtNum>(arr[i].get<double>());
        }
    }

    if (params.contains("ctrl") && params["ctrl"].is_array()) {
        const auto& arr = params["ctrl"];
        if (static_cast<int>(arr.size()) != model->nu) {
            cli_exit_code = 1;
            return json{
                {"ok", false},
                {"error", "ctrl length mismatch: expected " + std::to_string(model->nu) + ", got " + std::to_string(arr.size())}
            };
        }
        for (int i = 0; i < model->nu; ++i) {
            data->ctrl[i] = static_cast<mjtNum>(arr[i].get<double>());
        }
    }

    int steps = std::max(0, params.value("steps", 1));
    if (steps == 0) {
        mj_forward(model, data.get());
    } else {
        for (int i = 0; i < steps; ++i) {
            mj_step(model, data.get());
        }
        mj_forward(model, data.get());
    }

    bool finite = true;
    for (int i = 0; i < model->nq && finite; ++i) {
        if (!std::isfinite(static_cast<double>(data->qpos[i]))) {
            finite = false;
        }
    }
    for (int i = 0; i < model->nv && finite; ++i) {
        if (!std::isfinite(static_cast<double>(data->qvel[i]))) {
            finite = false;
        }
    }

    double max_pen = 0.0;
    for (int i = 0; i < data->ncon; ++i) {
        double dist = static_cast<double>(data->contact[i].dist);
        if (dist < 0.0 && -dist > max_pen) {
            max_pen = -dist;
        }
    }

    json qpos_out = json::array();
    for (int i = 0; i < model->nq; ++i) {
        qpos_out.push_back(round_dec(static_cast<double>(data->qpos[i]), 7));
    }
    json qvel_out = json::array();
    for (int i = 0; i < model->nv; ++i) {
        qvel_out.push_back(round_dec(static_cast<double>(data->qvel[i]), 7));
    }

    json body_poses = json::object();
    for (int bid = 1; bid < model->nbody; ++bid) {
        const char* raw_name = mj_id2name(model, mjOBJ_BODY, bid);
        std::string bname = (raw_name && raw_name[0] != '\0')
            ? std::string(raw_name)
            : ("body_" + std::to_string(bid));
        body_poses[bname] = json{
            {"pos_m", json::array({
                round_dec(static_cast<double>(data->xpos[3 * bid + 0]), 6),
                round_dec(static_cast<double>(data->xpos[3 * bid + 1]), 6),
                round_dec(static_cast<double>(data->xpos[3 * bid + 2]), 6)
            })},
            {"quat_wxyz", json::array({
                round_dec(static_cast<double>(data->xquat[4 * bid + 0]), 6),
                round_dec(static_cast<double>(data->xquat[4 * bid + 1]), 6),
                round_dec(static_cast<double>(data->xquat[4 * bid + 2]), 6),
                round_dec(static_cast<double>(data->xquat[4 * bid + 3]), 6)
            })}
        };
    }

    cli_exit_code = finite ? 0 : 2;
    return json{
        {"ok", finite},
        {"steps_run", steps},
        {"sim_time_s", round_dec(static_cast<double>(data->time), 6)},
        {"finite_state", finite},
        {"nq", model->nq},
        {"nv", model->nv},
        {"nu", model->nu},
        {"qpos", qpos_out},
        {"qvel", qvel_out},
        {"body_poses", body_poses},
        {"max_penetration_m", round_dec(max_pen, 6)}
    };
}

} // namespace mjbin
