#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mjbin {

namespace {

constexpr double kPi = 3.14159265358979323846;

double round_dec(double val, int decimals) {
    double factor = std::pow(10.0, decimals);
    return std::round(val * factor) / factor;
}

std::string fmt_fixed_4(double val) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", val);
    return std::string(buf);
}

bool is_free_body(const mjModel* m, int bid) {
    if (bid <= 0 || bid >= m->nbody || m->body_jntnum[bid] <= 0) {
        return false;
    }
    int jadr = m->body_jntadr[bid];
    return m->jnt_type[jadr] == mjJNT_FREE;
}

double param_double(const json& params, const char* k1, const char* k2, double def_val) {
    if (params.is_object()) {
        if (k1 && params.contains(k1) && params[k1].is_number()) {
            return params[k1].get<double>();
        }
        if (k2 && params.contains(k2) && params[k2].is_number()) {
            return params[k2].get<double>();
        }
    }
    return def_val;
}

int param_int(const json& params, const char* k1, const char* k2, int def_val) {
    if (params.is_object()) {
        if (k1 && params.contains(k1) && params[k1].is_number()) {
            return params[k1].get<int>();
        }
        if (k2 && params.contains(k2) && params[k2].is_number()) {
            return params[k2].get<int>();
        }
    }
    return def_val;
}

std::string param_string(const json& params, const char* k1, const char* k2) {
    if (params.is_object()) {
        if (k1 && params.contains(k1) && params[k1].is_string()) {
            return params[k1].get<std::string>();
        }
        if (k2 && params.contains(k2) && params[k2].is_string()) {
            return params[k2].get<std::string>();
        }
    }
    return {};
}

std::vector<std::string> param_string_list(const json& params, const char* k1, const char* k2) {
    std::vector<std::string> out;
    if (!params.is_object()) {
        return out;
    }
    const json* arr = nullptr;
    if (k1 && params.contains(k1) && params[k1].is_array()) {
        arr = &params[k1];
    } else if (k2 && params.contains(k2) && params[k2].is_array()) {
        arr = &params[k2];
    }
    if (arr) {
        for (const auto& item : *arr) {
            if (item.is_string()) {
                std::string s = item.get<std::string>();
                if (!s.empty()) {
                    out.push_back(s);
                }
            }
        }
    }
    return out;
}

json make_fail_response(const std::string& target_body, const std::string& msg) {
    return json{
        {"passed", false},
        {"target_body", target_body},
        {"lifted_dz_m", 0.0},
        {"stationary_displacements_m", json::object()},
        {"carried_dz_m", json::object()},
        {"failures", json::array({msg})},
    };
}

struct ModelDeleter {
    void operator()(mjModel* m) const {
        if (m) mj_deleteModel(m);
    }
};

struct DataDeleter {
    void operator()(mjData* d) const {
        if (d) mj_deleteData(d);
    }
};

} // namespace

json run_lift_check(const std::string& xml, const json& params, int& cli_exit_code) {
    std::string target_body = param_string(params, "target_body", "target");
    std::vector<std::string> stationary_bodies =
        param_string_list(params, "stationary_bodies", "stationary");
    std::vector<std::string> carried_bodies =
        param_string_list(params, "carried_bodies", "carried");
    double lift_height_m = param_double(params, "lift_height_m", "height", 0.12);
    int steps = param_int(params, "steps", "settle_steps", 120);

    if (target_body.empty()) {
        cli_exit_code = 1;
        return make_fail_response("", "missing_target_body");
    }

    std::string compile_err;
    auto handle = global_model_cache().acquire_readonly(xml, "", compile_err);
    if (!handle.model) {
        cli_exit_code = 1;
        return make_fail_response(target_body, "compile_error: " + compile_err);
    }
    mjModel* model = handle.model;
    std::unique_ptr<mjData, DataDeleter> data(mj_makeData(model));
    if (!data) {
        cli_exit_code = 1;
        return make_fail_response(target_body, "compile_error: mj_makeData failed");
    }
    mj_forward(model, data.get());

    int target_id = mj_name2id(model, mjOBJ_BODY, target_body.c_str());
    if (target_id <= 0) {
        cli_exit_code = 2;
        return make_fail_response(target_body, "unknown_target_body: " + target_body);
    }
    if (!is_free_body(model, target_id)) {
        cli_exit_code = 2;
        return make_fail_response(target_body, "target_not_free_body: " + target_body);
    }

    std::vector<std::string> failures;
    std::map<std::string, int> stationary_ids;
    for (const auto& sname : stationary_bodies) {
        int sid = mj_name2id(model, mjOBJ_BODY, sname.c_str());
        if (sid <= 0) {
            failures.push_back("unknown_stationary_body: " + sname);
        } else {
            stationary_ids[sname] = sid;
        }
    }

    std::map<std::string, int> carried_ids;
    for (const auto& cname : carried_bodies) {
        int cid = mj_name2id(model, mjOBJ_BODY, cname.c_str());
        if (cid <= 0) {
            failures.push_back("unknown_carried_body: " + cname);
        } else {
            carried_ids[cname] = cid;
            if (!is_free_body(model, cid)) {
                failures.push_back("carried_not_free_body: " + cname);
            }
        }
    }

    // Check initial t=0 penetration (> 5mm) between target root and stationary roots
    int target_root = model->body_rootid[target_id];
    std::map<std::string, int> stat_roots;
    for (const auto& kv : stationary_ids) {
        stat_roots[kv.first] = model->body_rootid[kv.second];
    }
    std::map<std::string, double> init_pens;
    for (int i = 0; i < data->ncon; ++i) {
        const mjContact& con = data->contact[i];
        double dist = static_cast<double>(con.dist);
        if (dist >= -0.005) {
            continue;
        }
        int g1 = con.geom[0];
        int g2 = con.geom[1];
        if (g1 < 0 || g2 < 0) {
            continue;
        }
        int r1 = model->body_rootid[model->geom_bodyid[g1]];
        int r2 = model->body_rootid[model->geom_bodyid[g2]];
        for (const auto& kv : stat_roots) {
            int sroot = kv.second;
            if ((r1 == target_root && r2 == sroot) || (r2 == target_root && r1 == sroot)) {
                double pen = -dist;
                auto it = init_pens.find(kv.first);
                if (it == init_pens.end() || pen > it->second) {
                    init_pens[kv.first] = pen;
                }
            }
        }
    }
    for (const auto& kv : init_pens) {
        failures.push_back(
            "initial_penetration: " + target_body + "<->" + kv.first + " (" +
            fmt_fixed_4(kv.second) + "m)");
    }

    int jnt_adr = model->body_jntadr[target_id];
    int q_adr = model->jnt_qposadr[jnt_adr];
    int d_adr = model->jnt_dofadr[jnt_adr];

    double target_pos0[3] = {
        static_cast<double>(data->xpos[3 * target_id + 0]),
        static_cast<double>(data->xpos[3 * target_id + 1]),
        static_cast<double>(data->xpos[3 * target_id + 2]),
    };
    double qpos0[3] = {
        static_cast<double>(data->qpos[q_adr + 0]),
        static_cast<double>(data->qpos[q_adr + 1]),
        static_cast<double>(data->qpos[q_adr + 2]),
    };
    mjtNum quat0[4] = {
        data->qpos[q_adr + 3],
        data->qpos[q_adr + 4],
        data->qpos[q_adr + 5],
        data->qpos[q_adr + 6],
    };

    struct Vec3d {
        double x, y, z;
    };
    std::map<std::string, Vec3d> stat_pos0;
    std::map<std::string, double> stat_max_disp;
    for (const auto& kv : stationary_ids) {
        int sid = kv.second;
        stat_pos0[kv.first] = Vec3d{
            static_cast<double>(data->xpos[3 * sid + 0]),
            static_cast<double>(data->xpos[3 * sid + 1]),
            static_cast<double>(data->xpos[3 * sid + 2]),
        };
        stat_max_disp[kv.first] = 0.0;
    }

    std::map<std::string, Vec3d> carried_pos0;
    for (const auto& kv : carried_ids) {
        int cid = kv.second;
        carried_pos0[kv.first] = Vec3d{
            static_cast<double>(data->xpos[3 * cid + 0]),
            static_cast<double>(data->xpos[3 * cid + 1]),
            static_cast<double>(data->xpos[3 * cid + 2]),
        };
    }

    double m_target = std::max(0.05, static_cast<double>(model->body_subtreemass[target_id]));
    double m_carried = 0.0;
    for (const auto& kv : carried_ids) {
        m_carried += std::max(0.0, static_cast<double>(model->body_subtreemass[kv.second]));
    }
    double m_dyn_total = 0.0;
    for (int b = 1; b < model->nbody; ++b) {
        if (is_free_body(model, b)) {
            m_dyn_total += static_cast<double>(model->body_mass[b]);
        }
    }
    double m_servo = std::max(0.08, m_target + m_carried);
    double kp_lin = m_servo * 1600.0;
    double kd_lin = m_servo * 80.0;
    double ki_z = m_servo * 4200.0;
    double max_int_f = 15.0 * std::max(0.4, m_dyn_total);
    double max_force = std::max(25.0, 32.0 * std::max(0.3, m_servo + 0.5 * m_dyn_total));

    double ix = static_cast<double>(model->body_inertia[3 * target_id + 0]);
    double iy = static_cast<double>(model->body_inertia[3 * target_id + 1]);
    double iz = static_cast<double>(model->body_inertia[3 * target_id + 2]);
    double i_eff = std::max(2e-4, std::max({ix, iy, iz}));
    double kp_rot = i_eff * 1200.0;
    double kd_rot = i_eff * 65.0;
    double max_torque = std::max(4.0, 20.0 * m_servo);

    int total_steps = std::max(20, steps);
    int ramp_steps = std::max(12, static_cast<int>(total_steps * 0.75));
    double dt = static_cast<double>(model->opt.timestep);
    if (dt <= 0.0) dt = 0.002;
    double ramp_time = ramp_steps * dt;
    double lift_h = lift_height_m;
    double z_int = 0.0;
    mjtNum rot_err[3] = {0, 0, 0};

    for (int step_i = 0; step_i < total_steps; ++step_i) {
        double z_off = 0.0;
        double vz_des = 0.0;
        if (step_i < ramp_steps) {
            double tau = static_cast<double>(step_i + 1) / static_cast<double>(ramp_steps);
            z_off = 0.5 * (1.0 - std::cos(kPi * tau)) * lift_h;
            vz_des = (0.5 * kPi / ramp_time) * std::sin(kPi * tau) * lift_h;
        } else {
            z_off = lift_h;
            vz_des = 0.0;
        }

        double cur_px = static_cast<double>(data->qpos[q_adr + 0]);
        double cur_py = static_cast<double>(data->qpos[q_adr + 1]);
        double cur_pz = static_cast<double>(data->qpos[q_adr + 2]);
        const mjtNum* cur_quat = &data->qpos[q_adr + 3];
        double vx = static_cast<double>(data->qvel[d_adr + 0]);
        double vy = static_cast<double>(data->qvel[d_adr + 1]);
        double vz = static_cast<double>(data->qvel[d_adr + 2]);
        double wx = static_cast<double>(data->qvel[d_adr + 3]);
        double wy = static_cast<double>(data->qvel[d_adr + 4]);
        double wz = static_cast<double>(data->qvel[d_adr + 5]);

        double ex = qpos0[0] - cur_px;
        double ey = qpos0[1] - cur_py;
        double ez = (qpos0[2] + z_off) - cur_pz;
        z_int = std::max(-max_int_f, std::min(max_int_f, z_int + ki_z * ez * dt));

        double fx = static_cast<double>(data->qfrc_bias[d_adr + 0]) + kp_lin * ex - kd_lin * vx;
        double fy = static_cast<double>(data->qfrc_bias[d_adr + 1]) + kp_lin * ey - kd_lin * vy;
        double fz = static_cast<double>(data->qfrc_bias[d_adr + 2]) + kp_lin * ez +
                    kd_lin * (vz_des - vz) + z_int;
        double fnorm = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (fnorm > max_force && fnorm > 1e-9) {
            double sc = max_force / fnorm;
            fx *= sc;
            fy *= sc;
            fz *= sc;
        }

        mju_subQuat(rot_err, quat0, cur_quat);
        double tx = static_cast<double>(data->qfrc_bias[d_adr + 3]) +
                    kp_rot * static_cast<double>(rot_err[0]) - kd_rot * wx;
        double ty = static_cast<double>(data->qfrc_bias[d_adr + 4]) +
                    kp_rot * static_cast<double>(rot_err[1]) - kd_rot * wy;
        double tz = static_cast<double>(data->qfrc_bias[d_adr + 5]) +
                    kp_rot * static_cast<double>(rot_err[2]) - kd_rot * wz;
        double tnorm = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tnorm > max_torque && tnorm > 1e-9) {
            double sc = max_torque / tnorm;
            tx *= sc;
            ty *= sc;
            tz *= sc;
        }

        mju_zero(data->qfrc_applied, model->nv);
        data->qfrc_applied[d_adr + 0] = static_cast<mjtNum>(fx);
        data->qfrc_applied[d_adr + 1] = static_cast<mjtNum>(fy);
        data->qfrc_applied[d_adr + 2] = static_cast<mjtNum>(fz);
        data->qfrc_applied[d_adr + 3] = static_cast<mjtNum>(tx);
        data->qfrc_applied[d_adr + 4] = static_cast<mjtNum>(ty);
        data->qfrc_applied[d_adr + 5] = static_cast<mjtNum>(tz);

        mj_step(model, data.get());

        for (const auto& kv : stationary_ids) {
            int sid = kv.second;
            const Vec3d& p0 = stat_pos0[kv.first];
            double dx = static_cast<double>(data->xpos[3 * sid + 0]) - p0.x;
            double dy = static_cast<double>(data->xpos[3 * sid + 1]) - p0.y;
            double dz = static_cast<double>(data->xpos[3 * sid + 2]) - p0.z;
            double disp = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (disp > stat_max_disp[kv.first]) {
                stat_max_disp[kv.first] = disp;
            }
        }
    }

    mju_zero(data->qfrc_applied, model->nv);
    mj_forward(model, data.get());

    bool finite_ok = true;
    for (int i = 0; i < model->nq; ++i) {
        if (!std::isfinite(static_cast<double>(data->qpos[i]))) {
            finite_ok = false;
            break;
        }
    }
    if (finite_ok) {
        for (int i = 0; i < model->nv; ++i) {
            if (!std::isfinite(static_cast<double>(data->qvel[i]))) {
                finite_ok = false;
                break;
            }
        }
    }
    if (!finite_ok) {
        failures.push_back("non_finite_state");
    }

    double lifted_dz = static_cast<double>(data->xpos[3 * target_id + 2]) - target_pos0[2];
    if (lifted_dz < 0.7 * lift_h) {
        failures.push_back(
            "insufficient_lift: " + target_body + " dz=" + fmt_fixed_4(lifted_dz) + "m (< " +
            fmt_fixed_4(0.7 * lift_h) + "m)");
    }

    json stationary_out = json::object();
    for (const auto& sname : stationary_bodies) {
        auto it = stat_max_disp.find(sname);
        if (it != stat_max_disp.end()) {
            double disp_val = it->second;
            stationary_out[sname] = round_dec(disp_val, 5);
            if (disp_val >= 0.02) {
                failures.push_back(
                    "stationary_moved: " + sname + " moved " + fmt_fixed_4(disp_val) +
                    "m (>= 0.0200m)");
            }
        }
    }

    json carried_out = json::object();
    for (const auto& cname : carried_bodies) {
        auto it = carried_ids.find(cname);
        if (it != carried_ids.end()) {
            int cid = it->second;
            double cdz = static_cast<double>(data->xpos[3 * cid + 2]) - carried_pos0[cname].z;
            carried_out[cname] = round_dec(cdz, 5);
            if (cdz < 0.5 * lift_h) {
                failures.push_back(
                    "carried_not_lifted: " + cname + " dz=" + fmt_fixed_4(cdz) + "m (< " +
                    fmt_fixed_4(0.5 * lift_h) + "m)");
            }
        }
    }

    bool passed = failures.empty();
    cli_exit_code = passed ? 0 : 2;
    return json{
        {"passed", passed},
        {"target_body", target_body},
        {"lifted_dz_m", round_dec(lifted_dz, 5)},
        {"stationary_displacements_m", stationary_out},
        {"carried_dz_m", carried_out},
        {"failures", failures},
    };
}

} // namespace mjbin
