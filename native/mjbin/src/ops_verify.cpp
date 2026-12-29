#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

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

std::string body_name_or_fallback(const mjModel* model, int body_id) {
    const char* raw = mj_id2name(model, mjOBJ_BODY, body_id);
    if (raw != nullptr && raw[0] != '\0') {
        return std::string(raw);
    }
    return "body_" + std::to_string(body_id);
}

double max_contact_penetration(const mjData* data) {
    double worst = 0.0;
    for (int i = 0; i < data->ncon; ++i) {
        double dist = static_cast<double>(data->contact[i].dist);
        if (dist < 0.0 && -dist > worst) {
            worst = -dist;
        }
    }
    return worst;
}

struct StaticOverlapItem {
    std::string body_a;
    std::string body_b;
    double penetration_m = 0.0;
};

std::vector<StaticOverlapItem> compute_fixture_overlaps(
    const mjModel* model,
    const mjData* data,
    double tolerance
) {
    std::vector<int> ids;
    std::set<int> distinct_roots;
    for (int g = 0; g < model->ngeom; ++g) {
        int active = model->geom_contype[g] | model->geom_conaffinity[g];
        if (active == 0) {
            continue;
        }
        int bid = model->geom_bodyid[g];
        if (model->body_weldid[bid] == 0) {
            ids.push_back(g);
            distinct_roots.insert(model->body_rootid[bid]);
        }
    }
    if (distinct_roots.size() < 2) {
        return {};
    }

    std::map<std::pair<std::string, std::string>, double> overlaps;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        int g = ids[i];
        int bg = model->geom_bodyid[g];
        int rg = model->body_rootid[bg];
        double rbound_g = static_cast<double>(model->geom_rbound[g]);
        const mjtNum* pg = data->geom_xpos + 3 * g;

        for (std::size_t j = i + 1; j < ids.size(); ++j) {
            int h = ids[j];
            int bh = model->geom_bodyid[h];
            int rh = model->body_rootid[bh];
            if (rg == rh) {
                continue;
            }
            double rbound_h = static_cast<double>(model->geom_rbound[h]);
            if (rbound_g != 0.0 && rbound_h != 0.0) {
                const mjtNum* ph = data->geom_xpos + 3 * h;
                double dx = static_cast<double>(ph[0] - pg[0]);
                double dy = static_cast<double>(ph[1] - pg[1]);
                double dz = static_cast<double>(ph[2] - pg[2]);
                double rsum = rbound_g + rbound_h;
                if (dx * dx + dy * dy + dz * dz > rsum * rsum) {
                    continue;
                }
            }
            bool compat = ((model->geom_contype[g] & model->geom_conaffinity[h]) != 0)
                       || ((model->geom_contype[h] & model->geom_conaffinity[g]) != 0);
            if (!compat) {
                continue;
            }
            double depth = -static_cast<double>(mj_geomDistance(model, data, g, h, 0.01, nullptr));
            if (depth > tolerance) {
                std::string na = body_name_or_fallback(model, bg);
                std::string nb = body_name_or_fallback(model, bh);
                if (nb < na) {
                    std::swap(na, nb);
                }
                auto key = std::make_pair(na, nb);
                auto it = overlaps.find(key);
                if (it == overlaps.end() || depth > it->second) {
                    overlaps[key] = depth;
                }
            }
        }
    }

    std::vector<StaticOverlapItem> out;
    out.reserve(overlaps.size());
    for (const auto& kv : overlaps) {
        out.push_back(StaticOverlapItem{kv.first.first, kv.first.second, kv.second});
    }
    std::sort(out.begin(), out.end(), [](const StaticOverlapItem& a, const StaticOverlapItem& b) {
        if (a.penetration_m != b.penetration_m) {
            return a.penetration_m > b.penetration_m;
        }
        if (a.body_a != b.body_a) {
            return a.body_a < b.body_a;
        }
        return a.body_b < b.body_b;
    });
    return out;
}

void sample_loaded_contacts(
    const mjModel* model,
    const mjData* data,
    std::set<std::pair<std::string, std::string>>& out_contacts,
    std::set<std::pair<std::string, std::string>>& out_supports
) {
    out_contacts.clear();
    out_supports.clear();
    mjtNum force[6] = {0};
    for (int idx = 0; idx < data->ncon; ++idx) {
        const mjContact& c = data->contact[idx];
        if (c.efc_address < 0 || c.geom[0] < 0 || c.geom[1] < 0) {
            continue;
        }
        mj_contactForce(model, data, idx, force);
        if (static_cast<double>(force[0]) <= 1e-7) {
            continue;
        }
        int b0 = model->geom_bodyid[c.geom[0]];
        int b1 = model->geom_bodyid[c.geom[1]];
        std::string a = body_name_or_fallback(model, b0);
        std::string b = body_name_or_fallback(model, b1);
        if (a <= b) {
            out_contacts.emplace(a, b);
        } else {
            out_contacts.emplace(b, a);
        }
        double fz = static_cast<double>(c.frame[2]);
        if (std::abs(fz) > 0.15) {
            if (fz > 0.0) {
                out_supports.emplace(b, a);
            } else {
                out_supports.emplace(a, b);
            }
        }
    }
}

} // namespace

json run_verify(const std::string& xml, const json& params, int& cli_exit_code) {
    const std::string xml_sha = sha256_hex(xml);

    auto make_compile_failure = [&](const std::string& err_msg) -> json {
        cli_exit_code = 1;
        return json{
            {"compiled", false},
            {"xml_sha256", xml_sha},
            {"error", err_msg},
            {"body_count", 0},
            {"free_body_count", 0},
            {"free_body_names", json::array()},
            {"settle_steps", 0},
            {"sim_time_s", 0.0},
            {"finite_state", false},
            {"solver_warnings", json::array()},
            {"contact_pairs", json::array()},
            {"support_pairs", json::array()},
            {"static_overlaps", json::array()},
            {"physics_review_version", 2},
            {"initial_contact_count", 0},
            {"initial_max_penetration_m", 0.0},
            {"final_max_penetration_m", 0.0},
            {"max_displacement_m", 0.0},
            {"max_linear_speed_mps", 0.0},
            {"fallen_bodies", json::array()},
            {"moved_bodies", json::array()},
            {"renders", json::array()},
            {"render_error", nullptr},
            {"settled_stable", false},
            {"failure_reasons", json::array()},
            {"training_eligible", false},
            {"score", 0.0}
        };
    };

    bool allow_static = params.value("allow_static", false);
    int settle_steps = params.value("settle_steps", params.value("steps", 150));
    double penetration_tol_m = params.value("penetration_tol_m", 0.005);
    double displacement_tol_m = params.value("displacement_tol_m", 0.08);
    double speed_tol_mps = params.value("speed_tol_mps", 0.05);

    std::vector<std::string> required_dynamic;
    if (params.contains("required_dynamic") && params["required_dynamic"].is_array()) {
        for (const auto& item : params["required_dynamic"]) {
            if (item.is_string()) {
                required_dynamic.push_back(item.get<std::string>());
            }
        }
    }

    std::vector<std::pair<std::string, std::string>> required_supports;
    if (params.contains("required_supports") && params["required_supports"].is_array()) {
        for (const auto& item : params["required_supports"]) {
            if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
                required_supports.emplace_back(item[0].get<std::string>(), item[1].get<std::string>());
            }
        }
    }

    std::string compile_err;
    CachedModelHandle handle = global_model_cache().acquire_readonly(xml, xml_sha, compile_err);
    if (handle.model == nullptr) {
        return make_compile_failure("MuJoCo compile error: " + compile_err);
    }
    const mjModel* model = handle.model;
    std::unique_ptr<mjData, MjDataDeleter> data(mj_makeData(model));
    if (!data) {
        return make_compile_failure("MuJoCo compile error: mj_makeData returned null");
    }
    mj_forward(model, data.get());

    struct FreeBodyInfo {
        int body_id = 0;
        std::string name;
        std::array<double, 3> init_pos{};
    };
    std::vector<FreeBodyInfo> free_bodies;
    for (int bid = 1; bid < model->nbody; ++bid) {
        if (model->body_jntnum[bid] <= 0) {
            continue;
        }
        int jadr = model->body_jntadr[bid];
        if (model->jnt_type[jadr] == mjJNT_FREE) {
            FreeBodyInfo fb;
            fb.body_id = bid;
            fb.name = body_name_or_fallback(model, bid);
            fb.init_pos = {
                static_cast<double>(data->xpos[3 * bid + 0]),
                static_cast<double>(data->xpos[3 * bid + 1]),
                static_cast<double>(data->xpos[3 * bid + 2])
            };
            free_bodies.push_back(std::move(fb));
        }
    }

    const int init_contacts = data->ncon;
    const double init_penetration = max_contact_penetration(data.get());
    const auto static_overlaps = compute_fixture_overlaps(model, data.get(), penetration_tol_m);

    const int steps = std::max(0, settle_steps);
    const int window = std::min(8, steps);
    std::map<std::pair<std::string, std::string>, int> touched_counts;
    std::map<std::pair<std::string, std::string>, int> supported_counts;
    std::set<std::pair<std::string, std::string>> step_contacts;
    std::set<std::pair<std::string, std::string>> step_supports;

    for (int i = 0; i < steps; ++i) {
        mj_step(model, data.get());
        if (i >= steps - window) {
            sample_loaded_contacts(model, data.get(), step_contacts, step_supports);
            for (const auto& p : step_contacts) {
                touched_counts[p] += 1;
            }
            for (const auto& p : step_supports) {
                supported_counts[p] += 1;
            }
        }
    }
    mj_forward(model, data.get());

    const int min_samples = std::max(1, (window + 1) / 2);
    std::set<std::pair<std::string, std::string>> confirmed_supports;
    json contact_pairs_json = json::array();
    for (const auto& kv : touched_counts) {
        if (kv.second >= min_samples) {
            contact_pairs_json.push_back(json::array({kv.first.first, kv.first.second}));
        }
    }
    json support_pairs_json = json::array();
    for (const auto& kv : supported_counts) {
        if (kv.second >= min_samples) {
            confirmed_supports.insert(kv.first);
            support_pairs_json.push_back(json::array({kv.first.first, kv.first.second}));
        }
    }

    bool finite = true;
    for (int i = 0; i < model->nq; ++i) {
        if (!std::isfinite(static_cast<double>(data->qpos[i]))) {
            finite = false;
            break;
        }
    }
    if (finite) {
        for (int i = 0; i < model->nv; ++i) {
            if (!std::isfinite(static_cast<double>(data->qvel[i]))) {
                finite = false;
                break;
            }
        }
    }

    json warnings_json = json::array();
    for (int idx = 0; idx < mjNWARNING; ++idx) {
        if (data->warning[idx].number > 0) {
            warnings_json.push_back(
                "warning_" + std::to_string(idx) + "(count=" + std::to_string(data->warning[idx].number) + ")"
            );
        }
    }

    const double final_penetration = max_contact_penetration(data.get());

    double max_disp = 0.0;
    double max_speed = 0.0;
    json fallen_json = json::array();
    json moved_json = json::array();
    json free_names_json = json::array();
    std::unordered_set<std::string> free_name_set;

    for (const auto& fb : free_bodies) {
        free_names_json.push_back(fb.name);
        free_name_set.insert(fb.name);

        const int bid = fb.body_id;
        const double x1 = static_cast<double>(data->xpos[3 * bid + 0]);
        const double y1 = static_cast<double>(data->xpos[3 * bid + 1]);
        const double z1 = static_cast<double>(data->xpos[3 * bid + 2]);
        const double dx = x1 - fb.init_pos[0];
        const double dy = y1 - fb.init_pos[1];
        const double dz = z1 - fb.init_pos[2];
        const double disp = std::sqrt(dx * dx + dy * dy + dz * dz);

        const int jadr = model->body_jntadr[bid];
        const int dadr = model->jnt_dofadr[jadr];
        const double vx = static_cast<double>(data->qvel[dadr + 0]);
        const double vy = static_cast<double>(data->qvel[dadr + 1]);
        const double vz = static_cast<double>(data->qvel[dadr + 2]);
        const double speed = std::sqrt(vx * vx + vy * vy + vz * vz);

        max_disp = std::max(max_disp, disp);
        max_speed = std::max(max_speed, speed);

        if (z1 < -0.05) {
            fallen_json.push_back(fb.name);
        }
        if (disp > 0.01 || speed > 0.02 || z1 < -0.05) {
            moved_json.push_back(json{
                {"body", fb.name},
                {"initial_pos", json::array({
                    round_dec(fb.init_pos[0], 4),
                    round_dec(fb.init_pos[1], 4),
                    round_dec(fb.init_pos[2], 4)
                })},
                {"final_pos", json::array({
                    round_dec(x1, 4),
                    round_dec(y1, 4),
                    round_dec(z1, 4)
                })},
                {"displacement_m", round_dec(disp, 4)},
                {"final_speed_mps", round_dec(speed, 4)}
            });
        }
    }

    const bool pen_ok = (init_penetration <= penetration_tol_m) && (final_penetration <= penetration_tol_m);
    std::vector<std::string> failures;

    if (!static_overlaps.empty()) {
        failures.push_back("static_interpenetration");
    }
    for (const auto& req_sup : required_supports) {
        if (confirmed_supports.find(req_sup) == confirmed_supports.end()) {
            failures.push_back("unconfirmed_support: " + req_sup.first + " -> " + req_sup.second);
        }
    }
    if (free_bodies.empty() && !allow_static) {
        failures.push_back("no_free_bodies: restore <freejoint/> on movable objects");
    }

    std::set<std::string> missing_dyn;
    for (const auto& req_name : required_dynamic) {
        if (free_name_set.find(req_name) == free_name_set.end()) {
            missing_dyn.insert(req_name);
        }
    }
    for (const auto& mname : missing_dyn) {
        failures.push_back("missing_free_body: " + mname);
    }

    if (settle_steps <= 0) {
        failures.push_back("preview_only");
    } else if (!free_bodies.empty() && static_cast<double>(data->time) < 0.1) {
        failures.push_back("simulation_too_short");
    }

    if (!free_bodies.empty()) {
        const int flags = model->opt.disableflags;
        if (static_cast<double>(model->opt.gravity[2]) >= 0.0 || (flags & mjDSBL_GRAVITY) != 0) {
            failures.push_back("gravity_disabled");
        }
        if ((flags & (mjDSBL_CONTACT | mjDSBL_CONSTRAINT)) != 0) {
            failures.push_back("contacts_disabled");
        }
        std::unordered_set<int> collidable_welds;
        for (int g = 0; g < model->ngeom; ++g) {
            if ((model->geom_contype[g] | model->geom_conaffinity[g]) != 0) {
                collidable_welds.insert(model->body_weldid[model->geom_bodyid[g]]);
            }
        }
        for (const auto& fb : free_bodies) {
            if (collidable_welds.find(fb.body_id) == collidable_welds.end()) {
                failures.push_back("no_collision_geometry: " + fb.name);
            }
            if (static_cast<double>(model->body_gravcomp[fb.body_id]) >= 1.0) {
                failures.push_back("gravity_compensated: " + fb.name);
            }
        }
    }

    if (!finite || !warnings_json.empty()) {
        failures.push_back("invalid_simulation");
    }
    if (!fallen_json.empty()) {
        failures.push_back("fallen");
    }
    if (!pen_ok) {
        failures.push_back("penetration");
    }
    if (max_disp > displacement_tol_m || max_speed > speed_tol_mps) {
        failures.push_back("unstable_motion");
    }

    const bool stable = failures.empty();

    double score = 0.25;
    if (finite && warnings_json.empty()) {
        score += 0.20;
    }
    if (fallen_json.empty()) {
        score += 0.15;
    }
    if (pen_ok) {
        score += 0.20;
    }
    if (max_disp <= displacement_tol_m && max_speed <= speed_tol_mps) {
        score += 0.20;
    }

    if (free_bodies.empty() || settle_steps <= 0) {
        score = std::min(score, 0.25);
    } else if (!stable) {
        score = std::min(score, 0.75);
    }

    const bool training_eligible =
        stable && !free_bodies.empty() && settle_steps >= 150 && static_cast<double>(data->time) >= 0.1;

    json static_overlaps_json = json::array();
    for (const auto& item : static_overlaps) {
        static_overlaps_json.push_back(json{
            {"bodies", json::array({item.body_a, item.body_b})},
            {"penetration_m", round_dec(item.penetration_m, 6)}
        });
    }

    json failures_json = json::array();
    for (const auto& f : failures) {
        failures_json.push_back(f);
    }

    json renders_json = json::array();
    json render_err_json = nullptr;
    if (params.value("render", false) && finite) {
        int r_exit = 0;
        json r_params = json{
            {"width", params.value("width", 512)},
            {"height", params.value("height", 384)},
            {"include_base64", params.value("include_base64", true)}
        };
        if (params.contains("render_dir") && params["render_dir"].is_string()) {
            r_params["out_dir"] = params["render_dir"];
        }
        if (params.contains("cameras")) {
            r_params["cameras"] = params["cameras"];
        }
        json r_res = run_render(xml, r_params, r_exit);
        if (r_res.value("ok", false) && r_res.contains("renders") && r_res["renders"].is_array()) {
            renders_json = r_res["renders"];
        } else if (r_res.contains("error") && r_res["error"].is_string()) {
            render_err_json = r_res["error"];
        }
    }

    cli_exit_code = stable ? 0 : 2;
    return json{
        {"compiled", true},
        {"xml_sha256", xml_sha},
        {"error", nullptr},
        {"body_count", std::max(0, model->nbody - 1)},
        {"free_body_count", static_cast<int>(free_bodies.size())},
        {"free_body_names", free_names_json},
        {"settle_steps", settle_steps},
        {"sim_time_s", round_dec(static_cast<double>(data->time), 6)},
        {"finite_state", finite},
        {"solver_warnings", warnings_json},
        {"contact_pairs", contact_pairs_json},
        {"support_pairs", support_pairs_json},
        {"static_overlaps", static_overlaps_json},
        {"physics_review_version", 2},
        {"initial_contact_count", init_contacts},
        {"initial_max_penetration_m", round_dec(init_penetration, 6)},
        {"final_max_penetration_m", round_dec(final_penetration, 6)},
        {"max_displacement_m", round_dec(max_disp, 6)},
        {"max_linear_speed_mps", round_dec(max_speed, 6)},
        {"fallen_bodies", fallen_json},
        {"moved_bodies", moved_json},
        {"renders", renders_json},
        {"render_error", render_err_json},
        {"settled_stable", stable},
        {"failure_reasons", failures_json},
        {"training_eligible", training_eligible},
        {"score", round_dec(score, 4)}
    };
}

} // namespace mjbin
