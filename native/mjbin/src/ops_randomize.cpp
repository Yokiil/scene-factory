#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <tinyxml2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mjbin {

namespace {

constexpr double kPi = 3.14159265358979323846;

double round_dec(double val, int decimals) {
    double factor = std::pow(10.0, decimals);
    return std::round(val * factor) / factor;
}

std::string fmt_9g(const double* vals, int n) {
    std::string out;
    char buf[64];
    for (int i = 0; i < n; ++i) {
        if (i > 0) out.push_back(' ');
        std::snprintf(buf, sizeof(buf), "%.9g", vals[i]);
        out += buf;
    }
    return out;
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

std::set<std::string> param_string_set(const json& params, const char* k1, const char* k2) {
    std::set<std::string> out;
    if (!params.is_object()) return out;
    const json* arr = nullptr;
    if (k1 && params.contains(k1) && params[k1].is_array()) {
        arr = &params[k1];
    } else if (k2 && params.contains(k2) && params[k2].is_array()) {
        arr = &params[k2];
    }
    if (arr) {
        for (const auto& it : *arr) {
            if (it.is_string()) {
                std::string s = it.get<std::string>();
                if (!s.empty()) out.insert(s);
            }
        }
    }
    return out;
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

using Vec3 = std::array<double, 3>;
using Quat4 = std::array<double, 4>;

Quat4 quat_mul_wxyz(const Quat4& a, const Quat4& b) {
    return {
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}

void compute_geom_world_aabb(
    const mjModel* m,
    const mjData* d,
    int gid,
    Vec3& out_min,
    Vec3& out_max) {
    Vec3 gpos = {
        static_cast<double>(d->geom_xpos[3 * gid + 0]),
        static_cast<double>(d->geom_xpos[3 * gid + 1]),
        static_cast<double>(d->geom_xpos[3 * gid + 2]),
    };
    const mjtNum* gmat = &d->geom_xmat[9 * gid];
    int gtype = m->geom_type[gid];

    if (gtype == mjGEOM_MESH || gtype == mjGEOM_SDF) {
        int mid = m->geom_dataid[gid];
        if (mid >= 0 && mid < m->nmesh && m->mesh_vertnum[mid] > 0) {
            int vadr = m->mesh_vertadr[mid];
            int vnum = m->mesh_vertnum[mid];
            double minx = 1e18, miny = 1e18, minz = 1e18;
            double maxx = -1e18, maxy = -1e18, maxz = -1e18;
            for (int vi = 0; vi < vnum; ++vi) {
                const float* vp = &m->mesh_vert[3 * (vadr + vi)];
                double wx = gpos[0] + static_cast<double>(gmat[0]) * vp[0] +
                            static_cast<double>(gmat[1]) * vp[1] +
                            static_cast<double>(gmat[2]) * vp[2];
                double wy = gpos[1] + static_cast<double>(gmat[3]) * vp[0] +
                            static_cast<double>(gmat[4]) * vp[1] +
                            static_cast<double>(gmat[5]) * vp[2];
                double wz = gpos[2] + static_cast<double>(gmat[6]) * vp[0] +
                            static_cast<double>(gmat[7]) * vp[1] +
                            static_cast<double>(gmat[8]) * vp[2];
                minx = std::min(minx, wx);
                miny = std::min(miny, wy);
                minz = std::min(minz, wz);
                maxx = std::max(maxx, wx);
                maxy = std::max(maxy, wy);
                maxz = std::max(maxz, wz);
            }
            out_min = {minx, miny, minz};
            out_max = {maxx, maxy, maxz};
            return;
        }
    }

    if (gtype == mjGEOM_SPHERE) {
        double r = static_cast<double>(m->geom_size[3 * gid + 0]);
        out_min = {gpos[0] - r, gpos[1] - r, gpos[2] - r};
        out_max = {gpos[0] + r, gpos[1] + r, gpos[2] + r};
        return;
    }

    Vec3 half = {0.0, 0.0, 0.0};
    if (gtype == mjGEOM_BOX || gtype == mjGEOM_ELLIPSOID) {
        half = {
            static_cast<double>(m->geom_size[3 * gid + 0]),
            static_cast<double>(m->geom_size[3 * gid + 1]),
            static_cast<double>(m->geom_size[3 * gid + 2]),
        };
    } else if (gtype == mjGEOM_CYLINDER) {
        double r = static_cast<double>(m->geom_size[3 * gid + 0]);
        double hz = static_cast<double>(m->geom_size[3 * gid + 1]);
        half = {r, r, hz};
    } else if (gtype == mjGEOM_CAPSULE) {
        double r = static_cast<double>(m->geom_size[3 * gid + 0]);
        double hz = static_cast<double>(m->geom_size[3 * gid + 1]);
        half = {r, r, hz + r};
    } else if (m->geom_aabb) {
        half = {
            static_cast<double>(m->geom_aabb[6 * gid + 3]),
            static_cast<double>(m->geom_aabb[6 * gid + 4]),
            static_cast<double>(m->geom_aabb[6 * gid + 5]),
        };
    }

    Vec3 wh = {
        std::abs(static_cast<double>(gmat[0])) * half[0] +
            std::abs(static_cast<double>(gmat[1])) * half[1] +
            std::abs(static_cast<double>(gmat[2])) * half[2],
        std::abs(static_cast<double>(gmat[3])) * half[0] +
            std::abs(static_cast<double>(gmat[4])) * half[1] +
            std::abs(static_cast<double>(gmat[5])) * half[2],
        std::abs(static_cast<double>(gmat[6])) * half[0] +
            std::abs(static_cast<double>(gmat[7])) * half[1] +
            std::abs(static_cast<double>(gmat[8])) * half[2],
    };
    out_min = {gpos[0] - wh[0], gpos[1] - wh[1], gpos[2] - wh[2]};
    out_max = {gpos[0] + wh[0], gpos[1] + wh[1], gpos[2] + wh[2]};
}

struct SupportFootprint {
    bool active = false;
    int gtype = 0;
    bool z_upright = false;
    Vec3 gpos = {0, 0, 0};
    std::array<double, 9> gmat = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    Vec3 gsize = {0, 0, 0};
    Vec3 gmin = {0, 0, 0};
    Vec3 gmax = {0, 0, 0};
    double ox0 = 0.0;
    double oy0 = 0.0;
    double pad_m = 0.0;

    bool contains_xy(double wx, double wy, double pad) const {
        if (z_upright && (gtype == mjGEOM_CYLINDER || gtype == mjGEOM_SPHERE)) {
            double r = gsize[0] + pad;
            if (r < 0.0) return false;
            return std::hypot(wx - gpos[0], wy - gpos[1]) <= r;
        }
        if (z_upright && gtype == mjGEOM_BOX) {
            double hx = gsize[0] + pad;
            double hy = gsize[1] + pad;
            if (hx < 0.0 || hy < 0.0) return false;
            double relx = wx - gpos[0];
            double rely = wy - gpos[1];
            double lx = relx * gmat[0] + rely * gmat[3];
            double ly = relx * gmat[1] + rely * gmat[4];
            return std::abs(lx) <= hx && std::abs(ly) <= hy;
        }
        return (wx >= gmin[0] - pad && wx <= gmax[0] + pad && wy >= gmin[1] - pad &&
                wy <= gmax[1] + pad);
    }

    bool body_within(
        const Vec3& new_pos,
        double dyaw_deg,
        double sup_dx = 0.0,
        double sup_dy = 0.0) const {
        if (!active) return true;
        double rad = dyaw_deg * (kPi / 180.0);
        double cy = std::cos(rad);
        double sy = std::sin(rad);
        double ox = cy * ox0 - sy * oy0;
        double oy = sy * ox0 + cy * oy0;
        return contains_xy(new_pos[0] - sup_dx + ox, new_pos[1] - sup_dy + oy, pad_m);
    }
};

struct TargetBodyInfo {
    std::string name;
    int bid = 0;
    int qadr = 0;
    Vec3 base_pos = {0, 0, 0};
    Quat4 base_quat = {1, 0, 0, 0};
    SupportFootprint support;
    std::string supporter_body_name;
};

struct PertEntry {
    Vec3 pos = {0, 0, 0};
    Quat4 quat = {1, 0, 0, 0};
    double dx = 0.0;
    double dy = 0.0;
    double dyaw_deg = 0.0;
    double mass_scale = 1.0;
    double friction_scale = 1.0;

    json to_json() const {
        return json{
            {"pos", {round_dec(pos[0], 6), round_dec(pos[1], 6), round_dec(pos[2], 6)}},
            {"quat",
             {round_dec(quat[0], 6),
              round_dec(quat[1], 6),
              round_dec(quat[2], 6),
              round_dec(quat[3], 6)}},
            {"delta_xy_m", {round_dec(dx, 5), round_dec(dy, 5)}},
            {"delta_yaw_deg", round_dec(dyaw_deg, 3)},
            {"mass_scale", round_dec(mass_scale, 4)},
            {"friction_scale", round_dec(friction_scale, 4)},
        };
    }
};

PertEntry make_pert_entry(
    const Vec3& base_pos,
    const Quat4& base_quat,
    double dx,
    double dy,
    double dyaw_deg,
    double m_scale,
    double f_scale) {
    double half = (dyaw_deg * (kPi / 180.0)) * 0.5;
    Quat4 qz = {std::cos(half), 0.0, 0.0, std::sin(half)};
    Quat4 nq = quat_mul_wxyz(qz, base_quat);
    double qn = std::sqrt(nq[0] * nq[0] + nq[1] * nq[1] + nq[2] * nq[2] + nq[3] * nq[3]);
    if (qn <= 1e-12) qn = 1.0;
    for (int i = 0; i < 4; ++i) nq[i] /= qn;

    PertEntry e;
    e.pos = {base_pos[0] + dx, base_pos[1] + dy, base_pos[2]};
    e.quat = nq;
    e.dx = dx;
    e.dy = dy;
    e.dyaw_deg = dyaw_deg;
    e.mass_scale = m_scale;
    e.friction_scale = f_scale;
    return e;
}

std::vector<double> parse_space_floats(const char* txt) {
    std::vector<double> res;
    if (!txt) return res;
    std::istringstream iss(txt);
    double v = 0.0;
    while (iss >> v) {
        res.push_back(v);
    }
    return res;
}

std::string patch_variant_xml(
    const std::string& base_xml,
    const std::map<std::string, PertEntry>& pert) {
    tinyxml2::XMLDocument doc;
    if (doc.Parse(base_xml.c_str(), base_xml.size()) != tinyxml2::XML_SUCCESS) {
        return base_xml;
    }
    tinyxml2::XMLElement* root = doc.FirstChildElement("mujoco");
    if (!root) return base_xml;
    tinyxml2::XMLElement* world = root->FirstChildElement("worldbody");
    if (!world) return base_xml;

    for (tinyxml2::XMLElement* body = world->FirstChildElement("body"); body != nullptr;
         body = body->NextSiblingElement("body")) {
        const char* bname = body->Attribute("name");
        if (!bname) continue;
        auto it = pert.find(bname);
        if (it == pert.end()) continue;
        const PertEntry& info = it->second;

        body->DeleteAttribute("euler");
        body->DeleteAttribute("axisangle");
        body->DeleteAttribute("xyaxes");
        body->DeleteAttribute("zaxis");
        body->SetAttribute("pos", fmt_9g(info.pos.data(), 3).c_str());
        body->SetAttribute("quat", fmt_9g(info.quat.data(), 4).c_str());

        if (std::abs(info.mass_scale - 1.0) > 1e-9) {
            tinyxml2::XMLElement* inertial = body->FirstChildElement("inertial");
            if (inertial) {
                if (const char* m_attr = inertial->Attribute("mass")) {
                    auto mv = parse_space_floats(m_attr);
                    if (!mv.empty()) {
                        mv[0] *= info.mass_scale;
                        inertial->SetAttribute("mass", fmt_9g(mv.data(), 1).c_str());
                    }
                }
                if (const char* d_attr = inertial->Attribute("diaginertia")) {
                    auto dv = parse_space_floats(d_attr);
                    if (!dv.empty()) {
                        for (double& x : dv) x *= info.mass_scale;
                        inertial->SetAttribute(
                            "diaginertia",
                            fmt_9g(dv.data(), static_cast<int>(dv.size())).c_str());
                    }
                }
            }
            for (tinyxml2::XMLElement* g = body->FirstChildElement("geom"); g != nullptr;
                 g = g->NextSiblingElement("geom")) {
                if (const char* gm_attr = g->Attribute("mass")) {
                    auto mv = parse_space_floats(gm_attr);
                    if (!mv.empty() && mv[0] > 0.0) {
                        mv[0] *= info.mass_scale;
                        g->SetAttribute("mass", fmt_9g(mv.data(), 1).c_str());
                    }
                }
            }
        }

        if (std::abs(info.friction_scale - 1.0) > 1e-9) {
            for (tinyxml2::XMLElement* g = body->FirstChildElement("geom"); g != nullptr;
                 g = g->NextSiblingElement("geom")) {
                if (const char* gf_attr = g->Attribute("friction")) {
                    auto fv = parse_space_floats(gf_attr);
                    if (!fv.empty()) {
                        for (double& x : fv) x *= info.friction_scale;
                        g->SetAttribute(
                            "friction",
                            fmt_9g(fv.data(), static_cast<int>(fv.size())).c_str());
                    }
                }
            }
        }
    }

    tinyxml2::XMLPrinter printer;
    doc.Print(&printer);
    return std::string(printer.CStr(), printer.CStrSize() > 0 ? printer.CStrSize() - 1 : 0);
}

} // namespace

json run_randomize(const std::string& xml, const json& params, int& cli_exit_code) {
    int count = param_int(params, "count", nullptr, 5);
    int seed = param_int(params, "seed", nullptr, 42);
    double xy_jitter_m = param_double(params, "xy_jitter_m", "xy_jitter", 0.08);
    double yaw_jitter_deg = param_double(params, "yaw_jitter_deg", "yaw_jitter", 25.0);
    double penetration_tol_m = param_double(params, "penetration_tol_m", nullptr, 0.01);
    int max_attempts = param_int(params, "max_attempts", nullptr, 32);
    std::string out_dir = param_string(params, "out_dir", nullptr);

    double mass_min = param_double(params, "mass_scale_min", nullptr, 1.0);
    double mass_max = param_double(params, "mass_scale_max", nullptr, 1.0);
    if (params.is_object() && params.contains("mass_scale_range") &&
        params["mass_scale_range"].is_array() && params["mass_scale_range"].size() == 2) {
        mass_min = params["mass_scale_range"][0].get<double>();
        mass_max = params["mass_scale_range"][1].get<double>();
    }

    double fric_min = param_double(params, "friction_scale_min", nullptr, 1.0);
    double fric_max = param_double(params, "friction_scale_max", nullptr, 1.0);
    if (params.is_object() && params.contains("friction_scale_range") &&
        params["friction_scale_range"].is_array() && params["friction_scale_range"].size() == 2) {
        fric_min = params["friction_scale_range"][0].get<double>();
        fric_max = params["friction_scale_range"][1].get<double>();
    }

    if (count < 1 || count > 500) {
        cli_exit_code = 1;
        return json{{"ok", false}, {"error", "count must be in [1, 500]"}};
    }
    if (xy_jitter_m < 0.0 || yaw_jitter_deg < 0.0) {
        cli_exit_code = 1;
        return json{{"ok", false}, {"error", "jitter bounds must be non-negative"}};
    }
    if (mass_min <= 0.0 || mass_min > mass_max || fric_min <= 0.0 || fric_min > fric_max) {
        cli_exit_code = 1;
        return json{{"ok", false}, {"error", "invalid mass_scale_range or friction_scale_range"}};
    }

    std::set<std::string> include_set = param_string_set(params, "include_bodies", nullptr);
    std::set<std::string> exclude_set = param_string_set(params, "exclude_bodies", nullptr);

    std::string compile_err;
    auto handle = global_model_cache().acquire_mutable(xml, "", compile_err);
    if (!handle.model) {
        cli_exit_code = 1;
        return json{{"ok", false}, {"error", "compile_error: " + compile_err}};
    }
    mjModel* model = handle.model;
    std::unique_ptr<mjData, DataDeleter> data(mj_makeData(model));
    if (!data) {
        cli_exit_code = 1;
        return json{{"ok", false}, {"error", "mj_makeData failed"}};
    }
    mj_forward(model, data.get());

    // Precompute geom AABBs and floor_z for support footprint locking
    double floor_z = 0.0;
    std::vector<Vec3> geom_min(model->ngeom, {0, 0, 0});
    std::vector<Vec3> geom_max(model->ngeom, {0, 0, 0});
    for (int g = 0; g < model->ngeom; ++g) {
        if (model->geom_bodyid[g] == 0 && model->geom_type[g] == mjGEOM_PLANE) {
            floor_z = static_cast<double>(data->geom_xpos[3 * g + 2]);
            continue;
        }
        compute_geom_world_aabb(model, data.get(), g, geom_min[g], geom_max[g]);
    }

    // Identify top-level free bodies (parentid == 0 and jnt_type == mjJNT_FREE)
    std::vector<TargetBodyInfo> targets;
    for (int b = 1; b < model->nbody; ++b) {
        if (model->body_parentid[b] != 0 || model->body_jntnum[b] <= 0) continue;
        int jadr = model->body_jntadr[b];
        if (model->jnt_type[jadr] != mjJNT_FREE) continue;
        const char* raw_n = mj_id2name(model, mjOBJ_BODY, b);
        if (!raw_n || !raw_n[0]) continue;
        std::string bname(raw_n);
        if (!include_set.empty() && include_set.find(bname) == include_set.end()) continue;
        if (exclude_set.find(bname) != exclude_set.end()) continue;

        TargetBodyInfo t;
        t.name = bname;
        t.bid = b;
        t.qadr = model->jnt_qposadr[jadr];
        t.base_pos = {
            static_cast<double>(model->body_pos[3 * b + 0]),
            static_cast<double>(model->body_pos[3 * b + 1]),
            static_cast<double>(model->body_pos[3 * b + 2]),
        };
        t.base_quat = {
            static_cast<double>(model->body_quat[4 * b + 0]),
            static_cast<double>(model->body_quat[4 * b + 1]),
            static_cast<double>(model->body_quat[4 * b + 2]),
            static_cast<double>(model->body_quat[4 * b + 3]),
        };

        // Compute body's initial AABB from its geoms
        int gstart = model->body_geomadr[b];
        int gnum = model->body_geomnum[b];
        if (gnum > 0) {
            Vec3 bmin = {1e18, 1e18, 1e18};
            Vec3 bmax = {-1e18, -1e18, -1e18};
            bool any_g = false;
            for (int gi = 0; gi < gnum; ++gi) {
                int g = gstart + gi;
                if (model->geom_contype[g] == 0 && model->geom_conaffinity[g] == 0) continue;
                any_g = true;
                for (int k = 0; k < 3; ++k) {
                    bmin[k] = std::min(bmin[k], geom_min[g][k]);
                    bmax[k] = std::max(bmax[k], geom_max[g][k]);
                }
            }
            if (any_g && bmin[2] > floor_z + 0.05) {
                double cx0 = 0.5 * (bmin[0] + bmax[0]);
                double cy0 = 0.5 * (bmin[1] + bmax[1]);
                double bottom_z = bmin[2];
                int best_og = -1;
                double best_gap = 1e18;
                for (int og = 0; og < model->ngeom; ++og) {
                    int obid = model->geom_bodyid[og];
                    if (obid == b || model->geom_type[og] == mjGEOM_PLANE) continue;
                    if (model->geom_contype[og] == 0 && model->geom_conaffinity[og] == 0) continue;
                    if (model->body_rootid[obid] == model->body_rootid[b]) continue;

                    // Lock to static fixture supports (tables/shelves/counters); if supporting body is
                    // itself a randomized dynamic vessel/object (plate/bowl), evaluate its body-level AABB
                    // once rather than locking to an individual convex-hull shard.
                    bool ob_dynamic = (obid > 0 && model->body_jntnum[obid] > 0);
                    SupportFootprint cand;
                    if (ob_dynamic) {
                        int og_start = model->body_geomadr[obid];
                        if (og != og_start) continue;
                        int og_num = model->body_geomnum[obid];
                        Vec3 ob_min = {1e18, 1e18, 1e18};
                        Vec3 ob_max = {-1e18, -1e18, -1e18};
                        bool any_ob = false;
                        for (int k = 0; k < og_num; ++k) {
                            int kg = og_start + k;
                            if (model->geom_contype[kg] == 0 && model->geom_conaffinity[kg] == 0)
                                continue;
                            any_ob = true;
                            for (int c = 0; c < 3; ++c) {
                                ob_min[c] = std::min(ob_min[c], geom_min[kg][c]);
                                ob_max[c] = std::max(ob_max[c], geom_max[kg][c]);
                            }
                        }
                        if (!any_ob || ob_min[2] >= bottom_z - 0.001) continue;
                        cand.gtype = mjGEOM_MESH;
                        cand.z_upright = false;
                        cand.gmin = ob_min;
                        cand.gmax = ob_max;
                        if (cand.contains_xy(cx0, cy0, 0.015) &&
                            bottom_z >= ob_min[2] - 0.015 && bottom_z <= ob_max[2] + 0.04) {
                            // Prefer enclosing dynamic vessel (gap = -0.001 when resting inside vessel Z-span)
                            double gap = (bottom_z <= ob_max[2]) ? -0.001 : (bottom_z - ob_max[2]);
                            if (gap < best_gap) {
                                best_gap = gap;
                                best_og = og;
                                t.support = cand;
                                t.supporter_body_name =
                                    (mj_id2name(model, mjOBJ_BODY, obid) != nullptr)
                                        ? std::string(mj_id2name(model, mjOBJ_BODY, obid))
                                        : std::string();
                            }
                        }
                        continue;
                    }

                    cand.gtype = model->geom_type[og];
                    cand.gpos = {
                        static_cast<double>(data->geom_xpos[3 * og + 0]),
                        static_cast<double>(data->geom_xpos[3 * og + 1]),
                        static_cast<double>(data->geom_xpos[3 * og + 2]),
                    };
                    for (int k = 0; k < 9; ++k) {
                        cand.gmat[k] = static_cast<double>(data->geom_xmat[9 * og + k]);
                    }
                    cand.z_upright = std::abs(cand.gmat[8]) > 0.995;
                    cand.gsize = {
                        static_cast<double>(model->geom_size[3 * og + 0]),
                        static_cast<double>(model->geom_size[3 * og + 1]),
                        static_cast<double>(model->geom_size[3 * og + 2]),
                    };
                    cand.gmin = geom_min[og];
                    cand.gmax = geom_max[og];
                    if (cand.contains_xy(cx0, cy0, 0.015)) {
                        double gap = bottom_z - cand.gmax[2];
                        if (gap >= -0.015 && gap <= 0.04 && gap < best_gap) {
                            best_gap = gap;
                            best_og = og;
                            t.support = cand;
                            t.supporter_body_name.clear();
                        }
                    }
                }
                if (best_og >= 0) {
                    t.support.active = true;
                    t.support.ox0 = cx0 - t.base_pos[0];
                    t.support.oy0 = cy0 - t.base_pos[1];
                    if (t.support.contains_xy(cx0, cy0, -0.01)) {
                        t.support.pad_m = -0.01;
                    } else if (t.support.contains_xy(cx0, cy0, 0.0)) {
                        t.support.pad_m = 0.002;
                    } else {
                        t.support.pad_m = 0.018;
                    }
                }
            }
        }
        targets.push_back(t);
    }

    // Backup baseline model arrays for fast in-place perturbation checks
    std::vector<mjtNum> base_body_pos(model->body_pos, model->body_pos + 3 * model->nbody);
    std::vector<mjtNum> base_body_quat(model->body_quat, model->body_quat + 4 * model->nbody);
    std::vector<mjtNum> base_qpos0(model->qpos0, model->qpos0 + model->nq);
    std::vector<mjtNum> base_body_mass(model->body_mass, model->body_mass + model->nbody);
    std::vector<mjtNum> base_body_inertia(model->body_inertia, model->body_inertia + 3 * model->nbody);
    std::vector<mjtNum> base_geom_friction(
        model->geom_friction, model->geom_friction + 3 * model->ngeom);

    int patched_checks = 0;
    auto eval_penetration = [&](const std::map<std::string, PertEntry>& pert) -> double {
        ++patched_checks;
        std::memcpy(model->body_pos, base_body_pos.data(), base_body_pos.size() * sizeof(mjtNum));
        std::memcpy(
            model->body_quat, base_body_quat.data(), base_body_quat.size() * sizeof(mjtNum));
        std::memcpy(model->qpos0, base_qpos0.data(), base_qpos0.size() * sizeof(mjtNum));
        std::memcpy(
            model->body_mass, base_body_mass.data(), base_body_mass.size() * sizeof(mjtNum));
        std::memcpy(
            model->body_inertia,
            base_body_inertia.data(),
            base_body_inertia.size() * sizeof(mjtNum));
        std::memcpy(
            model->geom_friction,
            base_geom_friction.data(),
            base_geom_friction.size() * sizeof(mjtNum));

        for (const auto& t : targets) {
            auto it = pert.find(t.name);
            if (it == pert.end()) continue;
            const PertEntry& info = it->second;
            int b = t.bid;
            int q = t.qadr;
            for (int k = 0; k < 3; ++k) {
                model->body_pos[3 * b + k] = static_cast<mjtNum>(info.pos[k]);
                model->qpos0[q + k] = static_cast<mjtNum>(info.pos[k]);
                model->body_inertia[3 * b + k] =
                    base_body_inertia[3 * b + k] * static_cast<mjtNum>(info.mass_scale);
            }
            for (int k = 0; k < 4; ++k) {
                model->body_quat[4 * b + k] = static_cast<mjtNum>(info.quat[k]);
                model->qpos0[q + 3 + k] = static_cast<mjtNum>(info.quat[k]);
            }
            model->body_mass[b] = base_body_mass[b] * static_cast<mjtNum>(info.mass_scale);
            int gstart = model->body_geomadr[b];
            int gnum = model->body_geomnum[b];
            for (int gi = 0; gi < gnum; ++gi) {
                int gid = gstart + gi;
                for (int k = 0; k < 3; ++k) {
                    model->geom_friction[3 * gid + k] =
                        base_geom_friction[3 * gid + k] * static_cast<mjtNum>(info.friction_scale);
                }
            }
        }

        mj_setConst(model, data.get());
        mj_resetData(model, data.get());
        mj_forward(model, data.get());

        double worst = 0.0;
        for (int ci = 0; ci < data->ncon; ++ci) {
            double d = static_cast<double>(data->contact[ci].dist);
            if (d < 0.0 && -d > worst) {
                worst = -d;
            }
        }
        return worst;
    };

    std::map<std::string, PertEntry> identity_pert;
    for (const auto& t : targets) {
        identity_pert[t.name] =
            make_pert_entry(t.base_pos, t.base_quat, 0.0, 0.0, 0.0, 1.0, 1.0);
    }
    double base_pen = !targets.empty() ? eval_penetration(identity_pert) : 0.0;
    patched_checks = 0;
    double eff_tol =
        (base_pen > penetration_tol_m) ? std::max(penetration_tol_m, base_pen + 1e-6) : penetration_tol_m;

    int joint_budget =
        std::min(max_attempts, (targets.size() > 4) ? 6 : std::max(1, std::min(max_attempts, 16)));
    int gibbs_per_body = std::max(8, std::min(max_attempts, 24));

    if (!out_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
    }

    json variants_json = json::array();
    int valid_count = 0;
    int gibbs_used = 0;

    for (int idx = 0; idx < count; ++idx) {
        int v_seed = seed + idx;
        std::mt19937_64 rng(static_cast<uint64_t>(v_seed));
        auto uniform = [&](double lo, double hi) -> double {
            if (hi <= lo) return lo;
            std::uniform_real_distribution<double> dist(lo, hi);
            return dist(rng);
        };

        bool has_chosen = false;
        std::map<std::string, PertEntry> chosen_pert;
        double chosen_pen = 0.0;
        int used_attempts = 0;
        bool chosen_valid = false;

        std::map<std::string, size_t> target_idx_by_name;
        for (size_t i = 0; i < targets.size(); ++i) {
            target_idx_by_name[targets[i].name] = i;
        }
        auto get_sup_delta = [&](const TargetBodyInfo& t,
                                 const std::map<std::string, PertEntry>& mp) -> std::pair<double, double> {
            if (t.supporter_body_name.empty()) return {0.0, 0.0};
            auto it = mp.find(t.supporter_body_name);
            if (it == mp.end()) return {0.0, 0.0};
            return {it->second.dx, it->second.dy};
        };
        auto is_descendant_of = [&](const TargetBodyInfo& cand_child,
                                    const std::string& ancestor_name) -> bool {
            std::string cur = cand_child.supporter_body_name;
            for (int hop = 0; hop < 4 && !cur.empty(); ++hop) {
                if (cur == ancestor_name) return true;
                auto it = target_idx_by_name.find(cur);
                if (it == target_idx_by_name.end()) break;
                cur = targets[it->second].supporter_body_name;
            }
            return false;
        };

        // Stage 1: Fast joint all-body sampling (co-translating items carried by dynamic vessels)
        for (int att = 1; att <= joint_budget; ++att) {
            ++used_attempts;
            struct LocalSample {
                double rdx, rdy, dyaw, ms, fs;
            };
            std::vector<LocalSample> samples(targets.size());
            for (size_t i = 0; i < targets.size(); ++i) {
                bool has_dyn_sup =
                    !targets[i].supporter_body_name.empty() &&
                    target_idx_by_name.count(targets[i].supporter_body_name) > 0;
                double rel_scale = has_dyn_sup ? 0.25 : 1.0;
                samples[i] = {
                    uniform(-xy_jitter_m * rel_scale, xy_jitter_m * rel_scale),
                    uniform(-xy_jitter_m * rel_scale, xy_jitter_m * rel_scale),
                    uniform(-yaw_jitter_deg, yaw_jitter_deg),
                    uniform(mass_min, mass_max),
                    uniform(fric_min, fric_max),
                };
            }
            std::map<std::string, PertEntry> pert;
            for (size_t i = 0; i < targets.size(); ++i) {
                const auto& t = targets[i];
                double dx = samples[i].rdx;
                double dy = samples[i].rdy;
                std::string cur = t.supporter_body_name;
                for (int hop = 0; hop < 4 && !cur.empty(); ++hop) {
                    auto it = target_idx_by_name.find(cur);
                    if (it == target_idx_by_name.end()) break;
                    dx += samples[it->second].rdx;
                    dy += samples[it->second].rdy;
                    cur = targets[it->second].supporter_body_name;
                }
                pert[t.name] = make_pert_entry(
                    t.base_pos, t.base_quat, dx, dy, samples[i].dyaw, samples[i].ms, samples[i].fs);
            }
            bool support_ok = true;
            for (const auto& t : targets) {
                const auto& e = pert[t.name];
                auto sup_d = get_sup_delta(t, pert);
                if (!t.support.body_within(e.pos, e.dyaw_deg, sup_d.first, sup_d.second)) {
                    support_ok = false;
                    break;
                }
            }
            if (!support_ok) continue;
            double worst_pen = eval_penetration(pert);
            if (worst_pen <= eff_tol) {
                has_chosen = true;
                chosen_pert = std::move(pert);
                chosen_pen = worst_pen;
                chosen_valid = (worst_pen <= penetration_tol_m);
                break;
            }
        }

        // Stage 2: Coordinate-wise annealed Gibbs fallback (1.0 -> 0.5 -> 0.2)
        if (!has_chosen) {
            ++gibbs_used;
            std::map<std::string, PertEntry> curr_pert;
            for (const auto& t : targets) {
                double ms = uniform(mass_min, mass_max);
                double fs = uniform(fric_min, fric_max);
                curr_pert[t.name] =
                    make_pert_entry(t.base_pos, t.base_quat, 0.0, 0.0, 0.0, ms, fs);
            }

            std::vector<size_t> order(targets.size());
            for (size_t i = 0; i < targets.size(); ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), rng);

            for (size_t ti : order) {
                const auto& t = targets[ti];
                std::map<std::string, PertEntry> saved_pert = curr_pert;
                const PertEntry& prev_entry = saved_pert[t.name];
                double ms = prev_entry.mass_scale;
                double fs = prev_entry.friction_scale;
                bool has_dyn_sup =
                    !t.supporter_body_name.empty() &&
                    target_idx_by_name.count(t.supporter_body_name) > 0;
                auto sup_d = get_sup_delta(t, saved_pert);
                bool accepted_body = false;

                for (int b_att = 1; b_att <= gibbs_per_body; ++b_att) {
                    double j_scale = 0.2;
                    if (b_att <= gibbs_per_body / 2) {
                        j_scale = 1.0;
                    } else if (b_att <= (3 * gibbs_per_body) / 4) {
                        j_scale = 0.5;
                    }
                    double rel_xy = xy_jitter_m * j_scale * (has_dyn_sup ? 0.35 : 1.0);
                    double dx = sup_d.first + uniform(-rel_xy, rel_xy);
                    double dy = sup_d.second + uniform(-rel_xy, rel_xy);
                    double dyaw = uniform(-yaw_jitter_deg * j_scale, yaw_jitter_deg * j_scale);
                    PertEntry cand =
                        make_pert_entry(t.base_pos, t.base_quat, dx, dy, dyaw, ms, fs);
                    ++used_attempts;
                    if (!t.support.body_within(cand.pos, dyaw, sup_d.first, sup_d.second)) continue;

                    curr_pert = saved_pert;
                    curr_pert[t.name] = cand;
                    double ddx = dx - prev_entry.dx;
                    double ddy = dy - prev_entry.dy;
                    bool children_ok = true;
                    for (const auto& c : targets) {
                        if (!is_descendant_of(c, t.name)) continue;
                        const PertEntry& pc = saved_pert[c.name];
                        curr_pert[c.name] = make_pert_entry(
                            c.base_pos,
                            c.base_quat,
                            pc.dx + ddx,
                            pc.dy + ddy,
                            pc.dyaw_deg,
                            pc.mass_scale,
                            pc.friction_scale);
                    }
                    for (const auto& c : targets) {
                        if (!is_descendant_of(c, t.name)) continue;
                        const PertEntry& ec = curr_pert[c.name];
                        auto c_sup = get_sup_delta(c, curr_pert);
                        if (!c.support.body_within(ec.pos, ec.dyaw_deg, c_sup.first, c_sup.second)) {
                            children_ok = false;
                            break;
                        }
                    }
                    if (!children_ok) continue;

                    if (eval_penetration(curr_pert) <= eff_tol) {
                        accepted_body = true;
                        break;
                    }
                }
                if (!accepted_body) {
                    curr_pert = std::move(saved_pert);
                }
            }

            chosen_pert = std::move(curr_pert);
            chosen_pen = !targets.empty() ? eval_penetration(chosen_pert) : 0.0;
            bool all_sup_ok = true;
            for (const auto& t : targets) {
                const auto& info = chosen_pert[t.name];
                auto sup_d = get_sup_delta(t, chosen_pert);
                if (!t.support.body_within(info.pos, info.dyaw_deg, sup_d.first, sup_d.second)) {
                    all_sup_ok = false;
                    break;
                }
            }
            chosen_valid = all_sup_ok && (chosen_pen <= penetration_tol_m);
        }

        if (chosen_valid) ++valid_count;

        std::string variant_xml = patch_variant_xml(xml, chosen_pert);
        std::string variant_sha = sha256_hex(variant_xml);

        json pert_json = json::object();
        json poses_json = json::object();
        for (const auto& kv : chosen_pert) {
            pert_json[kv.first] = kv.second.to_json();
            poses_json[kv.first] = {
                {"pos_m",
                 {round_dec(kv.second.pos[0], 6),
                  round_dec(kv.second.pos[1], 6),
                  round_dec(kv.second.pos[2], 6)}},
                {"quat_wxyz",
                 {round_dec(kv.second.quat[0], 6),
                  round_dec(kv.second.quat[1], 6),
                  round_dec(kv.second.quat[2], 6),
                  round_dec(kv.second.quat[3], 6)}},
            };
        }

        std::string saved_path;
        if (!out_dir.empty()) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "variant_%03d.xml", idx);
            std::filesystem::path p = std::filesystem::path(out_dir) / fname;
            std::ofstream ofs(p, std::ios::binary);
            if (ofs) {
                ofs.write(variant_xml.data(), static_cast<std::streamsize>(variant_xml.size()));
                saved_path = p.string();
            }
        }

        json v_item = {
            {"index", idx},
            {"seed", v_seed},
            {"xml", variant_xml},
            {"xml_sha256", variant_sha},
            {"perturbations", pert_json},
            {"poses", poses_json},
            {"max_penetration_m", round_dec(chosen_pen, 6)},
            {"attempts_used", used_attempts},
            {"valid", chosen_valid},
        };
        if (!saved_path.empty()) {
            v_item["path"] = saved_path;
        }
        variants_json.push_back(std::move(v_item));
    }

    json rand_names = json::array();
    for (const auto& t : targets) rand_names.push_back(t.name);

    json stats = {
        {"requested", count},
        {"generated", static_cast<int>(variants_json.size())},
        {"requested_count", count},
        {"generated_count", static_cast<int>(variants_json.size())},
        {"valid_count", valid_count},
        {"gibbs_used", gibbs_used},
        {"randomized_bodies", rand_names},
        {"native_compiles", 1},
        {"patched_checks", patched_checks},
        {"mujoco_checked", true},
    };

    cli_exit_code = (valid_count == count) ? 0 : 2;
    return json{
        {"stats", stats},
        {"variants", variants_json},
    };
}

} // namespace mjbin
