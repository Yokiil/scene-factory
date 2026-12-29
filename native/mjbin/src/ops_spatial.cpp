#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mjbin {

namespace {

double round_dec(double val, int decimals) {
    double factor = std::pow(10.0, decimals);
    return std::round(val * factor) / factor;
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

Vec3 vec_add(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec3 vec_sub(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

double vec_dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double vec_norm(const Vec3& a) {
    return std::sqrt(vec_dot(a, a));
}

Vec3 mat_mul_vec(const mjtNum* mat9, const Vec3& v) {
    return {
        static_cast<double>(mat9[0]) * v[0] + static_cast<double>(mat9[1]) * v[1] +
            static_cast<double>(mat9[2]) * v[2],
        static_cast<double>(mat9[3]) * v[0] + static_cast<double>(mat9[4]) * v[1] +
            static_cast<double>(mat9[5]) * v[2],
        static_cast<double>(mat9[6]) * v[0] + static_cast<double>(mat9[7]) * v[1] +
            static_cast<double>(mat9[8]) * v[2],
    };
}

void compute_geom_world_aabb(
    const mjModel* m,
    const mjData* d,
    int gid,
    Vec3& out_min,
    Vec3& out_max) {
    const Vec3 gpos = {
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
                Vec3 wp = vec_add(gpos, mat_mul_vec(gmat, {vp[0], vp[1], vp[2]}));
                minx = std::min(minx, wp[0]);
                miny = std::min(miny, wp[1]);
                minz = std::min(minz, wp[2]);
                maxx = std::max(maxx, wp[0]);
                maxy = std::max(maxy, wp[1]);
                maxz = std::max(maxz, wp[2]);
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

    Vec3 local_center = {0.0, 0.0, 0.0};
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
        local_center = {
            static_cast<double>(m->geom_aabb[6 * gid + 0]),
            static_cast<double>(m->geom_aabb[6 * gid + 1]),
            static_cast<double>(m->geom_aabb[6 * gid + 2]),
        };
        half = {
            static_cast<double>(m->geom_aabb[6 * gid + 3]),
            static_cast<double>(m->geom_aabb[6 * gid + 4]),
            static_cast<double>(m->geom_aabb[6 * gid + 5]),
        };
    }

    Vec3 wc = vec_add(gpos, mat_mul_vec(gmat, local_center));
    // World half-extents of rotated OBB: |R| * half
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
    out_min = {wc[0] - wh[0], wc[1] - wh[1], wc[2] - wh[2]};
    out_max = {wc[0] + wh[0], wc[1] + wh[1], wc[2] + wh[2]};
}

bool geom_contains_xy(
    const mjModel* m,
    const mjData* d,
    int gid,
    const Vec3& gmin,
    const Vec3& gmax,
    double wx,
    double wy,
    double pad_m,
    double& out_top_z) {
    out_top_z = gmax[2];
    int gtype = m->geom_type[gid];
    const Vec3 gpos = {
        static_cast<double>(d->geom_xpos[3 * gid + 0]),
        static_cast<double>(d->geom_xpos[3 * gid + 1]),
        static_cast<double>(d->geom_xpos[3 * gid + 2]),
    };
    const mjtNum* gmat = &d->geom_xmat[9 * gid];

    // Check if geom local Z is upright
    bool z_upright = std::abs(static_cast<double>(gmat[8])) > 0.995;
    if (z_upright && (gtype == mjGEOM_CYLINDER || gtype == mjGEOM_SPHERE)) {
        double r = static_cast<double>(m->geom_size[3 * gid + 0]) + pad_m;
        if (r < 0.0) return false;
        return std::hypot(wx - gpos[0], wy - gpos[1]) <= r;
    }
    if (z_upright && gtype == mjGEOM_BOX) {
        double hx = static_cast<double>(m->geom_size[3 * gid + 0]) + pad_m;
        double hy = static_cast<double>(m->geom_size[3 * gid + 1]) + pad_m;
        if (hx < 0.0 || hy < 0.0) return false;
        double relx = wx - gpos[0];
        double rely = wy - gpos[1];
        double lx = relx * static_cast<double>(gmat[0]) + rely * static_cast<double>(gmat[3]);
        double ly = relx * static_cast<double>(gmat[1]) + rely * static_cast<double>(gmat[4]);
        return std::abs(lx) <= hx && std::abs(ly) <= hy;
    }

    return (wx >= gmin[0] - pad_m && wx <= gmax[0] + pad_m && wy >= gmin[1] - pad_m &&
            wy <= gmax[1] + pad_m);
}

struct BodySpatialRecord {
    int bid = 0;
    std::string name;
    std::string parent_name;
    bool has_parent = false;
    int depth = 0;
    bool dynamic = false;
    Vec3 local_pos = {0, 0, 0};
    Vec3 world_pos = {0, 0, 0};
    std::array<double, 4> world_quat = {1, 0, 0, 0};
    Vec3 world_center = {0, 0, 0};
    Vec3 aabb_min = {0, 0, 0};
    Vec3 aabb_max = {0, 0, 0};
    Vec3 aabb_half = {0, 0, 0};
    std::vector<int> coll_geoms;
};

} // namespace

json run_spatial(const std::string& xml, const json& params, int& cli_exit_code) {
    double collision_tol_m = param_double(params, "collision_tol_m", "penetration_tol_m", 0.003);
    double touch_tol_m = param_double(params, "touch_tol_m", nullptr, 0.008);
    double floating_tol_m = param_double(params, "floating_tol_m", nullptr, 0.015);
    std::string requested_cam = param_string(params, "camera", "camera_name");

    std::string compile_err;
    auto handle = global_model_cache().acquire_readonly(xml, "", compile_err);
    if (!handle.model) {
        cli_exit_code = 1;
        return json{
            {"ok", false},
            {"compiled", false},
            {"assembly_valid", false},
            {"error", compile_err},
        };
    }
    mjModel* model = handle.model;
    std::unique_ptr<mjData, DataDeleter> data(mj_makeData(model));
    if (!data) {
        cli_exit_code = 1;
        return json{
            {"ok", false},
            {"compiled", false},
            {"assembly_valid", false},
            {"error", "mj_makeData failed"},
        };
    }
    mj_forward(model, data.get());

    // Precompute world AABB for every geom
    std::vector<Vec3> geom_min(model->ngeom, {0, 0, 0});
    std::vector<Vec3> geom_max(model->ngeom, {0, 0, 0});
    bool has_floor = false;
    double floor_z = 0.0;

    std::vector<int> world_static_geoms;
    for (int g = 0; g < model->ngeom; ++g) {
        int bid = model->geom_bodyid[g];
        int gtype = model->geom_type[g];
        if (bid == 0 && gtype == mjGEOM_PLANE) {
            if (!has_floor) {
                has_floor = true;
                floor_z = static_cast<double>(data->geom_xpos[3 * g + 2]);
            }
            continue;
        }
        compute_geom_world_aabb(model, data.get(), g, geom_min[g], geom_max[g]);
        bool collidable = (model->geom_contype[g] != 0 || model->geom_conaffinity[g] != 0);
        if (bid == 0 && collidable) {
            world_static_geoms.push_back(g);
        }
    }

    std::map<std::string, BodySpatialRecord> bodies;
    if (!world_static_geoms.empty()) {
        BodySpatialRecord wrec;
        wrec.bid = 0;
        wrec.name = "_world_static";
        wrec.coll_geoms = world_static_geoms;
        Vec3 bmin = {1e18, 1e18, 1e18};
        Vec3 bmax = {-1e18, -1e18, -1e18};
        for (int g : world_static_geoms) {
            for (int k = 0; k < 3; ++k) {
                bmin[k] = std::min(bmin[k], geom_min[g][k]);
                bmax[k] = std::max(bmax[k], geom_max[g][k]);
            }
        }
        wrec.aabb_min = bmin;
        wrec.aabb_max = bmax;
        for (int k = 0; k < 3; ++k) {
            wrec.world_center[k] = 0.5 * (bmin[k] + bmax[k]);
            wrec.aabb_half[k] = 0.5 * (bmax[k] - bmin[k]);
        }
        bodies[wrec.name] = wrec;
    }

    std::vector<std::string> body_id_to_name(model->nbody);
    body_id_to_name[0] = "_world_static";
    for (int b = 1; b < model->nbody; ++b) {
        const char* raw_n = mj_id2name(model, mjOBJ_BODY, b);
        body_id_to_name[b] = (raw_n && raw_n[0]) ? std::string(raw_n) : ("body_" + std::to_string(b));
    }

    for (int b = 1; b < model->nbody; ++b) {
        BodySpatialRecord rec;
        rec.bid = b;
        rec.name = body_id_to_name[b];
        int pid = model->body_parentid[b];
        if (pid > 0) {
            rec.has_parent = true;
            rec.parent_name = body_id_to_name[pid];
        }
        int d = 0;
        int cur = pid;
        while (cur > 0) {
            ++d;
            cur = model->body_parentid[cur];
        }
        rec.depth = d;
        rec.dynamic = (model->body_jntnum[b] > 0);
        rec.local_pos = {
            static_cast<double>(model->body_pos[3 * b + 0]),
            static_cast<double>(model->body_pos[3 * b + 1]),
            static_cast<double>(model->body_pos[3 * b + 2]),
        };
        rec.world_pos = {
            static_cast<double>(data->xpos[3 * b + 0]),
            static_cast<double>(data->xpos[3 * b + 1]),
            static_cast<double>(data->xpos[3 * b + 2]),
        };
        rec.world_quat = {
            static_cast<double>(data->xquat[4 * b + 0]),
            static_cast<double>(data->xquat[4 * b + 1]),
            static_cast<double>(data->xquat[4 * b + 2]),
            static_cast<double>(data->xquat[4 * b + 3]),
        };

        int gstart = model->body_geomadr[b];
        int gnum = model->body_geomnum[b];
        std::vector<int> vis_or_coll_geoms;
        for (int gi = 0; gi < gnum; ++gi) {
            int g = gstart + gi;
            if (model->geom_type[g] == mjGEOM_PLANE) continue;
            bool collidable = (model->geom_contype[g] != 0 || model->geom_conaffinity[g] != 0);
            if (collidable) {
                rec.coll_geoms.push_back(g);
            }
            vis_or_coll_geoms.push_back(g);
        }

        const std::vector<int>& box_geoms =
            !rec.coll_geoms.empty() ? rec.coll_geoms : vis_or_coll_geoms;
        if (!box_geoms.empty()) {
            Vec3 bmin = {1e18, 1e18, 1e18};
            Vec3 bmax = {-1e18, -1e18, -1e18};
            for (int g : box_geoms) {
                for (int k = 0; k < 3; ++k) {
                    bmin[k] = std::min(bmin[k], geom_min[g][k]);
                    bmax[k] = std::max(bmax[k], geom_max[g][k]);
                }
            }
            rec.aabb_min = bmin;
            rec.aabb_max = bmax;
            for (int k = 0; k < 3; ++k) {
                rec.world_center[k] = 0.5 * (bmin[k] + bmax[k]);
                rec.aabb_half[k] = 0.5 * (bmax[k] - bmin[k]);
            }
        } else {
            rec.aabb_min = rec.world_pos;
            rec.aabb_max = rec.world_pos;
            rec.world_center = rec.world_pos;
            rec.aabb_half = {0.0, 0.0, 0.0};
        }
        bodies[rec.name] = rec;
    }

    // Exact pairwise signed distances via native mj_geomDistance
    std::vector<std::string> sorted_names;
    sorted_names.reserve(bodies.size());
    for (const auto& kv : bodies) {
        sorted_names.push_back(kv.first);
    }

    json pairs_json = json::array();
    json colliding_json = json::array();
    for (size_t i = 0; i < sorted_names.size(); ++i) {
        const auto& ba = bodies[sorted_names[i]];
        if (ba.coll_geoms.empty()) continue;
        for (size_t j = i + 1; j < sorted_names.size(); ++j) {
            const auto& bb = bodies[sorted_names[j]];
            if (bb.coll_geoms.empty()) continue;
            // Skip welded static parts sharing the exact same weld id
            if (ba.bid > 0 && bb.bid > 0 &&
                model->body_weldid[ba.bid] == model->body_weldid[bb.bid]) {
                continue;
            }

            double best_sd = 1e18;
            Vec3 best_axis = {0.0, 0.0, 1.0};
            for (int ga : ba.coll_geoms) {
                for (int gb : bb.coll_geoms) {
                    mjtNum fromto[6] = {0, 0, 0, 0, 0, 0};
                    double sd =
                        static_cast<double>(mj_geomDistance(model, data.get(), ga, gb, 10.0, fromto));
                    if (sd < best_sd) {
                        best_sd = sd;
                        Vec3 diff = {
                            static_cast<double>(fromto[3] - fromto[0]),
                            static_cast<double>(fromto[4] - fromto[1]),
                            static_cast<double>(fromto[5] - fromto[2]),
                        };
                        double dn = vec_norm(diff);
                        if (dn > 1e-9) {
                            double sgn = (sd >= 0.0) ? 1.0 : -1.0;
                            best_axis = {sgn * diff[0] / dn, sgn * diff[1] / dn, sgn * diff[2] / dn};
                        } else {
                            Vec3 cdiff = vec_sub(bb.world_center, ba.world_center);
                            double cn = vec_norm(cdiff);
                            best_axis = (cn > 1e-9)
                                            ? Vec3{cdiff[0] / cn, cdiff[1] / cn, cdiff[2] / cn}
                                            : Vec3{0.0, 0.0, 1.0};
                        }
                    }
                }
            }
            if (best_sd > 1e17) continue;

            double pen = std::max(0.0, -best_sd);
            std::string status = "separated";
            if (best_sd < -collision_tol_m) {
                status = "colliding";
            } else if (best_sd <= touch_tol_m) {
                status = "touching";
            }
            json p_obj = {
                {"body_a", ba.name},
                {"body_b", bb.name},
                {"signed_distance_m", round_dec(best_sd, 6)},
                {"penetration_m", round_dec(pen, 6)},
                {"status", status},
                {"separation_axis",
                 {round_dec(best_axis[0], 5),
                  round_dec(best_axis[1], 5),
                  round_dec(best_axis[2], 5)}},
                {"mujoco_signed_distance_m", round_dec(best_sd, 6)},
            };
            pairs_json.push_back(p_obj);
            if (status == "colliding") {
                colliding_json.push_back(p_obj);
            }
        }
    }

    // Support / floating analysis for dynamic bodies
    json floating_json = json::array();
    json supported_json = json::array();
    for (const auto& bname : sorted_names) {
        const auto& body = bodies[bname];
        if (!body.dynamic || body.coll_geoms.empty()) continue;

        double cx = body.world_center[0];
        double cy = body.world_center[1];
        double bottom_z = body.aabb_min[2];
        double best_gap = 1e18;
        std::string best_supporter = "none";

        if (has_floor) {
            double gap_floor = bottom_z - floor_z;
            if (gap_floor >= -collision_tol_m && gap_floor < best_gap) {
                best_gap = gap_floor;
                best_supporter = "floor";
            }
        }

        for (const auto& oname : sorted_names) {
            if (oname == bname) continue;
            const auto& other = bodies[oname];
            if (other.coll_geoms.empty()) continue;
            if (body.bid > 0 && other.bid > 0 &&
                model->body_weldid[body.bid] == model->body_weldid[other.bid]) {
                continue;
            }
            if (body.aabb_max[0] < other.aabb_min[0] - 0.004 ||
                other.aabb_max[0] < body.aabb_min[0] - 0.004 ||
                body.aabb_max[1] < other.aabb_min[1] - 0.004 ||
                other.aabb_max[1] < body.aabb_min[1] - 0.004 ||
                body.aabb_min[2] > other.aabb_max[2] + std::max(floating_tol_m, 0.05)) {
                continue;
            }

            for (int og : other.coll_geoms) {
                double top_z = geom_max[og][2];
                if (geom_contains_xy(
                        model,
                        data.get(),
                        og,
                        geom_min[og],
                        geom_max[og],
                        cx,
                        cy,
                        0.002,
                        top_z)) {
                    double gap = bottom_z - top_z;
                    if (gap >= -collision_tol_m && gap < best_gap) {
                        best_gap = gap;
                        const char* gname = mj_id2name(model, mjOBJ_GEOM, og);
                        best_supporter = (oname == "_world_static" && gname && gname[0])
                                             ? std::string(gname)
                                             : oname;
                    }
                }
                if (best_gap <= floating_tol_m) continue;

                for (int ga : body.coll_geoms) {
                    if (geom_max[ga][0] < geom_min[og][0] - 0.002 ||
                        geom_max[og][0] < geom_min[ga][0] - 0.002 ||
                        geom_max[ga][1] < geom_min[og][1] - 0.002 ||
                        geom_max[og][1] < geom_min[ga][1] - 0.002) {
                        continue;
                    }
                    double gap_z = geom_min[ga][2] - geom_max[og][2];
                    bool sloped_wall =
                        (geom_min[og][2] <= geom_min[ga][2] + collision_tol_m &&
                         geom_min[ga][2] <= geom_max[og][2] + floating_tol_m &&
                         (!other.dynamic || other.aabb_min[2] < body.aabb_min[2] - 0.003));
                    if ((gap_z >= -collision_tol_m && gap_z <= floating_tol_m) || sloped_wall) {
                        double sd = static_cast<double>(
                            mj_geomDistance(model, data.get(), ga, og, 0.2, nullptr));
                        if (sd >= -collision_tol_m && sd <= floating_tol_m) {
                            double eff_gap =
                                (gap_z >= -collision_tol_m) ? std::max(gap_z, sd) : std::max(0.0, sd);
                            if (eff_gap < best_gap) {
                                best_gap = eff_gap;
                                const char* gname = mj_id2name(model, mjOBJ_GEOM, og);
                                best_supporter = (oname == "_world_static" && gname && gname[0])
                                                     ? std::string(gname)
                                                     : oname;
                            }
                        }
                    }
                }
            }
        }

        json sup_entry = {
            {"body", bname},
            {"supporter", best_supporter},
            {"clearance_m", round_dec(best_gap < 1e17 ? best_gap : -1.0, 6)},
        };
        if (best_gap > floating_tol_m) {
            floating_json.push_back(sup_entry);
        } else {
            supported_json.push_back(sup_entry);
        }
    }

    // Resolve camera frame for S-Space coordinates: horizontal(+right), vertical(+down), distance(+close)
    int cam_id = -1;
    std::string camera_used = "default_front";
    if (!requested_cam.empty()) {
        cam_id = mj_name2id(model, mjOBJ_CAMERA, requested_cam.c_str());
    }
    if (cam_id < 0) {
        cam_id = mj_name2id(model, mjOBJ_CAMERA, "cam_front");
    }
    if (cam_id < 0) {
        cam_id = mj_name2id(model, mjOBJ_CAMERA, "cam_overview");
    }
    if (cam_id < 0 && model->ncam > 0) {
        cam_id = 0;
    }

    Vec3 cam_pos = {0.0, -2.6, 1.4};
    Vec3 cam_right = {1.0, 0.0, 0.0};
    Vec3 cam_down = {0.0, 0.0, -1.0};
    Vec3 cam_fwd = {0.0, 1.0, 0.0};
    if (cam_id >= 0 && cam_id < model->ncam) {
        const char* cname = mj_id2name(model, mjOBJ_CAMERA, cam_id);
        camera_used = (cname && cname[0]) ? std::string(cname) : ("cam_" + std::to_string(cam_id));
        cam_pos = {
            static_cast<double>(data->cam_xpos[3 * cam_id + 0]),
            static_cast<double>(data->cam_xpos[3 * cam_id + 1]),
            static_cast<double>(data->cam_xpos[3 * cam_id + 2]),
        };
        const mjtNum* cmat = &data->cam_xmat[9 * cam_id];
        // MuJoCo cam_xmat columns: col0 = +X (right), col1 = +Y (up -> down = -col1), col2 = +Z (back -> fwd = -col2)
        cam_right = {
            static_cast<double>(cmat[0]),
            static_cast<double>(cmat[3]),
            static_cast<double>(cmat[6]),
        };
        cam_down = {
            -static_cast<double>(cmat[1]),
            -static_cast<double>(cmat[4]),
            -static_cast<double>(cmat[7]),
        };
        cam_fwd = {
            -static_cast<double>(cmat[2]),
            -static_cast<double>(cmat[5]),
            -static_cast<double>(cmat[8]),
        };
    }

    json bodies_json = json::object();
    json sspace_json = json::object();
    for (const auto& bname : sorted_names) {
        const auto& b = bodies[bname];
        bodies_json[bname] = {
            {"name", b.name},
            {"parent", b.has_parent ? json(b.parent_name) : json(nullptr)},
            {"depth", b.depth},
            {"local_pos_m",
             {round_dec(b.local_pos[0], 6),
              round_dec(b.local_pos[1], 6),
              round_dec(b.local_pos[2], 6)}},
            {"world_pos_m",
             {round_dec(b.world_pos[0], 6),
              round_dec(b.world_pos[1], 6),
              round_dec(b.world_pos[2], 6)}},
            {"world_quat_wxyz",
             {round_dec(b.world_quat[0], 6),
              round_dec(b.world_quat[1], 6),
              round_dec(b.world_quat[2], 6),
              round_dec(b.world_quat[3], 6)}},
            {"world_center_m",
             {round_dec(b.world_center[0], 6),
              round_dec(b.world_center[1], 6),
              round_dec(b.world_center[2], 6)}},
            {"aabb_min_m",
             {round_dec(b.aabb_min[0], 6),
              round_dec(b.aabb_min[1], 6),
              round_dec(b.aabb_min[2], 6)}},
            {"aabb_max_m",
             {round_dec(b.aabb_max[0], 6),
              round_dec(b.aabb_max[1], 6),
              round_dec(b.aabb_max[2], 6)}},
            {"aabb_half_extents_m",
             {round_dec(b.aabb_half[0], 6),
              round_dec(b.aabb_half[1], 6),
              round_dec(b.aabb_half[2], 6)}},
            {"dynamic", b.dynamic},
            {"geom_count", static_cast<int>(b.coll_geoms.size())},
        };

        Vec3 rel = vec_sub(b.world_center, cam_pos);
        double depth = vec_dot(rel, cam_fwd);
        sspace_json[bname] = {
            {"horizontal", round_dec(vec_dot(rel, cam_right), 6)},
            {"vertical", round_dec(vec_dot(rel, cam_down), 6)},
            {"distance", round_dec(-depth, 6)},
        };
    }

    bool assembly_valid = colliding_json.empty() && floating_json.empty();
    cli_exit_code = assembly_valid ? 0 : 2;
    return json{
        {"compiled", true},
        {"assembly_valid", assembly_valid},
        {"mujoco_crosschecked", true},
        {"camera_used", camera_used},
        {"body_count", static_cast<int>(bodies.size())},
        {"pair_count", static_cast<int>(pairs_json.size())},
        {"bodies", bodies_json},
        {"camera_sspace_coords", sspace_json},
        {"pairs", pairs_json},
        {"colliding_pairs", colliding_json},
        {"floating_bodies", floating_json},
        {"supported_bodies", supported_json},
    };
}

} // namespace mjbin
