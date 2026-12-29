#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <lodepng.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace mjbin {

namespace {

constexpr double kPi = 3.14159265358979323846;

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

bool param_bool(const json& params, const char* k1, const char* k2, bool def_val) {
    if (params.is_object()) {
        if (k1 && params.contains(k1) && params[k1].is_boolean()) {
            return params[k1].get<bool>();
        }
        if (k2 && params.contains(k2) && params[k2].is_boolean()) {
            return params[k2].get<bool>();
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
    if (!params.is_object()) return out;
    const json* val = nullptr;
    if (k1 && params.contains(k1)) val = &params[k1];
    else if (k2 && params.contains(k2)) val = &params[k2];
    if (!val) return out;
    if (val->is_array()) {
        for (const auto& it : *val) {
            if (it.is_string() && !it.get<std::string>().empty()) {
                out.push_back(it.get<std::string>());
            }
        }
    } else if (val->is_string()) {
        std::string s = val->get<std::string>();
        size_t start = 0;
        while (start < s.size()) {
            size_t comma = s.find(',', start);
            std::string tok =
                (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
            if (!tok.empty()) out.push_back(tok);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    return out;
}

std::string base64_encode(const std::vector<unsigned char>& data) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < data.size()) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTable[(v >> 18) & 0x3F]);
        out.push_back(kTable[(v >> 12) & 0x3F]);
        out.push_back(kTable[(v >> 6) & 0x3F]);
        out.push_back(kTable[v & 0x3F]);
        i += 3;
    }
    if (i < data.size()) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kTable[(v >> 18) & 0x3F]);
        if (i + 1 < data.size()) {
            v |= static_cast<uint32_t>(data[i + 1]) << 8;
            out.push_back(kTable[(v >> 12) & 0x3F]);
            out.push_back(kTable[(v >> 6) & 0x3F]);
            out.push_back('=');
        } else {
            out.push_back(kTable[(v >> 12) & 0x3F]);
            out.push_back('=');
            out.push_back('=');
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

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3f v_add(const Vec3f& a, const Vec3f& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3f v_sub(const Vec3f& a, const Vec3f& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3f v_scale(const Vec3f& a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}

float v_dot(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3f v_cross(const Vec3f& a, const Vec3f& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

Vec3f v_norm(const Vec3f& a) {
    float len = std::sqrt(v_dot(a, a));
    if (len <= 1e-8f) return {0.0f, 0.0f, 1.0f};
    return {a.x / len, a.y / len, a.z / len};
}

Vec3f transform_point(const Vec3f& gpos, const mjtNum* gmat, const Vec3f& lp) {
    return {
        gpos.x + static_cast<float>(gmat[0]) * lp.x + static_cast<float>(gmat[1]) * lp.y +
            static_cast<float>(gmat[2]) * lp.z,
        gpos.y + static_cast<float>(gmat[3]) * lp.x + static_cast<float>(gmat[4]) * lp.y +
            static_cast<float>(gmat[5]) * lp.z,
        gpos.z + static_cast<float>(gmat[6]) * lp.x + static_cast<float>(gmat[7]) * lp.y +
            static_cast<float>(gmat[8]) * lp.z,
    };
}

struct WorldTri {
    Vec3f v0, v1, v2;
    Vec3f normal;
    std::array<float, 3> rgb;
    bool is_floor = false;
};

struct ShadowCaster {
    float cx = 0.0f;
    float cy = 0.0f;
    float rx = 0.0f;
    float ry = 0.0f;
    float bottom_z = 0.0f;
};

void emit_tri(
    std::vector<WorldTri>& out,
    const Vec3f& p0,
    const Vec3f& p1,
    const Vec3f& p2,
    const std::array<float, 3>& rgb,
    bool is_floor = false) {
    Vec3f e1 = v_sub(p1, p0);
    Vec3f e2 = v_sub(p2, p0);
    Vec3f cr = v_cross(e1, e2);
    float len2 = v_dot(cr, cr);
    if (len2 <= 1e-14f) return;
    float inv = 1.0f / std::sqrt(len2);
    out.push_back(WorldTri{p0, p1, p2, {cr.x * inv, cr.y * inv, cr.z * inv}, rgb, is_floor});
}

void emit_quad(
    std::vector<WorldTri>& out,
    const Vec3f& p0,
    const Vec3f& p1,
    const Vec3f& p2,
    const Vec3f& p3,
    const std::array<float, 3>& rgb,
    bool is_floor = false) {
    emit_tri(out, p0, p1, p2, rgb, is_floor);
    emit_tri(out, p0, p2, p3, rgb, is_floor);
}

void tessellate_scene_triangles(
    const mjModel* m,
    const mjData* d,
    std::vector<WorldTri>& tris,
    std::vector<ShadowCaster>& casters,
    float& out_floor_z,
    Vec3f& scene_center,
    float& scene_radius) {
    bool has_floor = false;
    float floor_z = 0.0f;

    Vec3f bmin = {1e9f, 1e9f, 1e9f};
    Vec3f bmax = {-1e9f, -1e9f, -1e9f};
    bool any_obj = false;

    auto update_bounds = [&](const Vec3f& p) {
        any_obj = true;
        bmin.x = std::min(bmin.x, p.x);
        bmin.y = std::min(bmin.y, p.y);
        bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x);
        bmax.y = std::max(bmax.y, p.y);
        bmax.z = std::max(bmax.z, p.z);
    };

    for (int g = 0; g < m->ngeom; ++g) {
        int group = m->geom_group[g];
        if (group >= 3) continue;

        std::array<float, 4> rgba = {
            m->geom_rgba[4 * g + 0],
            m->geom_rgba[4 * g + 1],
            m->geom_rgba[4 * g + 2],
            m->geom_rgba[4 * g + 3],
        };
        int matid = m->geom_matid[g];
        if (matid >= 0 && matid < m->nmat) {
            rgba = {
                m->mat_rgba[4 * matid + 0],
                m->mat_rgba[4 * matid + 1],
                m->mat_rgba[4 * matid + 2],
                m->mat_rgba[4 * matid + 3],
            };
        }
        if (rgba[3] <= 0.001f) continue;
        std::array<float, 3> rgb = {rgba[0], rgba[1], rgba[2]};

        Vec3f gpos = {
            static_cast<float>(d->geom_xpos[3 * g + 0]),
            static_cast<float>(d->geom_xpos[3 * g + 1]),
            static_cast<float>(d->geom_xpos[3 * g + 2]),
        };
        const mjtNum* gmat = &d->geom_xmat[9 * g];
        int gtype = m->geom_type[g];

        if (gtype == mjGEOM_PLANE) {
            has_floor = true;
            floor_z = gpos.z;
            float sx = static_cast<float>(m->geom_size[3 * g + 0]);
            float sy = static_cast<float>(m->geom_size[3 * g + 1]);
            if (sx <= 0.0f) sx = 2.5f;
            if (sy <= 0.0f) sy = 2.5f;
            sx = std::min(sx, 3.0f);
            sy = std::min(sy, 3.0f);
            const int N = 12;
            for (int ix = 0; ix < N; ++ix) {
                float x0 = -sx + (2.0f * sx * ix) / N;
                float x1 = -sx + (2.0f * sx * (ix + 1)) / N;
                for (int iy = 0; iy < N; ++iy) {
                    float y0 = -sy + (2.0f * sy * iy) / N;
                    float y1 = -sy + (2.0f * sy * (iy + 1)) / N;
                    bool checker = ((ix + iy) % 2) == 0;
                    float mult = checker ? 1.04f : 0.94f;
                    std::array<float, 3> tile_rgb = {
                        std::min(1.0f, rgb[0] * mult),
                        std::min(1.0f, rgb[1] * mult),
                        std::min(1.0f, rgb[2] * mult),
                    };
                    Vec3f p0 = transform_point(gpos, gmat, {x0, y0, 0.0f});
                    Vec3f p1 = transform_point(gpos, gmat, {x1, y0, 0.0f});
                    Vec3f p2 = transform_point(gpos, gmat, {x1, y1, 0.0f});
                    Vec3f p3 = transform_point(gpos, gmat, {x0, y1, 0.0f});
                    emit_quad(tris, p0, p1, p2, p3, tile_rgb, true);
                }
            }
            continue;
        }

        size_t start_tri = tris.size();
        if (gtype == mjGEOM_MESH || gtype == mjGEOM_SDF) {
            int mid = m->geom_dataid[g];
            if (mid >= 0 && mid < m->nmesh) {
                int vadr = m->mesh_vertadr[mid];
                int fadr = m->mesh_faceadr[mid];
                int fnum = m->mesh_facenum[mid];
                for (int fi = 0; fi < fnum; ++fi) {
                    int i0 = m->mesh_face[3 * (fadr + fi) + 0];
                    int i1 = m->mesh_face[3 * (fadr + fi) + 1];
                    int i2 = m->mesh_face[3 * (fadr + fi) + 2];
                    const float* vp0 = &m->mesh_vert[3 * (vadr + i0)];
                    const float* vp1 = &m->mesh_vert[3 * (vadr + i1)];
                    const float* vp2 = &m->mesh_vert[3 * (vadr + i2)];
                    Vec3f p0 = transform_point(gpos, gmat, {vp0[0], vp0[1], vp0[2]});
                    Vec3f p1 = transform_point(gpos, gmat, {vp1[0], vp1[1], vp1[2]});
                    Vec3f p2 = transform_point(gpos, gmat, {vp2[0], vp2[1], vp2[2]});
                    emit_tri(tris, p0, p1, p2, rgb);
                }
            }
        } else if (gtype == mjGEOM_BOX) {
            float hx = static_cast<float>(m->geom_size[3 * g + 0]);
            float hy = static_cast<float>(m->geom_size[3 * g + 1]);
            float hz = static_cast<float>(m->geom_size[3 * g + 2]);
            Vec3f c[8] = {
                transform_point(gpos, gmat, {-hx, -hy, -hz}),
                transform_point(gpos, gmat, {hx, -hy, -hz}),
                transform_point(gpos, gmat, {hx, hy, -hz}),
                transform_point(gpos, gmat, {-hx, hy, -hz}),
                transform_point(gpos, gmat, {-hx, -hy, hz}),
                transform_point(gpos, gmat, {hx, -hy, hz}),
                transform_point(gpos, gmat, {hx, hy, hz}),
                transform_point(gpos, gmat, {-hx, hy, hz}),
            };
            emit_quad(tris, c[4], c[5], c[6], c[7], rgb); // +Z
            emit_quad(tris, c[0], c[3], c[2], c[1], rgb); // -Z
            emit_quad(tris, c[1], c[2], c[6], c[5], rgb); // +X
            emit_quad(tris, c[0], c[4], c[7], c[3], rgb); // -X
            emit_quad(tris, c[3], c[7], c[6], c[2], rgb); // +Y
            emit_quad(tris, c[0], c[1], c[5], c[4], rgb); // -Y
        } else if (gtype == mjGEOM_SPHERE || gtype == mjGEOM_ELLIPSOID) {
            float rx = static_cast<float>(m->geom_size[3 * g + 0]);
            float ry = (gtype == mjGEOM_ELLIPSOID) ? static_cast<float>(m->geom_size[3 * g + 1]) : rx;
            float rz = (gtype == mjGEOM_ELLIPSOID) ? static_cast<float>(m->geom_size[3 * g + 2]) : rx;
            const int n_lat = 12;
            const int n_lon = 20;
            for (int ilat = 0; ilat < n_lat; ++ilat) {
                float th0 = -0.5f * static_cast<float>(kPi) +
                            static_cast<float>(kPi) * ilat / n_lat;
                float th1 = -0.5f * static_cast<float>(kPi) +
                            static_cast<float>(kPi) * (ilat + 1) / n_lat;
                float c0 = std::cos(th0), s0 = std::sin(th0);
                float c1 = std::cos(th1), s1 = std::sin(th1);
                for (int ilon = 0; ilon < n_lon; ++ilon) {
                    float ph0 = 2.0f * static_cast<float>(kPi) * ilon / n_lon;
                    float ph1 = 2.0f * static_cast<float>(kPi) * (ilon + 1) / n_lon;
                    Vec3f p00 = transform_point(
                        gpos, gmat, {rx * c0 * std::cos(ph0), ry * c0 * std::sin(ph0), rz * s0});
                    Vec3f p10 = transform_point(
                        gpos, gmat, {rx * c0 * std::cos(ph1), ry * c0 * std::sin(ph1), rz * s0});
                    Vec3f p11 = transform_point(
                        gpos, gmat, {rx * c1 * std::cos(ph1), ry * c1 * std::sin(ph1), rz * s1});
                    Vec3f p01 = transform_point(
                        gpos, gmat, {rx * c1 * std::cos(ph0), ry * c1 * std::sin(ph0), rz * s1});
                    emit_quad(tris, p00, p10, p11, p01, rgb);
                }
            }
        } else if (gtype == mjGEOM_CYLINDER || gtype == mjGEOM_CAPSULE) {
            float r = static_cast<float>(m->geom_size[3 * g + 0]);
            float hz = static_cast<float>(m->geom_size[3 * g + 1]);
            const int n_seg = 24;
            Vec3f top_c = transform_point(gpos, gmat, {0.0f, 0.0f, hz});
            Vec3f bot_c = transform_point(gpos, gmat, {0.0f, 0.0f, -hz});
            for (int i = 0; i < n_seg; ++i) {
                float a0 = 2.0f * static_cast<float>(kPi) * i / n_seg;
                float a1 = 2.0f * static_cast<float>(kPi) * (i + 1) / n_seg;
                float x0 = r * std::cos(a0), y0 = r * std::sin(a0);
                float x1 = r * std::cos(a1), y1 = r * std::sin(a1);
                Vec3f b0 = transform_point(gpos, gmat, {x0, y0, -hz});
                Vec3f b1 = transform_point(gpos, gmat, {x1, y1, -hz});
                Vec3f t1 = transform_point(gpos, gmat, {x1, y1, hz});
                Vec3f t0 = transform_point(gpos, gmat, {x0, y0, hz});
                emit_quad(tris, b0, b1, t1, t0, rgb);
                if (gtype == mjGEOM_CYLINDER) {
                    emit_tri(tris, top_c, t0, t1, rgb);
                    emit_tri(tris, bot_c, b1, b0, rgb);
                } else {
                    const int n_cap = 5;
                    for (int ic = 0; ic < n_cap; ++ic) {
                        float th0 = 0.5f * static_cast<float>(kPi) * ic / n_cap;
                        float th1 = 0.5f * static_cast<float>(kPi) * (ic + 1) / n_cap;
                        float rc0 = r * std::cos(th0), zc0 = r * std::sin(th0);
                        float rc1 = r * std::cos(th1), zc1 = r * std::sin(th1);
                        // Top hemisphere
                        Vec3f tp00 = transform_point(
                            gpos, gmat, {rc0 * std::cos(a0), rc0 * std::sin(a0), hz + zc0});
                        Vec3f tp10 = transform_point(
                            gpos, gmat, {rc0 * std::cos(a1), rc0 * std::sin(a1), hz + zc0});
                        Vec3f tp11 = transform_point(
                            gpos, gmat, {rc1 * std::cos(a1), rc1 * std::sin(a1), hz + zc1});
                        Vec3f tp01 = transform_point(
                            gpos, gmat, {rc1 * std::cos(a0), rc1 * std::sin(a0), hz + zc1});
                        emit_quad(tris, tp00, tp10, tp11, tp01, rgb);
                        // Bottom hemisphere
                        Vec3f bp00 = transform_point(
                            gpos, gmat, {rc0 * std::cos(a0), rc0 * std::sin(a0), -hz - zc0});
                        Vec3f bp10 = transform_point(
                            gpos, gmat, {rc0 * std::cos(a1), rc0 * std::sin(a1), -hz - zc0});
                        Vec3f bp11 = transform_point(
                            gpos, gmat, {rc1 * std::cos(a1), rc1 * std::sin(a1), -hz - zc1});
                        Vec3f bp01 = transform_point(
                            gpos, gmat, {rc1 * std::cos(a0), rc1 * std::sin(a0), -hz - zc1});
                        emit_quad(tris, bp10, bp00, bp01, bp11, rgb);
                    }
                }
            }
        }

        if (tris.size() > start_tri) {
            Vec3f gmin = {1e9f, 1e9f, 1e9f};
            Vec3f gmax = {-1e9f, -1e9f, -1e9f};
            for (size_t ti = start_tri; ti < tris.size(); ++ti) {
                for (const Vec3f& p : {tris[ti].v0, tris[ti].v1, tris[ti].v2}) {
                    update_bounds(p);
                    gmin.x = std::min(gmin.x, p.x);
                    gmin.y = std::min(gmin.y, p.y);
                    gmin.z = std::min(gmin.z, p.z);
                    gmax.x = std::max(gmax.x, p.x);
                    gmax.y = std::max(gmax.y, p.y);
                    gmax.z = std::max(gmax.z, p.z);
                }
            }
            ShadowCaster sc;
            sc.cx = 0.5f * (gmin.x + gmax.x);
            sc.cy = 0.5f * (gmin.y + gmax.y);
            sc.rx = std::max(0.015f, 0.55f * (gmax.x - gmin.x));
            sc.ry = std::max(0.015f, 0.55f * (gmax.y - gmin.y));
            sc.bottom_z = gmin.z;
            casters.push_back(sc);
        }
    }

    out_floor_z = has_floor ? floor_z : (any_obj ? bmin.z : 0.0f);
    if (any_obj) {
        scene_center = {
            0.5f * (bmin.x + bmax.x),
            0.5f * (bmin.y + bmax.y),
            0.5f * (bmin.z + bmax.z),
        };
        Vec3f ext = v_sub(bmax, bmin);
        scene_radius = std::max(0.25f, 0.5f * std::sqrt(v_dot(ext, ext)));
    } else {
        scene_center = {0.0f, 0.0f, 0.3f};
        scene_radius = 0.8f;
    }
}

struct CameraSpec {
    std::string name;
    Vec3f pos;
    Vec3f right;
    Vec3f up;
    Vec3f fwd;
    float fovy_deg = 45.0f;
};

CameraSpec make_lookat_camera(
    const std::string& name,
    const Vec3f& target,
    float distance,
    float azim_deg,
    float elev_deg,
    float fovy_deg = 42.0f) {
    float az = azim_deg * static_cast<float>(kPi / 180.0);
    float el = elev_deg * static_cast<float>(kPi / 180.0);
    Vec3f offset = {
        distance * std::cos(el) * std::cos(az),
        distance * std::cos(el) * std::sin(az),
        distance * std::sin(el),
    };
    CameraSpec cam;
    cam.name = name;
    cam.pos = v_add(target, offset);
    cam.fwd = v_norm(v_sub(target, cam.pos));
    Vec3f world_up = {0.0f, 0.0f, 1.0f};
    Vec3f r_raw = v_cross(cam.fwd, world_up);
    if (v_dot(r_raw, r_raw) < 1e-6f) {
        r_raw = {1.0f, 0.0f, 0.0f};
    }
    cam.right = v_norm(r_raw);
    cam.up = v_norm(v_cross(cam.right, cam.fwd));
    cam.fovy_deg = fovy_deg;
    return cam;
}

std::vector<unsigned char> rasterize_camera_rgb(
    const CameraSpec& cam,
    int width,
    int height,
    const std::vector<WorldTri>& tris,
    const std::vector<ShadowCaster>& casters,
    float floor_z) {
    std::vector<unsigned char> rgb(static_cast<size_t>(width) * height * 3, 0);
    std::vector<float> zbuf(
        static_cast<size_t>(width) * height, std::numeric_limits<float>::infinity());

    // Clean studio gradient background
    for (int y = 0; y < height; ++y) {
        float t = static_cast<float>(y) / static_cast<float>(std::max(1, height - 1));
        uint8_t bg_r = static_cast<uint8_t>(std::round(240.0f - 28.0f * t));
        uint8_t bg_g = static_cast<uint8_t>(std::round(243.0f - 26.0f * t));
        uint8_t bg_b = static_cast<uint8_t>(std::round(248.0f - 22.0f * t));
        for (int x = 0; x < width; ++x) {
            size_t off = (static_cast<size_t>(y) * width + x) * 3;
            rgb[off + 0] = bg_r;
            rgb[off + 1] = bg_g;
            rgb[off + 2] = bg_b;
        }
    }

    float aspect = static_cast<float>(width) / static_cast<float>(height);
    float tan_half = std::tan(0.5f * cam.fovy_deg * static_cast<float>(kPi / 180.0));
    float near_z = 0.02f;

    const Vec3f light_key = v_norm({0.38f, -0.46f, 0.80f});
    const Vec3f light_fill = v_norm({-0.55f, 0.35f, 0.50f});
    const Vec3f view_dir = v_scale(cam.fwd, -1.0f);
    const Vec3f half_vec = v_norm(v_add(light_key, view_dir));

    struct CamVert {
        float cx, cy, cz; // cx: right, cy: up, cz: forward depth (>0)
    };

    auto to_cam = [&](const Vec3f& wp) -> CamVert {
        Vec3f rel = v_sub(wp, cam.pos);
        return {v_dot(rel, cam.right), v_dot(rel, cam.up), v_dot(rel, cam.fwd)};
    };

    auto clip_near = [&](const std::vector<CamVert>& poly) -> std::vector<CamVert> {
        std::vector<CamVert> out;
        if (poly.empty()) return out;
        for (size_t i = 0; i < poly.size(); ++i) {
            const CamVert& a = poly[i];
            const CamVert& b = poly[(i + 1) % poly.size()];
            bool in_a = a.cz >= near_z;
            bool in_b = b.cz >= near_z;
            if (in_a && in_b) {
                out.push_back(b);
            } else if (in_a && !in_b) {
                float t = (near_z - a.cz) / (b.cz - a.cz);
                out.push_back({a.cx + t * (b.cx - a.cx), a.cy + t * (b.cy - a.cy), near_z});
            } else if (!in_a && in_b) {
                float t = (near_z - a.cz) / (b.cz - a.cz);
                out.push_back({a.cx + t * (b.cx - a.cx), a.cy + t * (b.cy - a.cy), near_z});
                out.push_back(b);
            }
        }
        return out;
    };

    struct ScreenVert {
        float sx, sy, inv_z;
        Vec3f wp_over_z;
    };

    auto project_v = [&](const CamVert& cv) -> ScreenVert {
        float inv_z = 1.0f / cv.cz;
        float ndc_x = (cv.cx * inv_z) / (aspect * tan_half);
        float ndc_y = (cv.cy * inv_z) / tan_half;
        float sx = (ndc_x * 0.5f + 0.5f) * static_cast<float>(width) - 0.5f;
        float sy = (0.5f - ndc_y * 0.5f) * static_cast<float>(height) - 0.5f;
        Vec3f wp = v_add(
            cam.pos,
            v_add(
                v_scale(cam.right, cv.cx),
                v_add(v_scale(cam.up, cv.cy), v_scale(cam.fwd, cv.cz))));
        return {sx, sy, inv_z, v_scale(wp, inv_z)};
    };

    for (const auto& tri : tris) {
        std::vector<CamVert> clipped =
            clip_near({to_cam(tri.v0), to_cam(tri.v1), to_cam(tri.v2)});
        if (clipped.size() < 3) continue;

        // Precompute Blinn-Phong two-light shading per triangle
        Vec3f n = tri.normal;
        // Double-sided normal guard for thin plates/meshes
        if (v_dot(n, view_dir) < 0.0f && !tri.is_floor) {
            n = v_scale(n, -1.0f);
        }
        float diff_key = std::max(0.0f, v_dot(n, light_key));
        float diff_fill = std::max(0.0f, v_dot(n, light_fill));
        float spec = tri.is_floor ? 0.0f : std::pow(std::max(0.0f, v_dot(n, half_vec)), 28.0f);
        float hemi = 0.5f + 0.5f * n.z;
        float shade = 0.30f + 0.12f * hemi + 0.52f * diff_key + 0.18f * diff_fill;

        ScreenVert sv0 = project_v(clipped[0]);
        for (size_t ci = 1; ci + 1 < clipped.size(); ++ci) {
            ScreenVert sv1 = project_v(clipped[ci]);
            ScreenVert sv2 = project_v(clipped[ci + 1]);

            float area =
                (sv1.sx - sv0.sx) * (sv2.sy - sv0.sy) - (sv1.sy - sv0.sy) * (sv2.sx - sv0.sx);
            if (std::abs(area) <= 1e-6f) continue;
            // If wound clockwise in screen coords (Y down), swap sv1 & sv2
            if (area < 0.0f) {
                std::swap(sv1, sv2);
                area = -area;
            }
            float inv_area = 1.0f / area;

            int min_x = std::max(
                0, static_cast<int>(std::floor(std::min({sv0.sx, sv1.sx, sv2.sx}))));
            int max_x = std::min(
                width - 1, static_cast<int>(std::ceil(std::max({sv0.sx, sv1.sx, sv2.sx}))));
            int min_y = std::max(
                0, static_cast<int>(std::floor(std::min({sv0.sy, sv1.sy, sv2.sy}))));
            int max_y = std::min(
                height - 1, static_cast<int>(std::ceil(std::max({sv0.sy, sv1.sy, sv2.sy}))));

            for (int py = min_y; py <= max_y; ++py) {
                float fy = static_cast<float>(py);
                for (int px = min_x; px <= max_x; ++px) {
                    float fx = static_cast<float>(px);
                    float w0 =
                        ((sv1.sx - fx) * (sv2.sy - fy) - (sv1.sy - fy) * (sv2.sx - fx)) * inv_area;
                    float w1 =
                        ((sv2.sx - fx) * (sv0.sy - fy) - (sv2.sy - fy) * (sv0.sx - fx)) * inv_area;
                    float w2 = 1.0f - w0 - w1;
                    if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) continue;

                    float inv_z = w0 * sv0.inv_z + w1 * sv1.inv_z + w2 * sv2.inv_z;
                    if (inv_z <= 1e-7f) continue;
                    float depth = 1.0f / inv_z;
                    size_t idx = static_cast<size_t>(py) * width + px;
                    if (depth >= zbuf[idx]) continue;
                    zbuf[idx] = depth;

                    float shadow_mul = 1.0f;
                    if (tri.is_floor && !casters.empty()) {
                        float wx =
                            (w0 * sv0.wp_over_z.x + w1 * sv1.wp_over_z.x + w2 * sv2.wp_over_z.x) *
                            depth;
                        float wy =
                            (w0 * sv0.wp_over_z.y + w1 * sv1.wp_over_z.y + w2 * sv2.wp_over_z.y) *
                            depth;
                        float max_occ = 0.0f;
                        for (const auto& sc : casters) {
                            float h_above = std::max(0.0f, sc.bottom_z - floor_z);
                            if (h_above > 0.6f) continue;
                            float sh_x = sc.cx - 0.35f * h_above;
                            float sh_y = sc.cy + 0.42f * h_above;
                            float dx = (wx - sh_x) / (sc.rx + 0.15f * h_above);
                            float dy = (wy - sh_y) / (sc.ry + 0.15f * h_above);
                            float d2 = dx * dx + dy * dy;
                            if (d2 < 1.35f) {
                                float occ = (1.0f - d2 / 1.35f) / (1.0f + 2.5f * h_above);
                                if (occ > max_occ) max_occ = occ;
                            }
                        }
                        shadow_mul = 1.0f - 0.34f * std::min(1.0f, max_occ);
                    }

                    float eff_shade = shade * shadow_mul;
                    float cr = std::min(1.0f, tri.rgb[0] * eff_shade + 0.18f * spec);
                    float cg = std::min(1.0f, tri.rgb[1] * eff_shade + 0.18f * spec);
                    float cb = std::min(1.0f, tri.rgb[2] * eff_shade + 0.18f * spec);
                    rgb[idx * 3 + 0] = static_cast<uint8_t>(std::round(cr * 255.0f));
                    rgb[idx * 3 + 1] = static_cast<uint8_t>(std::round(cg * 255.0f));
                    rgb[idx * 3 + 2] = static_cast<uint8_t>(std::round(cb * 255.0f));
                }
            }
        }
    }

    return rgb;
}

} // namespace

json run_render(const std::string& xml, const json& params, int& cli_exit_code) {
    int width = std::clamp(param_int(params, "width", nullptr, 512), 16, 2048);
    int height = std::clamp(param_int(params, "height", nullptr, 384), 16, 2048);
    int settle_steps = std::max(0, param_int(params, "settle_steps", "steps", 0));
    bool include_base64 = param_bool(params, "include_base64", nullptr, false);
    std::string out_dir = param_string(params, "out_dir", "render_dir");
    std::vector<std::string> req_cams = param_string_list(params, "cameras", "camera");

    std::string compile_err;
    auto handle = global_model_cache().acquire_readonly(xml, "", compile_err);
    if (!handle.model) {
        cli_exit_code = 1;
        return json{
            {"ok", false},
            {"compiled", false},
            {"error", compile_err},
            {"renders", json::array()},
        };
    }
    mjModel* model = handle.model;
    std::unique_ptr<mjData, DataDeleter> data(mj_makeData(model));
    if (!data) {
        cli_exit_code = 1;
        return json{
            {"ok", false},
            {"compiled", false},
            {"error", "mj_makeData failed"},
            {"renders", json::array()},
        };
    }
    mj_forward(model, data.get());
    for (int i = 0; i < settle_steps; ++i) {
        mj_step(model, data.get());
    }
    if (settle_steps > 0) {
        mj_forward(model, data.get());
    }

    std::vector<WorldTri> tris;
    std::vector<ShadowCaster> casters;
    float floor_z = 0.0f;
    Vec3f scene_center = {0.0f, 0.0f, 0.3f};
    float scene_radius = 0.8f;
    tessellate_scene_triangles(
        model, data.get(), tris, casters, floor_z, scene_center, scene_radius);

    // Resolve cameras from MJCF or generate standard overview + topdown viewpoints
    std::vector<CameraSpec> cameras;
    auto extract_mj_cam = [&](int cid) -> CameraSpec {
        const char* cn = mj_id2name(model, mjOBJ_CAMERA, cid);
        CameraSpec c;
        c.name = (cn && cn[0]) ? std::string(cn) : ("cam_" + std::to_string(cid));
        c.pos = {
            static_cast<float>(data->cam_xpos[3 * cid + 0]),
            static_cast<float>(data->cam_xpos[3 * cid + 1]),
            static_cast<float>(data->cam_xpos[3 * cid + 2]),
        };
        const mjtNum* cm = &data->cam_xmat[9 * cid];
        c.right = v_norm(
            {static_cast<float>(cm[0]), static_cast<float>(cm[3]), static_cast<float>(cm[6])});
        c.up = v_norm(
            {static_cast<float>(cm[1]), static_cast<float>(cm[4]), static_cast<float>(cm[7])});
        c.fwd = v_norm(
            {-static_cast<float>(cm[2]), -static_cast<float>(cm[5]), -static_cast<float>(cm[8])});
        c.fovy_deg = static_cast<float>(model->cam_fovy[cid]);
        if (c.fovy_deg <= 1.0f || c.fovy_deg >= 170.0f) c.fovy_deg = 45.0f;
        return c;
    };

    float auto_dist = std::max(0.65f, scene_radius * 2.35f);
    if (!req_cams.empty()) {
        for (const auto& rname : req_cams) {
            int cid = mj_name2id(model, mjOBJ_CAMERA, rname.c_str());
            if (cid >= 0) {
                cameras.push_back(extract_mj_cam(cid));
            } else if (rname == "cam_topdown" || rname == "topdown") {
                cameras.push_back(
                    make_lookat_camera(rname, scene_center, auto_dist, -90.0f, 82.0f, 42.0f));
            } else if (rname == "cam_front" || rname == "front") {
                cameras.push_back(
                    make_lookat_camera(rname, scene_center, auto_dist, -90.0f, 28.0f, 42.0f));
            } else {
                cameras.push_back(
                    make_lookat_camera(rname, scene_center, auto_dist, -55.0f, 36.0f, 42.0f));
            }
        }
    } else if (model->ncam > 0) {
        for (int cid = 0; cid < model->ncam; ++cid) {
            cameras.push_back(extract_mj_cam(cid));
        }
    } else {
        cameras.push_back(
            make_lookat_camera("cam_overview", scene_center, auto_dist, -55.0f, 36.0f, 42.0f));
        cameras.push_back(
            make_lookat_camera("cam_topdown", scene_center, auto_dist, -90.0f, 82.0f, 42.0f));
    }

    if (!out_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
    }

    json renders_json = json::array();
    for (const auto& cam : cameras) {
        std::vector<unsigned char> rgb_buf =
            rasterize_camera_rgb(cam, width, height, tris, casters, floor_z);
        std::vector<unsigned char> png_bytes;
        unsigned err = lodepng::encode(
            png_bytes,
            rgb_buf,
            static_cast<unsigned>(width),
            static_cast<unsigned>(height),
            LCT_RGB,
            8);
        if (err != 0) {
            cli_exit_code = 1;
            return json{
                {"compiled", true},
                {"error", std::string("lodepng encode error: ") + lodepng_error_text(err)},
                {"renders", renders_json},
            };
        }

        std::string png_str(reinterpret_cast<const char*>(png_bytes.data()), png_bytes.size());
        std::string sha = sha256_hex(png_str);

        json item = {
            {"camera", cam.name},
            {"width", width},
            {"height", height},
            {"bytes", static_cast<int>(png_bytes.size())},
            {"sha256", sha},
        };
        if (!out_dir.empty()) {
            std::filesystem::path p = std::filesystem::path(out_dir) / (cam.name + ".png");
            std::ofstream ofs(p, std::ios::binary);
            if (ofs) {
                ofs.write(
                    reinterpret_cast<const char*>(png_bytes.data()),
                    static_cast<std::streamsize>(png_bytes.size()));
                item["path"] = p.string();
            }
        }
        if (include_base64 || out_dir.empty()) {
            item["png_base64"] = base64_encode(png_bytes);
        }
        renders_json.push_back(std::move(item));
    }

    cli_exit_code = 0;
    return json{
        {"compiled", true},
        {"renderer", "cpu_zbuffer_soft_raster"},
        {"triangle_count", static_cast<int>(tris.size())},
        {"renders", renders_json},
    };
}

} // namespace mjbin
