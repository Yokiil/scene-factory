#include "mjbin_common.hpp"
#include "vfs_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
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

std::string fmt_num(double v) {
    if (!std::isfinite(v) || std::abs(v) < 1e-12) {
        return "0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.7g", v);
    return std::string(buf);
}

std::string fmt_pos(const std::array<double, 3>& p) {
    return fmt_num(p[0]) + " " + fmt_num(p[1]) + " " + fmt_num(p[2]);
}

std::string fmt_quat(const std::array<double, 4>& q) {
    return fmt_num(q[0]) + " " + fmt_num(q[1]) + " " + fmt_num(q[2]) + " " + fmt_num(q[3]);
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

bool is_ident_char(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_' || c == '-' || c == ':' || c == '.';
}

struct XmlAttrSpan {
    std::string name;
    std::string value;
    std::size_t attr_start = 0; // relative to tag start
    std::size_t attr_end = 0;   // relative to tag start
};

struct TopBodyTag {
    std::string name;
    std::size_t tag_start = 0; // absolute offset in xml ('<')
    std::size_t tag_end = 0;   // absolute offset past '>'
};

bool parse_opening_tag_attrs(
    const std::string& tag,
    std::string& tag_name_out,
    std::vector<XmlAttrSpan>& attrs_out,
    bool& self_closing_out
) {
    attrs_out.clear();
    self_closing_out = false;
    if (tag.size() < 3 || tag.front() != '<' || tag.back() != '>') {
        return false;
    }
    std::size_t i = 1;
    const std::size_t n = tag.size();
    while (i < n && std::isspace(static_cast<unsigned char>(tag[i]))) {
        ++i;
    }
    std::size_t name_start = i;
    while (i < n && is_ident_char(tag[i])) {
        ++i;
    }
    if (i == name_start) {
        return false;
    }
    tag_name_out = tag.substr(name_start, i - name_start);

    while (i < n - 1) {
        while (i < n - 1 && std::isspace(static_cast<unsigned char>(tag[i]))) {
            ++i;
        }
        if (i >= n - 1) {
            break;
        }
        if (tag[i] == '/') {
            self_closing_out = true;
            break;
        }
        std::size_t a_start = i;
        while (i < n - 1 && is_ident_char(tag[i])) {
            ++i;
        }
        if (i == a_start) {
            ++i;
            continue;
        }
        std::string aname = tag.substr(a_start, i - a_start);
        while (i < n - 1 && std::isspace(static_cast<unsigned char>(tag[i]))) {
            ++i;
        }
        if (i >= n - 1 || tag[i] != '=') {
            continue;
        }
        ++i;
        while (i < n - 1 && std::isspace(static_cast<unsigned char>(tag[i]))) {
            ++i;
        }
        if (i >= n - 1 || (tag[i] != '"' && tag[i] != '\'')) {
            continue;
        }
        char quote = tag[i++];
        std::size_t v_start = i;
        while (i < n - 1 && tag[i] != quote) {
            ++i;
        }
        std::string aval = tag.substr(v_start, i - v_start);
        if (i < n - 1 && tag[i] == quote) {
            ++i;
        }
        attrs_out.push_back(XmlAttrSpan{aname, aval, a_start, i});
    }
    return true;
}

std::size_t find_tag_close(const std::string& xml, std::size_t lt_pos) {
    char in_quote = 0;
    for (std::size_t i = lt_pos + 1; i < xml.size(); ++i) {
        char c = xml[i];
        if (in_quote != 0) {
            if (c == in_quote) {
                in_quote = 0;
            }
        } else {
            if (c == '"' || c == '\'') {
                in_quote = c;
            } else if (c == '>') {
                return i;
            }
        }
    }
    return std::string::npos;
}

std::vector<TopBodyTag> locate_top_level_worldbody_bodies(const std::string& xml, bool& found_worldbody) {
    found_worldbody = false;
    std::vector<TopBodyTag> out;
    bool in_worldbody = false;
    int body_depth = 0;

    std::size_t pos = 0;
    const std::size_t n = xml.size();
    while (pos < n) {
        std::size_t lt = xml.find('<', pos);
        if (lt == std::string::npos) {
            break;
        }
        if (xml.compare(lt, 4, "<!--") == 0) {
            std::size_t end_c = xml.find("-->", lt + 4);
            if (end_c == std::string::npos) {
                break;
            }
            pos = end_c + 3;
            continue;
        }
        if (xml.compare(lt, 9, "<![CDATA[") == 0) {
            std::size_t end_cd = xml.find("]]>", lt + 9);
            if (end_cd == std::string::npos) {
                break;
            }
            pos = end_cd + 3;
            continue;
        }
        if (lt + 1 < n && (xml[lt + 1] == '?' || xml[lt + 1] == '!')) {
            std::size_t gt = find_tag_close(xml, lt);
            if (gt == std::string::npos) {
                break;
            }
            pos = gt + 1;
            continue;
        }

        std::size_t gt = find_tag_close(xml, lt);
        if (gt == std::string::npos) {
            break;
        }
        std::string raw_tag = xml.substr(lt, gt - lt + 1);
        pos = gt + 1;

        if (raw_tag.size() >= 3 && raw_tag[1] == '/') {
            std::size_t i = 2;
            while (i < raw_tag.size() && std::isspace(static_cast<unsigned char>(raw_tag[i]))) {
                ++i;
            }
            std::size_t ns = i;
            while (i < raw_tag.size() && is_ident_char(raw_tag[i])) {
                ++i;
            }
            std::string cname = raw_tag.substr(ns, i - ns);
            if (in_worldbody) {
                if (cname == "body") {
                    body_depth = std::max(0, body_depth - 1);
                } else if (cname == "worldbody" && body_depth == 0) {
                    in_worldbody = false;
                }
            }
            continue;
        }

        std::string tname;
        std::vector<XmlAttrSpan> attrs;
        bool self_closing = false;
        if (!parse_opening_tag_attrs(raw_tag, tname, attrs, self_closing)) {
            continue;
        }
        if (!in_worldbody) {
            if (tname == "worldbody") {
                found_worldbody = true;
                if (!self_closing) {
                    in_worldbody = true;
                    body_depth = 0;
                }
            }
            continue;
        }

        if (tname == "body") {
            if (body_depth == 0) {
                std::string bname;
                for (const auto& a : attrs) {
                    if (a.name == "name") {
                        bname = a.value;
                        break;
                    }
                }
                if (!bname.empty()) {
                    out.push_back(TopBodyTag{bname, lt, gt + 1});
                }
            }
            if (!self_closing) {
                body_depth += 1;
            }
        }
    }
    return out;
}

std::string rewrite_body_opening_tag(
    const std::string& raw_tag,
    const std::string* new_pos,
    const std::string* new_quat
) {
    std::string tname;
    std::vector<XmlAttrSpan> attrs;
    bool self_closing = false;
    if (!parse_opening_tag_attrs(raw_tag, tname, attrs, self_closing)) {
        return raw_tag;
    }

    static const std::unordered_set<std::string> kStripRot = {
        "euler", "axisangle", "xyaxes", "zaxis"
    };

    std::ostringstream oss;
    oss << "<" << tname;
    bool wrote_pos = false;
    bool wrote_quat = false;

    for (const auto& a : attrs) {
        if (new_quat != nullptr && kStripRot.find(a.name) != kStripRot.end()) {
            continue;
        }
        if (a.name == "pos" && new_pos != nullptr) {
            oss << " pos=\"" << *new_pos << "\"";
            wrote_pos = true;
            continue;
        }
        if (a.name == "quat" && new_quat != nullptr) {
            oss << " quat=\"" << *new_quat << "\"";
            wrote_quat = true;
            continue;
        }
        oss << " " << a.name << "=\"" << a.value << "\"";
    }
    if (new_pos != nullptr && !wrote_pos) {
        oss << " pos=\"" << *new_pos << "\"";
    }
    if (new_quat != nullptr && !wrote_quat) {
        oss << " quat=\"" << *new_quat << "\"";
    }
    if (self_closing) {
        oss << "/>";
    } else {
        oss << ">";
    }
    return oss.str();
}

struct PosePatch {
    bool has_pos = false;
    std::array<double, 3> pos{};
    bool has_quat = false;
    std::array<double, 4> quat{};
};

std::string apply_top_body_pose_patches(
    const std::string& xml,
    const std::vector<TopBodyTag>& tags,
    const std::unordered_map<std::string, PosePatch>& patches
) {
    if (patches.empty() || tags.empty()) {
        return xml;
    }
    std::string out;
    out.reserve(xml.size() + patches.size() * 48);
    std::size_t cursor = 0;
    for (const auto& t : tags) {
        auto it = patches.find(t.name);
        if (it == patches.end()) {
            continue;
        }
        out.append(xml, cursor, t.tag_start - cursor);
        std::string raw_tag = xml.substr(t.tag_start, t.tag_end - t.tag_start);
        std::string p_str;
        std::string q_str;
        const std::string* p_ptr = nullptr;
        const std::string* q_ptr = nullptr;
        if (it->second.has_pos) {
            p_str = fmt_pos(it->second.pos);
            p_ptr = &p_str;
        }
        if (it->second.has_quat) {
            q_str = fmt_quat(it->second.quat);
            q_ptr = &q_str;
        }
        out.append(rewrite_body_opening_tag(raw_tag, p_ptr, q_ptr));
        cursor = t.tag_end;
    }
    out.append(xml, cursor, xml.size() - cursor);
    return out;
}

bool parse_pos_attr(const std::string& raw_tag, std::array<double, 3>& out_pos) {
    std::string tname;
    std::vector<XmlAttrSpan> attrs;
    bool self_closing = false;
    if (!parse_opening_tag_attrs(raw_tag, tname, attrs, self_closing)) {
        return false;
    }
    out_pos = {0.0, 0.0, 0.0};
    for (const auto& a : attrs) {
        if (a.name == "pos") {
            std::istringstream iss(a.value);
            double x = 0.0, y = 0.0, z = 0.0;
            iss >> x >> y >> z;
            out_pos = {x, y, z};
            return true;
        }
    }
    return true;
}

struct FreeBodySlot {
    int body_id = 0;
    std::string name;
    int q_adr = 0;
    int d_adr = 0;
    std::array<double, 7> q0{};
};

struct CoreSettleResult {
    bool ok = false;
    std::string error;
    std::string xml;
    int settled_count = 0;
    int steps_run = 0;
    double max_disp = 0.0;
    double final_pen = 0.0;
    std::vector<std::string> rolled_back;
    json bodies_json = json::array();
};

CoreSettleResult run_core_3stage_settle(
    const std::string& xml,
    int steps,
    double max_drop_m,
    const std::unordered_set<std::string>* target_set
) {
    CoreSettleResult res;
    res.xml = xml;

    bool has_worldbody = false;
    std::vector<TopBodyTag> top_tags = locate_top_level_worldbody_bodies(xml, has_worldbody);
    if (!has_worldbody) {
        res.error = "MuJoCo XML has no <worldbody>";
        return res;
    }
    std::unordered_set<std::string> top_names;
    for (const auto& t : top_tags) {
        top_names.insert(t.name);
    }

    std::string compile_err;
    CachedModelHandle handle = global_model_cache().acquire_readonly(xml, "", compile_err);
    if (handle.model == nullptr) {
        res.error = "MuJoCo compile error: " + compile_err;
        return res;
    }
    const mjModel* model = handle.model;
    std::unique_ptr<mjData, MjDataDeleter> data(mj_makeData(model));
    if (!data) {
        res.error = "mj_makeData returned null";
        return res;
    }
    mj_forward(model, data.get());

    std::vector<FreeBodySlot> free_info;
    for (int bid = 1; bid < model->nbody; ++bid) {
        if (model->body_jntnum[bid] <= 0) {
            continue;
        }
        int jadr = model->body_jntadr[bid];
        if (model->jnt_type[jadr] == mjJNT_FREE) {
            const char* raw_name = mj_id2name(model, mjOBJ_BODY, bid);
            std::string bname = (raw_name && raw_name[0] != '\0')
                ? std::string(raw_name)
                : ("body_" + std::to_string(bid));
            if (top_names.find(bname) != top_names.end()) {
                FreeBodySlot slot;
                slot.body_id = bid;
                slot.name = bname;
                slot.q_adr = model->jnt_qposadr[jadr];
                slot.d_adr = model->jnt_dofadr[jadr];
                for (int k = 0; k < 7; ++k) {
                    slot.q0[k] = static_cast<double>(data->qpos[slot.q_adr + k]);
                }
                free_info.push_back(std::move(slot));
            }
        }
    }

    if (free_info.empty()) {
        res.ok = true;
        return res;
    }

    const int total_steps = std::max(40, steps);
    const int stage1_cutoff = static_cast<int>(total_steps * 0.25);
    const int stage2_cutoff = static_cast<int>(total_steps * 0.55);
    int steps_run = 0;

    for (int step_i = 0; step_i < total_steps; ++step_i) {
        mj_step(model, data.get());
        steps_run = step_i + 1;
        double damp = 1.0;
        if (step_i < stage1_cutoff) {
            damp = 0.96;
        } else if (step_i < stage2_cutoff) {
            damp = 0.99;
        }

        double max_lin = 0.0;
        double max_ang = 0.0;
        for (const auto& slot : free_info) {
            if (target_set != nullptr && target_set->find(slot.name) == target_set->end()) {
                for (int k = 0; k < 7; ++k) {
                    data->qpos[slot.q_adr + k] = static_cast<mjtNum>(slot.q0[k]);
                }
                for (int k = 0; k < 6; ++k) {
                    data->qvel[slot.d_adr + k] = 0.0;
                }
                continue;
            }
            mjtNum* v = data->qvel + slot.d_adr;
            if (damp < 1.0) {
                for (int k = 0; k < 6; ++k) {
                    v[k] *= static_cast<mjtNum>(damp);
                }
                double lin_sp = std::sqrt(
                    static_cast<double>(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                );
                if (lin_sp > 0.65) {
                    double sc = 0.65 / lin_sp;
                    v[0] *= static_cast<mjtNum>(sc);
                    v[1] *= static_cast<mjtNum>(sc);
                    v[2] *= static_cast<mjtNum>(sc);
                }
                double ang_sp = std::sqrt(
                    static_cast<double>(v[3] * v[3] + v[4] * v[4] + v[5] * v[5])
                );
                if (ang_sp > 3.0) {
                    double sc = 3.0 / ang_sp;
                    v[3] *= static_cast<mjtNum>(sc);
                    v[4] *= static_cast<mjtNum>(sc);
                    v[5] *= static_cast<mjtNum>(sc);
                }
            }
            double cur_lin = std::sqrt(
                static_cast<double>(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            );
            double cur_ang = std::sqrt(
                static_cast<double>(v[3] * v[3] + v[4] * v[4] + v[5] * v[5])
            );
            max_lin = std::max(max_lin, cur_lin);
            max_ang = std::max(max_ang, cur_ang);
        }
        if (step_i >= stage2_cutoff + 40 && max_lin < 0.002 && max_ang < 0.015) {
            break;
        }
    }

    mj_forward(model, data.get());
    for (int i = 0; i < model->nq; ++i) {
        if (!std::isfinite(static_cast<double>(data->qpos[i]))) {
            res.error = "Non-finite state during Drop-and-Settle";
            return res;
        }
    }
    for (int i = 0; i < model->nv; ++i) {
        if (!std::isfinite(static_cast<double>(data->qvel[i]))) {
            res.error = "Non-finite state during Drop-and-Settle";
            return res;
        }
    }

    std::unordered_map<std::string, PosePatch> patches;
    for (const auto& slot : free_info) {
        if (target_set != nullptr && target_set->find(slot.name) == target_set->end()) {
            continue;
        }
        std::array<double, 7> q1{};
        for (int k = 0; k < 7; ++k) {
            q1[k] = static_cast<double>(data->qpos[slot.q_adr + k]);
        }
        double dz = q1[2] - slot.q0[2];
        if (dz < -std::abs(max_drop_m) || q1[2] < -0.04) {
            res.rolled_back.push_back(slot.name);
            continue;
        }
        double qn = std::sqrt(q1[3] * q1[3] + q1[4] * q1[4] + q1[5] * q1[5] + q1[6] * q1[6]);
        if (qn <= 1e-9) {
            continue;
        }
        q1[3] /= qn;
        q1[4] /= qn;
        q1[5] /= qn;
        q1[6] /= qn;

        double dx = q1[0] - slot.q0[0];
        double dy = q1[1] - slot.q0[1];
        double disp = std::sqrt(dx * dx + dy * dy + dz * dz);
        res.max_disp = std::max(res.max_disp, disp);

        PosePatch patch;
        patch.has_pos = true;
        patch.pos = {q1[0], q1[1], q1[2]};
        patch.has_quat = true;
        patch.quat = {q1[3], q1[4], q1[5], q1[6]};
        patches[slot.name] = patch;

        res.bodies_json.push_back(json{
            {"body", slot.name},
            {"pos_m", json::array({round_dec(q1[0], 5), round_dec(q1[1], 5), round_dec(q1[2], 5)})},
            {"quat_wxyz", json::array({round_dec(q1[3], 5), round_dec(q1[4], 5), round_dec(q1[5], 5), round_dec(q1[6], 5)})},
            {"shift_m", round_dec(disp, 5)}
        });
    }

    res.xml = apply_top_body_pose_patches(xml, top_tags, patches);
    res.settled_count = static_cast<int>(res.bodies_json.size());
    res.steps_run = steps_run;
    res.final_pen = max_contact_penetration(data.get());
    res.ok = true;
    return res;
}

std::string post_settle_relax_and_undamped_bake(const std::string& settled_xml) {
    std::string cur_xml = settled_xml;
    std::string err;

    auto eval_init_pen = [&](const std::string& x, CachedModelHandle& h_out, std::unique_ptr<mjData, MjDataDeleter>& d_out) -> double {
        h_out = global_model_cache().acquire_readonly(x, "", err);
        if (h_out.model == nullptr) {
            return -1.0;
        }
        d_out.reset(mj_makeData(h_out.model));
        if (!d_out) {
            return -1.0;
        }
        mj_forward(h_out.model, d_out.get());
        return max_contact_penetration(d_out.get());
    };

    CachedModelHandle h0;
    std::unique_ptr<mjData, MjDataDeleter> d0;
    double init_pen = eval_init_pen(cur_xml, h0, d0);
    if (init_pen < 0.0) {
        return cur_xml;
    }

    // 1) Normal micro-relaxation when t=0 wedging exceeds 4.2mm
    if (init_pen > 0.0042) {
        std::unordered_set<std::string> free_names;
        for (int bid = 1; bid < h0.model->nbody; ++bid) {
            if (h0.model->body_jntnum[bid] > 0) {
                int jadr = h0.model->body_jntadr[bid];
                if (h0.model->jnt_type[jadr] == mjJNT_FREE) {
                    const char* bn = mj_id2name(h0.model, mjOBJ_BODY, bid);
                    if (bn && bn[0] != '\0') {
                        free_names.insert(bn);
                    }
                }
            }
        }

        for (int r_idx = 0; r_idx < 3; ++r_idx) {
            std::map<std::string, std::array<double, 3>> shifts;
            for (int ci = 0; ci < d0->ncon; ++ci) {
                const mjContact& c = d0->contact[ci];
                if (c.geom[0] < 0 || c.geom[1] < 0) {
                    continue;
                }
                double pen = -static_cast<double>(c.dist);
                if (pen <= 0.0034) {
                    continue;
                }
                double excess = pen - 0.0016;
                const char* n1 = mj_id2name(h0.model, mjOBJ_BODY, h0.model->geom_bodyid[c.geom[0]]);
                const char* n2 = mj_id2name(h0.model, mjOBJ_BODY, h0.model->geom_bodyid[c.geom[1]]);
                std::string b1 = n1 ? std::string(n1) : std::string();
                std::string b2 = n2 ? std::string(n2) : std::string();
                double nx = static_cast<double>(c.frame[0]);
                double ny = static_cast<double>(c.frame[1]);
                double nz = static_cast<double>(c.frame[2]);
                bool f1 = free_names.find(b1) != free_names.end();
                bool f2 = free_names.find(b2) != free_names.end();

                if (f1 && f2 && b1 != b2) {
                    auto& s1 = shifts[b1];
                    auto& s2 = shifts[b2];
                    s1[0] -= 0.55 * excess * nx;
                    s1[1] -= 0.55 * excess * ny;
                    s1[2] += std::max(-0.0004, -0.55 * excess * nz);
                    s2[0] += 0.55 * excess * nx;
                    s2[1] += 0.55 * excess * ny;
                    s2[2] += std::max(-0.0004, 0.55 * excess * nz);
                } else if (f1) {
                    auto& s1 = shifts[b1];
                    s1[0] -= 0.92 * excess * nx;
                    s1[1] -= 0.92 * excess * ny;
                    s1[2] += std::max(0.0, -0.92 * excess * nz);
                } else if (f2) {
                    auto& s2 = shifts[b2];
                    s2[0] += 0.92 * excess * nx;
                    s2[1] += 0.92 * excess * ny;
                    s2[2] += std::max(0.0, 0.92 * excess * nz);
                }
            }
            if (shifts.empty()) {
                break;
            }

            bool has_wb = false;
            auto tags = locate_top_level_worldbody_bodies(cur_xml, has_wb);
            std::unordered_map<std::string, PosePatch> delta_patches;
            for (const auto& t : tags) {
                auto sit = shifts.find(t.name);
                if (sit == shifts.end()) {
                    continue;
                }
                std::array<double, 3> dvec = sit->second;
                double mag = std::sqrt(dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]);
                if (mag > 0.015) {
                    double sc = 0.015 / mag;
                    dvec[0] *= sc;
                    dvec[1] *= sc;
                    dvec[2] *= sc;
                }
                std::array<double, 3> p_cur{};
                parse_pos_attr(cur_xml.substr(t.tag_start, t.tag_end - t.tag_start), p_cur);
                PosePatch pp;
                pp.has_pos = true;
                pp.pos = {p_cur[0] + dvec[0], p_cur[1] + dvec[1], p_cur[2] + dvec[2]};
                delta_patches[t.name] = pp;
            }
            std::string cand_xml = apply_top_body_pose_patches(cur_xml, tags, delta_patches);
            if (r_idx < 2) {
                CoreSettleResult sub = run_core_3stage_settle(cand_xml, 180, 0.22, nullptr);
                if (sub.ok && sub.rolled_back.empty()) {
                    cand_xml = sub.xml;
                }
            }
            CachedModelHandle h_cand;
            std::unique_ptr<mjData, MjDataDeleter> d_cand;
            double new_pen = eval_init_pen(cand_xml, h_cand, d_cand);
            if (new_pen >= 0.0 && new_pen < init_pen) {
                int v_exit = 0;
                json vcheck = run_verify(cand_xml, json{{"settle_steps", 150}}, v_exit);
                bool no_falls = vcheck.contains("fallen_bodies") && vcheck["fallen_bodies"].empty();
                double v_disp = vcheck.value("max_displacement_m", 1.0);
                double v_pen = std::max(
                    vcheck.value("initial_max_penetration_m", 1.0),
                    vcheck.value("final_max_penetration_m", 1.0)
                );
                if (vcheck.value("compiled", false) && no_falls && v_disp <= 0.06 && v_pen < init_pen) {
                    cur_xml = cand_xml;
                    init_pen = v_pen;
                    h0 = std::move(h_cand);
                    d0 = std::move(d_cand);
                }
            }
            if (init_pen <= 0.0042) {
                break;
            }
        }
    }

    // 2) Undamped 240-step true-equilibrium check if residual speed/drift exceeds threshold
    int pre_exit = 0;
    json v_pre = run_verify(cur_xml, json{{"settle_steps", 300}}, pre_exit);
    if (v_pre.value("compiled", false) &&
        (v_pre.value("max_linear_speed_mps", 0.0) > 0.018 || v_pre.value("max_displacement_m", 0.0) > 0.025)) {
        bool has_wb = false;
        auto tags = locate_top_level_worldbody_bodies(cur_xml, has_wb);
        std::unordered_set<std::string> top_names;
        for (const auto& t : tags) {
            top_names.insert(t.name);
        }
        CachedModelHandle h_eq = global_model_cache().acquire_readonly(cur_xml, "", err);
        if (h_eq.model != nullptr) {
            std::unique_ptr<mjData, MjDataDeleter> d_eq(mj_makeData(h_eq.model));
            if (d_eq) {
                mj_forward(h_eq.model, d_eq.get());
                std::vector<FreeBodySlot> f_list;
                for (int bid = 1; bid < h_eq.model->nbody; ++bid) {
                    if (h_eq.model->body_jntnum[bid] > 0) {
                        int jadr = h_eq.model->body_jntadr[bid];
                        if (h_eq.model->jnt_type[jadr] == mjJNT_FREE) {
                            const char* bn_raw = mj_id2name(h_eq.model, mjOBJ_BODY, bid);
                            std::string bn = bn_raw ? std::string(bn_raw) : std::string();
                            if (top_names.find(bn) != top_names.end()) {
                                FreeBodySlot sl;
                                sl.body_id = bid;
                                sl.name = bn;
                                sl.q_adr = h_eq.model->jnt_qposadr[jadr];
                                sl.d_adr = h_eq.model->jnt_dofadr[jadr];
                                for (int k = 0; k < 7; ++k) {
                                    sl.q0[k] = static_cast<double>(d_eq->qpos[sl.q_adr + k]);
                                }
                                f_list.push_back(std::move(sl));
                            }
                        }
                    }
                }
                // 180 kinetic-bleed steps + 240 pure undamped steps (total 420 steps)
                for (int si = 0; si < 420; ++si) {
                    mj_step(h_eq.model, d_eq.get());
                    if (si < 180) {
                        for (const auto& sl : f_list) {
                            for (int k = 0; k < 6; ++k) {
                                d_eq->qvel[sl.d_adr + k] *= 0.94;
                            }
                        }
                    }
                }
                mj_forward(h_eq.model, d_eq.get());
                bool finite = true;
                for (int i = 0; i < h_eq.model->nq; ++i) {
                    if (!std::isfinite(static_cast<double>(d_eq->qpos[i]))) {
                        finite = false;
                        break;
                    }
                }
                if (finite) {
                    std::unordered_map<std::string, PosePatch> eq_patches;
                    for (const auto& sl : f_list) {
                        std::array<double, 7> q_now{};
                        for (int k = 0; k < 7; ++k) {
                            q_now[k] = static_cast<double>(d_eq->qpos[sl.q_adr + k]);
                        }
                        double dx = q_now[0] - sl.q0[0];
                        double dy = q_now[1] - sl.q0[1];
                        double dz = q_now[2] - sl.q0[2];
                        double disp_b = std::sqrt(dx * dx + dy * dy + dz * dz);
                        if (q_now[2] < -0.04 || disp_b > 0.25) {
                            q_now = sl.q0;
                        }
                        double qn = std::sqrt(
                            q_now[3] * q_now[3] + q_now[4] * q_now[4] + q_now[5] * q_now[5] + q_now[6] * q_now[6]
                        );
                        if (qn > 1e-9) {
                            q_now[3] /= qn;
                            q_now[4] /= qn;
                            q_now[5] /= qn;
                            q_now[6] /= qn;
                        }
                        PosePatch pp;
                        pp.has_pos = true;
                        pp.pos = {q_now[0], q_now[1], q_now[2]};
                        pp.has_quat = true;
                        pp.quat = {q_now[3], q_now[4], q_now[5], q_now[6]};
                        eq_patches[sl.name] = pp;
                    }
                    std::string eq_xml = apply_top_body_pose_patches(cur_xml, tags, eq_patches);
                    int post_exit = 0;
                    json v_post = run_verify(eq_xml, json{{"settle_steps", 300}}, post_exit);
                    bool no_falls = v_post.contains("fallen_bodies") && v_post["fallen_bodies"].empty();
                    double post_pen = std::max(
                        v_post.value("initial_max_penetration_m", 1.0),
                        v_post.value("final_max_penetration_m", 1.0)
                    );
                    if (v_post.value("compiled", false) && no_falls && post_pen <= 0.0048 &&
                        v_post.value("max_linear_speed_mps", 1.0) < v_pre.value("max_linear_speed_mps", 0.0)) {
                        cur_xml = eq_xml;
                    }
                }
            }
        }
    }

    return cur_xml;
}

} // namespace

json run_settle(const std::string& xml, const json& params, int& cli_exit_code) {
    int steps = params.value("steps", 550);
    double max_drop_m = params.value("max_drop_m", 0.22);
    bool relax_penetration = params.value("relax_penetration", false);

    std::unordered_set<std::string> target_set_storage;
    const std::unordered_set<std::string>* target_set_ptr = nullptr;
    if (params.contains("target_bodies") && params["target_bodies"].is_array() && !params["target_bodies"].empty()) {
        for (const auto& item : params["target_bodies"]) {
            if (item.is_string()) {
                target_set_storage.insert(item.get<std::string>());
            }
        }
        if (!target_set_storage.empty()) {
            target_set_ptr = &target_set_storage;
        }
    }

    CoreSettleResult core = run_core_3stage_settle(xml, steps, max_drop_m, target_set_ptr);
    if (!core.ok) {
        cli_exit_code = 1;
        return json{
            {"ok", false},
            {"error", core.error}
        };
    }

    std::string final_xml = core.xml;
    if (relax_penetration && core.rolled_back.empty() && target_set_ptr == nullptr) {
        final_xml = post_settle_relax_and_undamped_bake(final_xml);
    }

    std::string out_path = params.value("out", std::string());
    if (!out_path.empty()) {
        std::string write_err;
        if (!write_file_atomic(out_path, final_xml, write_err)) {
            cli_exit_code = 1;
            return json{
                {"ok", false},
                {"error", write_err}
            };
        }
    }

    json rolled_json = json::array();
    for (const auto& b : core.rolled_back) {
        rolled_json.push_back(b);
    }

    cli_exit_code = core.rolled_back.empty() ? 0 : 2;
    json out = json{
        {"ok", true},
        {"settled_count", core.settled_count},
        {"steps_run", core.steps_run},
        {"max_displacement_m", round_dec(core.max_disp, 5)},
        {"final_max_penetration_m", round_dec(core.final_pen, 5)},
        {"rolled_back_falls", rolled_json},
        {"bodies", core.bodies_json},
        {"settled_xml", final_xml},
        {"xml_sha256", sha256_hex(final_xml)}
    };
    if (!out_path.empty()) {
        out["out_path"] = out_path;
    }
    return out;
}

} // namespace mjbin
