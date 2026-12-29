#include "vfs_loader.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <vector>

namespace mjbin {
namespace {

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const std::uint8_t* data, std::size_t len) {
        for (std::size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                transform(buf_.data());
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    std::array<std::uint8_t, 32> finalize() {
        std::uint64_t total_bits = bit_len_ + static_cast<std::uint64_t>(buf_len_) * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) {
                buf_[buf_len_++] = 0;
            }
            transform(buf_.data());
            buf_len_ = 0;
        }
        while (buf_len_ < 56) {
            buf_[buf_len_++] = 0;
        }
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<std::uint8_t>((total_bits >> (i * 8)) & 0xFFu);
        }
        transform(buf_.data());

        std::array<std::uint8_t, 32> hash{};
        for (int i = 0; i < 8; ++i) {
            hash[i * 4 + 0] = static_cast<std::uint8_t>((state_[i] >> 24) & 0xFFu);
            hash[i * 4 + 1] = static_cast<std::uint8_t>((state_[i] >> 16) & 0xFFu);
            hash[i * 4 + 2] = static_cast<std::uint8_t>((state_[i] >> 8) & 0xFFu);
            hash[i * 4 + 3] = static_cast<std::uint8_t>(state_[i] & 0xFFu);
        }
        return hash;
    }

private:
    static inline std::uint32_t rotr(std::uint32_t x, std::uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const std::uint8_t block[64]) {
        static constexpr std::uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4 + 0]) << 24)
                 | (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16)
                 | (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8)
                 | static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            std::uint32_t ch = (e & f) ^ ((~e) & g);
            std::uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            std::uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::uint32_t state_[8]{};
    std::uint64_t bit_len_ = 0;
    std::array<std::uint8_t, 64> buf_{};
    std::size_t buf_len_ = 0;
};

} // namespace

std::string sha256_hex(const std::string& data) {
    Sha256 hasher;
    if (!data.empty()) {
        hasher.update(reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
    }
    auto digest = hasher.finalize();
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(digest[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

mjModel* compile_xml_from_string(const std::string& xml, std::string& error_out) {
    error_out.clear();
    if (xml.empty()) {
        error_out = "XML string is empty";
        return nullptr;
    }
    if (xml.size() > static_cast<std::size_t>(INT32_MAX - 16)) {
        error_out = "XML exceeds VFS buffer limit";
        return nullptr;
    }

    auto vfs = std::make_unique<mjVFS>();
    mj_defaultVFS(vfs.get());
    const char* kVirtualName = "scene_in_memory.xml";
    int vfs_rc = mj_addBufferVFS(
        vfs.get(),
        kVirtualName,
        xml.data(),
        static_cast<int>(xml.size())
    );
    if (vfs_rc != 0) {
        mj_deleteVFS(vfs.get());
        error_out = "mj_addBufferVFS failed with code " + std::to_string(vfs_rc);
        return nullptr;
    }

    char err_buf[2048] = {0};
    mjModel* model = mj_loadXML(kVirtualName, vfs.get(), err_buf, static_cast<int>(sizeof(err_buf)));
    mj_deleteVFS(vfs.get());

    if (model == nullptr) {
        error_out = (err_buf[0] != '\0') ? std::string(err_buf) : std::string("mj_loadXML returned null");
    }
    return model;
}

ModelCache::ModelCache(std::size_t capacity) : capacity_(capacity) {}

ModelCache::~ModelCache() {
    clear();
}

void ModelCache::set_capacity(std::size_t capacity) {
    std::lock_guard<std::mutex> lock(mutex_);
    capacity_ = capacity;
    while (lru_.size() > capacity_) {
        auto& back = lru_.back();
        if (back.second != nullptr) {
            mj_deleteModel(back.second);
        }
        index_.erase(back.first);
        lru_.pop_back();
    }
}

std::size_t ModelCache::capacity() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return capacity_;
}

std::size_t ModelCache::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lru_.size();
}

void ModelCache::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& kv : lru_) {
        if (kv.second != nullptr) {
            mj_deleteModel(kv.second);
        }
    }
    lru_.clear();
    index_.clear();
}

CachedModelHandle ModelCache::acquire_readonly(
    const std::string& xml,
    const std::string& precomputed_sha256,
    std::string& error_out
) {
    CachedModelHandle handle;
    handle.sha256 = precomputed_sha256.empty() ? sha256_hex(xml) : precomputed_sha256;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (capacity_ > 0) {
            auto it = index_.find(handle.sha256);
            if (it != index_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                handle.model = it->second->second;
                handle.owned = false;
                handle.cache_hit = true;
                return handle;
            }
        }
    }

    mjModel* compiled = compile_xml_from_string(xml, error_out);
    if (compiled == nullptr) {
        return handle;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (capacity_ == 0) {
        handle.model = compiled;
        handle.owned = true;
        handle.cache_hit = false;
        return handle;
    }

    auto it = index_.find(handle.sha256);
    if (it != index_.end()) {
        mj_deleteModel(compiled);
        lru_.splice(lru_.begin(), lru_, it->second);
        handle.model = it->second->second;
        handle.owned = false;
        handle.cache_hit = true;
        return handle;
    }

    while (lru_.size() >= capacity_) {
        auto& back = lru_.back();
        if (back.second != nullptr) {
            mj_deleteModel(back.second);
        }
        index_.erase(back.first);
        lru_.pop_back();
    }
    lru_.emplace_front(handle.sha256, compiled);
    index_[handle.sha256] = lru_.begin();
    handle.model = compiled;
    handle.owned = false;
    handle.cache_hit = false;
    return handle;
}

CachedModelHandle ModelCache::acquire_mutable(
    const std::string& xml,
    const std::string& precomputed_sha256,
    std::string& error_out
) {
    CachedModelHandle ro = acquire_readonly(xml, precomputed_sha256, error_out);
    if (ro.model == nullptr) {
        return ro;
    }
    if (ro.owned) {
        return ro;
    }
    mjModel* copy = mj_copyModel(nullptr, ro.model);
    if (copy == nullptr) {
        error_out = "mj_copyModel failed";
        return CachedModelHandle{};
    }
    CachedModelHandle mut;
    mut.model = copy;
    mut.owned = true;
    mut.cache_hit = ro.cache_hit;
    mut.sha256 = std::move(ro.sha256);
    return mut;
}

ModelCache& global_model_cache() {
    static ModelCache instance(0);
    return instance;
}

bool read_file_bytes(const std::string& path, std::string& out_data, std::string& error_out) {
    out_data.clear();
    error_out.clear();
    std::ifstream ifs(std::filesystem::u8path(path), std::ios::binary);
    if (!ifs) {
        error_out = "failed to open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        error_out = "failed while reading file: " + path;
        return false;
    }
    out_data = oss.str();
    return true;
}

bool write_file_atomic(const std::string& path, const std::string& content, std::string& error_out) {
    error_out.clear();
    try {
        std::filesystem::path dest = std::filesystem::u8path(path);
        if (dest.has_parent_path() && !dest.parent_path().empty()) {
            std::filesystem::create_directories(dest.parent_path());
        }
        std::filesystem::path tmp = dest;
        tmp += ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                error_out = "failed to open temp file for writing: " + tmp.u8string();
                return false;
            }
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            ofs.flush();
            if (!ofs) {
                error_out = "failed while writing temp file: " + tmp.u8string();
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::rename(tmp, dest, ec);
        if (ec) {
            std::filesystem::remove(dest, ec);
            ec.clear();
            std::filesystem::rename(tmp, dest, ec);
            if (ec) {
                error_out = "failed to rename temp file to destination: " + ec.message();
                return false;
            }
        }
        return true;
    } catch (const std::exception& ex) {
        error_out = std::string("write_file_atomic exception: ") + ex.what();
        return false;
    }
}

json run_doctor() {
    unsigned int threads = std::thread::hardware_concurrency();
    if (threads == 0) {
        threads = 1;
    }
    const char* mj_ver = mj_versionString();
#if defined(_WIN32)
    const char* platform = "windows";
#elif defined(__linux__)
    const char* platform = "linux";
#elif defined(__APPLE__)
    const char* platform = "darwin";
#else
    const char* platform = "unknown";
#endif
#if defined(__x86_64__) || defined(_M_X64)
    const char* arch = "amd64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    const char* arch = "arm64";
#else
    const char* arch = "unknown";
#endif

    // Self-check in-memory VFS compilation with a minimal valid MJCF model.
    std::string self_err;
    const std::string probe_xml =
        "<mujoco model=\"doctor_probe\"><worldbody>"
        "<geom type=\"plane\" size=\"1 1 0.05\"/>"
        "<body name=\"b\" pos=\"0 0 0.05\"><freejoint/><geom type=\"sphere\" size=\"0.03\"/></body>"
        "</worldbody></mujoco>";
    mjModel* m = compile_xml_from_string(probe_xml, self_err);
    bool probe_ok = false;
    if (m != nullptr) {
        mjData* d = mj_makeData(m);
        if (d != nullptr) {
            mj_step(m, d);
            probe_ok = true;
            mj_deleteData(d);
        }
        mj_deleteModel(m);
    }

    return json{
        {"ok", probe_ok},
        {"version", "0.2.0"},
        {"mujoco_version", mj_ver ? std::string(mj_ver) : std::string("unknown")},
        {"mujoco_version_num", mj_version()},
        {"static_build", true},
        {"platform", platform},
        {"arch", arch},
        {"cpu_threads", threads},
        {"cache_capacity", global_model_cache().capacity()},
        {"cache_entries", global_model_cache().size()},
        {"ops", json::array({"doctor", "verify", "settle", "lift-check", "randomize", "spatial", "step", "render", "serve"})}
    };
}

} // namespace mjbin
