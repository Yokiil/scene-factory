#pragma once
#include <cstddef>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include "mjbin_common.hpp"

namespace mjbin {

struct CachedModelHandle {
    mjModel* model = nullptr;
    bool owned = false;
    bool cache_hit = false;
    std::string sha256;

    CachedModelHandle() = default;
    CachedModelHandle(const CachedModelHandle&) = delete;
    CachedModelHandle& operator=(const CachedModelHandle&) = delete;

    CachedModelHandle(CachedModelHandle&& other) noexcept
        : model(other.model),
          owned(other.owned),
          cache_hit(other.cache_hit),
          sha256(std::move(other.sha256)) {
        other.model = nullptr;
        other.owned = false;
    }

    CachedModelHandle& operator=(CachedModelHandle&& other) noexcept {
        if (this != &other) {
            reset();
            model = other.model;
            owned = other.owned;
            cache_hit = other.cache_hit;
            sha256 = std::move(other.sha256);
            other.model = nullptr;
            other.owned = false;
        }
        return *this;
    }

    ~CachedModelHandle() { reset(); }

    void reset() {
        if (owned && model != nullptr) {
            mj_deleteModel(model);
        }
        model = nullptr;
        owned = false;
    }
};

class ModelCache {
public:
    explicit ModelCache(std::size_t capacity = 0);
    ~ModelCache();

    ModelCache(const ModelCache&) = delete;
    ModelCache& operator=(const ModelCache&) = delete;

    void set_capacity(std::size_t capacity);
    std::size_t capacity() const;
    std::size_t size() const;
    void clear();

    // Acquire a read-only model (shared cached pointer when cache capacity > 0, owned otherwise).
    CachedModelHandle acquire_readonly(
        const std::string& xml,
        const std::string& precomputed_sha256,
        std::string& error_out
    );

    // Acquire a mutable copy (calls mj_copyModel on cached prototype when cache capacity > 0).
    CachedModelHandle acquire_mutable(
        const std::string& xml,
        const std::string& precomputed_sha256,
        std::string& error_out
    );

private:
    std::size_t capacity_ = 0;
    mutable std::mutex mutex_;
    std::list<std::pair<std::string, mjModel*>> lru_;
    std::unordered_map<std::string, decltype(lru_)::iterator> index_;
};

// Global process-wide cache configured by `mjbin serve --cache-models N` (0 in one-shot CLI mode).
ModelCache& global_model_cache();

// Helper utilities shared across ops.
bool read_file_bytes(const std::string& path, std::string& out_data, std::string& error_out);
bool write_file_atomic(const std::string& path, const std::string& content, std::string& error_out);

} // namespace mjbin
