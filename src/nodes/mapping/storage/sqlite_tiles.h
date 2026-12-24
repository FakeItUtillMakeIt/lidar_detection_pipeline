#pragma once

#include <sqlite3.h>

#include <array>
#include <cmath>
#include <stdexcept>

#include "global_map_store.h"

namespace lidar_core::nodes::storage {
using Snapshot = GlobalMapStore::Snapshot;
constexpr int side = 32, levels = 16;
using Tile = std::array<uint8_t, side * side * levels>;

inline void check(sqlite3* db, int status) {
    if (status != SQLITE_OK)
        throw std::runtime_error(std::string("Global map: ") + sqlite3_errmsg(db));
}

class Statement {
    sqlite3* db_;
    sqlite3_stmt* stmt_ = nullptr;

public:
    Statement(sqlite3* db, const char* sql) : db_(db) {
        check(db, sqlite3_prepare_v2(db, sql, -1, &stmt_, nullptr));
    }
    Statement(const Statement&) = delete;
    Statement& operator=(const Statement&) = delete;
    ~Statement() { sqlite3_finalize(stmt_); }
    sqlite3_stmt* get() { return stmt_; }
    void bind(int i, int64_t value) { check(db_, sqlite3_bind_int64(stmt_, i, value)); }
    void real(int i, double value) { check(db_, sqlite3_bind_double(stmt_, i, value)); }
    bool row() {
        const auto rc = sqlite3_step(stmt_);
        if (rc == SQLITE_ROW) return true;
        if (rc != SQLITE_DONE) check(db_, rc);
        return false;
    }
    void reset() { check(db_, sqlite3_reset(stmt_)); }
    void run() {
        if (row()) throw std::runtime_error("Unexpected global map result");
        reset();
    }
};

struct Box {
    int x, y, z, ex, ey, ez;
    bool contains(int i, int j, int k) const {
        return i >= x && i < ex && j >= y && j < ey && k >= z && k < ez;
    }
};

inline Box bounds(const Snapshot& s) {
    auto cell = [&](float v) {
        const auto index = std::round(double(v) / s.resolution);
        if (!(std::abs(index) < 1.e9)) throw std::runtime_error("Global map origin out of range");
        return int(index);
    };
    int x = cell(s.origin_x), y = cell(s.origin_y), z = cell(s.origin_z);
    return {x, y, z, x + s.width, y + s.height, z + s.depth};
}

// Integer division in C++ truncates toward zero. Tile -1 ends at cell -1.
inline int tileOf(int v, int n) { return v / n - (v % n < 0); }

}  // namespace lidar_core::nodes::storage
