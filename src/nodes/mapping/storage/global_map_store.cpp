#include "global_map_store.h"
#include <stdexcept>

#ifdef LIDAR_SQLITE
#include "3rd_party/log_mgr/log_mgr.h"
#include "lidar_core/messages/temporal_map_types.hpp"
#include <sqlite3.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include "geometry_layer.h"
#include <vector>

namespace lidar_core::nodes {
namespace {
using namespace storage;

class SqliteStore final : public GlobalMapStore {
    std::unique_ptr<sqlite3,decltype(&sqlite3_close)> handle_{nullptr,sqlite3_close};
    sqlite3* db_=nullptr;
    std::shared_ptr<const Snapshot> last_;
    struct Pose { int64_t frame,time; float x,y,z,yaw,pitch,roll; };
    std::vector<Pose> poses_;
    GeometryLayer geometry_;
    int64_t run_=0;
    void exec(const char* sql) { check(db_,sqlite3_exec(db_,sql,nullptr,nullptr,nullptr)); }

    // Clip every read/write to the active window. A partial write must
    // preserve neighbouring voxels in the same tile outside that window.
    template<class Visit>
    void tiles(const Snapshot& s,Box skip,Visit visit) {
        const auto b=bounds(s);
        Statement read(db_,"SELECT labels FROM tiles WHERE x=? AND y=? AND z=?");
        for (int i=tileOf(b.x,side);i<=tileOf(b.ex-1,side);++i)
        for (int j=tileOf(b.y,side);j<=tileOf(b.ey-1,side);++j)
        for (int k=tileOf(b.z,levels);k<=tileOf(b.ez-1,levels);++k) {
            const int x0=i*side,y0=j*side,z0=k*levels;
            Box clip{std::max(b.x,x0),std::max(b.y,y0),std::max(b.z,z0),
                     std::min(b.ex,x0+side),std::min(b.ey,y0+side),std::min(b.ez,z0+levels)};
            if (skip.contains(clip.x,clip.y,clip.z) && skip.contains(clip.ex-1,clip.ey-1,clip.ez-1))
                continue;
            read.bind(1,i); read.bind(2,j); read.bind(3,k);
            const uint8_t* old=nullptr;
            if (read.row()) {
                if (sqlite3_column_bytes(read.get(),0)!=int(sizeof(Tile)))
                    throw std::runtime_error("Invalid global map tile size");
                old=static_cast<const uint8_t*>(sqlite3_column_blob(read.get(),0));
            }
            auto rows=[&](auto fn) {
                for (int x=clip.x;x<clip.ex;++x)
                for (int y=clip.y;y<clip.ey;++y) {
                    const size_t local=s.index(x-b.x,y-b.y,clip.z-b.z);
                    const size_t tile=((x-x0)*side+y-y0)*levels+clip.z-z0;
                    fn(x,y,clip.z,local,tile,clip.ez-clip.z);
                }
            };
            visit(i,j,k,old,rows);
            read.reset();
        }
    }

public:
    SqliteStore(const std::string& path,const std::string& frame,float resolution,bool require_new) {
        if (frame.empty() || !(resolution>0 && std::isfinite(resolution)))
            throw std::invalid_argument("Global mapping requires map_frame and positive resolution");
        auto parent=std::filesystem::path(path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        int status=sqlite3_open(path.c_str(),&db_);
        handle_.reset(db_);
        check(db_,status);
        sqlite3_busy_timeout(db_,1500);
        exec("PRAGMA journal_mode=WAL; BEGIN IMMEDIATE;"
             "CREATE TABLE IF NOT EXISTS metadata(id INTEGER PRIMARY KEY,version INTEGER,frame TEXT,res REAL);"
             "CREATE TABLE IF NOT EXISTS tiles(x INTEGER,y INTEGER,z INTEGER,labels BLOB NOT NULL,"
             "PRIMARY KEY(x,y,z)) WITHOUT ROWID;"
             "CREATE TABLE IF NOT EXISTS geometry_tiles(x INTEGER,y INTEGER,z INTEGER,samples BLOB NOT NULL,"
             "PRIMARY KEY(x,y,z)) WITHOUT ROWID;"
             "CREATE TABLE IF NOT EXISTS rgb_tiles(x INTEGER,y INTEGER,z INTEGER,colors BLOB NOT NULL,"
             "PRIMARY KEY(x,y,z)) WITHOUT ROWID;"
             "CREATE TABLE IF NOT EXISTS texture_views(x INTEGER,y INTEGER,z INTEGER,slot INTEGER,"
             "stamp_ns INTEGER NOT NULL,eye_x REAL,eye_y REAL,eye_z REAL,samples BLOB NOT NULL,"
             "PRIMARY KEY(x,y,z,slot)) WITHOUT ROWID;"
             "CREATE TABLE IF NOT EXISTS attitude(run INTEGER,frame INTEGER,pitch REAL,roll REAL,"
             "PRIMARY KEY(run,frame)) WITHOUT ROWID;"
             "CREATE TABLE IF NOT EXISTS poses(run INTEGER,frame INTEGER,stamp_ns INTEGER,"
             "x REAL,y REAL,z REAL,yaw REAL,PRIMARY KEY(run,frame)) WITHOUT ROWID;");
        Statement init(db_,"INSERT OR IGNORE INTO metadata VALUES(1,1,?,?)");
        check(db_,sqlite3_bind_text(init.get(),1,frame.c_str(),-1,SQLITE_TRANSIENT));
        init.real(2,resolution);
        init.run();
        // The metadata insertion and collision check share a write lock.
        if (require_new && sqlite3_changes(db_) != 1)
            throw std::runtime_error("LiDAR map session already exists");
        Statement meta(db_,"SELECT version,frame,res FROM metadata WHERE id=1");
        if (!meta.row() || sqlite3_column_int(meta.get(),0)!=1 ||
            sqlite3_column_type(meta.get(),1)!=SQLITE_TEXT ||
            frame!=reinterpret_cast<const char*>(sqlite3_column_text(meta.get(),1)) ||
            sqlite3_column_double(meta.get(),2)!=resolution)
            throw std::runtime_error("Global map frame, format or resolution mismatch");
        meta.reset();
        Statement run(db_,"SELECT coalesce(max(run),0)+1 FROM poses");
        if (!run.row()) throw std::runtime_error("Cannot allocate global map run");
        run_=sqlite3_column_int64(run.get(),0);
        run.reset();
        exec("COMMIT");
    }

    ~SqliteStore() override {
        try {
            flush();
        } catch (const std::exception& e) {
            LOG_ERROR_FMT("[GlobalMap] Final flush failed: {}", e.what());
        }
    }

    size_t enter(const Snapshot& s,const Restore& restore) override {
        const Box overlap=last_ ? bounds(*last_) : Box{};
        flush();
        size_t loaded=0;
        tiles(s,overlap,[&](int,int,int,const uint8_t* old,auto rows) {
            if (!old) return;
            rows([&](int x,int y,int z,size_t local,size_t tile,int n) {
                for (int t=0;t<n;++t) {
                    auto c=old[tile+t];
                    if (!c || overlap.contains(x,y,z+t)) continue;
                    if (c<9 || c>19) throw std::runtime_error("Invalid global static label");
                    restore(local+t,c);
                    ++loaded;
                }
            });
        });
        return loaded;
    }

    void integrateGeometry(Snapshot& window,const core::EgoPosePacket& pose,
                           const std::vector<core::PointXYZI>& points,
                           const std::vector<core::CameraColorObservation>* cameras,
                           const core::TemporalMapConfig& config) override {
        geometry_.integrate(db_,window,pose,points,cameras,config);
    }

    void record(std::shared_ptr<const Snapshot> s,const core::EgoPosePacket& pose) override {
        last_=std::move(s);
        poses_.push_back({int64_t(pose.frame_id),int64_t(pose.timestamp_ns),
                          pose.transform[3],pose.transform[7],pose.transform[11],
                          core::yawFromTransform(pose.transform),
                          std::atan2(-pose.transform[8],std::hypot(pose.transform[9],pose.transform[10])),
                          std::atan2(pose.transform[9],pose.transform[10])});
        if (poses_.size()>=32) flush();
    }

    void flush() override {
        if (!last_ || poses_.empty()) return;
        exec("BEGIN IMMEDIATE");
        size_t changed=0;
        try {
            Statement put(db_,"INSERT OR REPLACE INTO tiles VALUES(?,?,?,?)");
            Statement erase(db_,"DELETE FROM tiles WHERE x=? AND y=? AND z=?");
            tiles(*last_,{},[&](int x,int y,int z,const uint8_t* old,auto rows) {
                Tile tile{};
                if (old) std::memcpy(tile.data(),old,tile.size());
                rows([&](int,int,int,size_t local,size_t offset,int n) {
                    std::memcpy(tile.data()+offset,last_->classes.data()+local,n);
                });
                if (old && !std::memcmp(old,tile.data(),tile.size())) return;
                const bool empty=std::all_of(tile.begin(),tile.end(),[](auto v){return !v;});
                if (!old && empty) return;
                auto& stmt=empty ? erase : put;
                stmt.bind(1,x); stmt.bind(2,y); stmt.bind(3,z);
                if (!empty) check(db_,sqlite3_bind_blob(stmt.get(),4,tile.data(),tile.size(),SQLITE_TRANSIENT));
                stmt.run();
                ++changed;
            });
            geometry_.write(db_);
            Statement insert(db_,"INSERT INTO poses VALUES(?,?,?,?,?,?,?)");
            Statement angles(db_,"INSERT INTO attitude VALUES(?,?,?,?)");
            for (auto p:poses_) {
                insert.bind(1,run_); insert.bind(2,p.frame); insert.bind(3,p.time);
                insert.real(4,p.x); insert.real(5,p.y); insert.real(6,p.z); insert.real(7,p.yaw);
                insert.run();
                angles.bind(1,run_); angles.bind(2,p.frame);
                angles.real(3,p.pitch); angles.real(4,p.roll);
                angles.run();
            }
            exec("COMMIT");
        } catch (...) {
            sqlite3_exec(db_,"ROLLBACK",nullptr,nullptr,nullptr);
            throw;
        }
        LOG_INFO_FMT("[GlobalMap] run={} frame={} changed_tiles={} poses={}",
                     run_,poses_.back().frame,changed,poses_.size());
        geometry_.committed();
        poses_.clear();
    }
};
} // namespace
#else
namespace lidar_core::nodes {
#endif

std::unique_ptr<GlobalMapStore> GlobalMapStore::open(const std::string& path,
                                                    const std::string& frame,float resolution,bool require_new) {
#ifdef LIDAR_SQLITE
    return std::make_unique<SqliteStore>(path,frame,resolution,require_new);
#else
    throw std::runtime_error("Global mapping needs SQLite3 development files at build time");
#endif
}
} // namespace lidar_core::nodes
