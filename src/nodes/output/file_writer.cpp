#include "3rd_party/log_mgr/log_mgr.h"
#include "file_writer.hpp"
#include <sys/stat.h>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>

namespace pipeline {

namespace {
void ensureDirectoryTree(const std::string& path) {
    if (path.empty()) return;
    std::string current;
    size_t i = 0;
    if (path[0] == '/') {
        current = "/";
        i = 1;
    }
    while (i < path.size()) {
        const size_t slash = path.find('/', i);
        const std::string part = path.substr(
            i, slash == std::string::npos ? std::string::npos : slash - i);
        if (!part.empty()) {
            if (!current.empty() && current.back() != '/') current += '/';
            current += part;
            mkdir(current.c_str(), 0755);
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
}
}  // namespace

bool FileWriter::init(const OutputConfig& config) {
    output_dir_ = config.output_dir;
    ensureDirectoryTree(output_dir_);
    return true;
}

void FileWriter::write(const std::vector<Detection>& dets, uint64_t frame_id) {
    std::ostringstream oss;
    oss << output_dir_ << "/" << std::setfill('0') << std::setw(6) << frame_id << ".txt";

    std::ofstream ofs(oss.str());
    if (!ofs.is_open()) {
        LOG_ERROR_FMT("Cannot open output file: {}", oss.str());
        return;
    }

    for (const auto& det : dets) {
        ofs << det.x << " " << det.y << " " << det.z << " "
            << det.w << " " << det.l << " " << det.h << " "
            << det.rt << " " << det.class_id << " " << det.score << " "
            << det.track_id << " " << det.vx << " " << det.vy << " " 
            << det.speed << " " << det.heading << "\n";
    }
}

void FileWriter::close() {}

}  // namespace pipeline
