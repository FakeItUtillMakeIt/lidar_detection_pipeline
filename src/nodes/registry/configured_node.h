#pragma once
#include "lidar_core/core/node_factory.h"

namespace lidar_core::nodes::view {
// Unlike the legacy registrar these nodes consume their parameters at construction.
template<class T>
struct Register {
    explicit Register(const char* name) {
        core::NodeFactory::instance().registerCreator(name, [](const nlohmann::json& params) {
            return std::make_shared<T>(params);
        });
    }
};
}
