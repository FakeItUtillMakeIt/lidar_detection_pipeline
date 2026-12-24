#include "photo_raster.h"
#include <stdexcept>

namespace lidar_core::nodes::storage::photo {
Batch CudaBackend::run(const Cloud&, const std::vector<View>&) {
    throw std::runtime_error("built without WITH_FREE_VIEW");
}
}  // namespace lidar_core::nodes::storage::photo
