add_library(lidar_sscrs STATIC
    sscrs/weights.cpp sscrs/sparse_ops.cu sscrs/preprocess.cu sscrs/sparse_conv.cu
    sscrs/semantic_branch.cpp sscrs/semantic_branch.cu
    sscrs/sscrs_engine.cpp sscrs/sscrs_engine_kernels.cu)
set_target_properties(lidar_sscrs PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(lidar_sscrs PUBLIC lidar_inference lidar_core)
target_sources(lidar_nodes PRIVATE occupancy_fusion.cpp occupancy_infer_node.cpp occupancy_file_infer_node.cpp)
target_link_libraries(lidar_nodes PRIVATE lidar_sscrs)
if(WITH_OPENCV)
    target_sources(lidar_nodes PRIVATE occupancy_instance_extractor.cpp instance_fusion.cpp flashocc/engine.cu flashocc/flashocc_node.cpp
        flashocc/camera_source.cpp)
endif()
