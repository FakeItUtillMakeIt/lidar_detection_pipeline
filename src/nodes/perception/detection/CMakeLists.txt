target_sources(lidar_nodes PRIVATE
    detection_infer_node.cpp
    pointpillar/engine.cpp pointpillar/detector.cpp pointpillar/pointpillar-scatter.cpp
    pointpillar/lidar-backbone.cu pointpillar/lidar-postprocess.cu
    pointpillar/lidar-voxelization.cu pointpillar/pillarscatter-kernel.cu
    second/second-voxelization.cu second/second-backbone.cu second/second-detector.cpp)
