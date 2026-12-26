target_sources(lidar_nodes PRIVATE
    bev/bev_visualizer_node.cpp occupancy/occupancy_visualizer_node.cpp
    occupancy/temporal_map_visualizer_node.cpp occupancy/temporal_map_3d_renderer.cpp)
if(WITH_PLANNER)
    target_sources(lidar_nodes PRIVATE overlays/trajectory_visualizer_node.cpp)
endif()
if(WITH_FREE_VIEW)
    target_sources(lidar_nodes PRIVATE
        free_view/camera.cpp free_view/scene.cpp free_view/raster.cu
        free_view/composite.cpp free_view/perception.cpp free_view/visualizer.cpp
        free_view/navigation_overlay.cpp
        gaussian/camera_surface.cpp gaussian/gaussian_map.cpp gaussian/gaussian_map_node.cpp
        depth/depth_alignment.cpp)
    target_link_libraries(lidar_nodes PUBLIC CUDA::cudart)
    target_sources(lidar_nodes PRIVATE free_view/vehicle_asset.cpp)
    find_package(assimp QUIET)
    if(TARGET assimp::assimp)
        target_link_libraries(lidar_nodes PRIVATE assimp::assimp)
        target_compile_definitions(lidar_nodes PRIVATE WITH_VEHICLE_GLB)
    endif()
    if(WITH_DEPTH_TRT)
        target_sources(lidar_nodes PRIVATE depth/depth_trt.cu)
        target_compile_definitions(lidar_nodes PRIVATE WITH_DEPTH_TRT)
        target_link_libraries(lidar_nodes PRIVATE lidar_tensorrt)
    endif()
endif()
