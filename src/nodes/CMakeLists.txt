add_library(lidar_nodes SHARED
    registry/parameters.cpp
    source/bin_source_node.cpp source/bin_reader.cpp source/closed_loop_source_node.cpp
    source/reader.cpp
    source/raw_udp_reader.cpp source/velodyne_reader.cpp
    source/cloud_fanout_node.cpp source/replay/track_replay.cpp
    localization/pose_estimator_node.cpp localization/lidar_odometry.cpp
    localization/submap_odometry.cpp localization/history_matcher.cpp
    mapping/color/camera_color_projector.cpp mapping/color/multi_camera_color_projector.cpp
    mapping/temporal_occupancy/temporal_occupancy_map.cpp
    mapping/storage/global_map_store.cpp
    mapping/temporal_occupancy/temporal_occupancy_map_node.cpp
    output/output.cpp output/file_writer.cpp output/file_output_node.cpp)
target_include_directories(lidar_nodes PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(lidar_nodes PUBLIC lidar_core)
if(SQLite3_FOUND)
    target_compile_definitions(lidar_nodes PRIVATE LIDAR_SQLITE)
    target_link_libraries(lidar_nodes PRIVATE SQLite::SQLite3)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The application discovers nodes through registration at library load time.
    target_link_options(lidar_nodes PRIVATE "LINKER:--no-undefined" INTERFACE "LINKER:--no-as-needed")
endif()
if(WITH_OPENCV)
    target_compile_definitions(lidar_nodes PUBLIC WITH_OPENCV)
    target_link_libraries(lidar_nodes PUBLIC ${OpenCV_LIBS})
endif()
if(WITH_OCCUPANCY OR WITH_DETECTION)
    add_library(lidar_inference STATIC ../common/tensorrt/tensorrt.cpp)
    set_target_properties(lidar_inference PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(lidar_inference PUBLIC ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(lidar_inference PUBLIC lidar_tensorrt)
    target_link_libraries(lidar_nodes PRIVATE lidar_inference)
endif()
if(WITH_OCCUPANCY)
    add_subdirectory(perception/occupancy)
endif()
if(WITH_DETECTION)
    add_subdirectory(perception/detection)
endif()
if(WITH_TRACK)
    set(ocsort ${PROJECT_SOURCE_DIR}/3rd_party/tracker/OCSort)
    target_include_directories(lidar_nodes PRIVATE ${ocsort})
    target_compile_definitions(lidar_nodes PRIVATE WITH_TRACK)
    target_sources(lidar_nodes PRIVATE
        perception/tracking/occupancy_instance_tracker.cpp
        perception/tracking/ocsort_adapter.cpp perception/tracking/tracker_node.cpp
        ${ocsort}/OCSort.cpp ${ocsort}/KalmanBoxTracker.cpp ${ocsort}/KalmanFilter.cpp
        ${ocsort}/Association.cpp ${ocsort}/Utilities.cpp ${ocsort}/lapjv.cpp)
endif()
if(WITH_ATTRIBUTE)
    target_sources(lidar_nodes PRIVATE perception/attribute/attribute_node.cpp)
endif()
if(WITH_PLANNER)
    target_sources(lidar_nodes PRIVATE mapping/costmap/occupancy_costmap_node.cpp
        planning/dynamic/motion_predictor.cpp planning/dynamic/replay.cpp planning/dynamic/world_scene.cpp
        mapping/temporal_occupancy/static_cloud.cpp
        planning/dynamic/static_occupancy.cpp planning/dynamic/spacetime_planner.cpp
        planning/dynamic/vehicle_simulator.cpp planning/dynamic/frame_rebase.cpp
        planning/astar/astar_planner.cpp planning/potential_field/potential_field_planner.cpp
        planning/navigation/global_navigation.cpp planning/navigation/global_route_tracker.cpp)
endif()
if(WITH_CONTROL)
    target_sources(lidar_nodes PRIVATE
        control/pid/pid_controller.cpp
        control/output/control_output_node.cpp)
endif()
if(WITH_VISUALIZATION)
    add_subdirectory(visualization)
endif()
if(WITH_FREE_VIEW)
    target_sources(lidar_nodes PRIVATE mapping/storage/photo_raster.cu)
else()
    target_sources(lidar_nodes PRIVATE mapping/storage/photo_cpu_only.cpp)
endif()
