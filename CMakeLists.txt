cmake_minimum_required(VERSION 3.18)

# CUDA 编译器和架构 (可以通过 -D 覆盖，例如 -DCMAKE_CUDA_ARCHITECTURES=89)
if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda-13.1/bin/nvcc" CACHE STRING "CUDA compiler path")
endif()
if(NOT CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "/usr/bin/g++-9" CACHE STRING "C++ compiler path")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA architectures (e.g. 86 for Ampere, 89 for Ada)")
endif()

project(lidar_detection_pipeline
    VERSION 1.0.0
    DESCRIPTION "Modular LiDAR detection pipeline"
    LANGUAGES CXX CUDA
)

enable_testing()

# ------------------------------------------------------------------------------
# 1. 选项配置
# ------------------------------------------------------------------------------
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build, options are: Debug Release MinSizeRel RelWithDebInfo.")
option(WITH_ROS2 "Build with ROS2 support" OFF)
option(WITH_OPENCV "Build with OpenCV BEV visualization" ON)
option(WITH_TRACK "Build with tracking support" ON)
option(WITH_ATTRIBUTE "Build with attribute node" ON)
option(WITH_PLANNER "Build with planning support" ON)

# OpenCV
if(WITH_OPENCV)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
endif()

# Eigen (跟踪与位姿/点云里程计)
find_package(Eigen3 REQUIRED)

# ------------------------------------------------------------------------------
# 2. 全局编译设置
# ------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# 导出 compile_commands.json
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# CUDA 编译选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler --expt-relaxed-constexpr")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -Wno-deprecated-declarations")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -Xcompiler -O3")

include(FetchContent)
FetchContent_Declare(
    nlohmann_json
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/3rd_party/nlohmann_json
)
FetchContent_MakeAvailable(nlohmann_json)

find_package(spdlog QUIET)
if(NOT spdlog_FOUND)
    message(STATUS "System spdlog not found, fetching v1.9.2 from GitHub...")
    include(FetchContent)
    FetchContent_Declare(
        spdlog
        GIT_REPOSITORY https://github.com/gabime/spdlog.git
        GIT_TAG v1.9.2
        GIT_SHALLOW TRUE
    )
    set(SPDLOG_BUILD_SHARED ON CACHE BOOL "" FORCE)
    set(SPDLOG_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(spdlog)
endif()
find_package(spdlog REQUIRED)
find_package(GTest REQUIRED)

# ------------------------------------------------------------------------------
# 3. 依赖管理
# ------------------------------------------------------------------------------
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    $ENV{TensorRT_Inc}
)

link_directories(
    ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES}
    $ENV{TensorRT_Lib}
)

# ------------------------------------------------------------------------------
# 4. 核心库构建
# ------------------------------------------------------------------------------
add_library(lidar_core SHARED
    src/core/node.cpp
    src/core/pipeline_manager.cpp
    src/core/async_pipeline.cpp
    src/nodes/registry/node_factory.cpp
    ${PROJECT_SOURCE_DIR}/3rd_party/log_mgr/log_mgr.cpp
)

set_target_properties(lidar_core PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

target_include_directories(lidar_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/registry
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/source
)

target_link_libraries(lidar_core
    PUBLIC
        nlohmann_json::nlohmann_json
        Eigen3::Eigen
)

# ------------------------------------------------------------------------------
# 4.1 SSC-RS 推理组件库
# ------------------------------------------------------------------------------
add_library(lidar_sscrs STATIC
    src/nodes/infer/sscrs/weights.cpp
    src/nodes/infer/sscrs/sparse_ops.cu
    src/nodes/infer/sscrs/preprocess.cu
    src/nodes/infer/sscrs/sparse_conv.cu
    src/nodes/infer/sscrs/semantic_branch.cpp
    src/nodes/infer/sscrs/semantic_branch.cu
    src/nodes/infer/sscrs/sscrs_engine.cpp
    src/nodes/infer/sscrs/sscrs_engine_kernels.cu
)

set_target_properties(lidar_sscrs PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

target_include_directories(lidar_sscrs
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/sscrs
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_link_libraries(lidar_sscrs
    PUBLIC
        -lcudart
)

# ------------------------------------------------------------------------------
# 5. 节点库构建
# ------------------------------------------------------------------------------

# 源节点
set(SOURCE_NODE_SOURCES
    src/nodes/source/track_replay.cpp
    src/nodes/source/reader.cpp
    src/nodes/source/bin_reader.cpp
    src/nodes/source/velodyne_reader.cpp
    src/nodes/source/raw_udp_reader.cpp
    src/nodes/source/bin_source_node.cpp
    src/nodes/source/cloud_fanout_node.cpp
)

# 时序地图与位姿节点
set(MAPPING_NODE_SOURCES
    src/nodes/mapping/temporal_occupancy_map.cpp
    src/nodes/mapping/temporal_occupancy_map_node.cpp
    src/nodes/mapping/lidar_odometry.cpp
    src/nodes/mapping/pose_estimator_node.cpp
    src/nodes/mapping/camera_color_projector.cpp
    src/nodes/mapping/multi_camera_color_projector.cpp
)

# 推理节点 (包含 CUDA 文件)
set(INFER_NODE_SOURCES
    src/nodes/infer/pointpillar/engine.cpp
    src/nodes/infer/detection_infer_node.cpp
    src/nodes/infer/occupancy_infer_node.cpp
    src/nodes/infer/occupancy_file_infer_node.cpp
    src/nodes/infer/common/tensorrt.cpp
    src/nodes/infer/pointpillar/detector.cpp
    src/nodes/infer/pointpillar/pointpillar-scatter.cpp
    src/nodes/infer/pointpillar/lidar-backbone.cu
    src/nodes/infer/pointpillar/lidar-postprocess.cu
    src/nodes/infer/pointpillar/lidar-voxelization.cu
    src/nodes/infer/pointpillar/pillarscatter-kernel.cu
    src/nodes/infer/second/second-voxelization.cu
    src/nodes/infer/second/second-backbone.cu
    src/nodes/infer/second/second-detector.cpp
)

# 输出节点
set(OUTPUT_NODE_SOURCES
    src/nodes/output/output.cpp
    src/nodes/output/file_writer.cpp
    src/nodes/output/file_output_node.cpp
    src/nodes/output/bev_visualizer_node.cpp
    src/nodes/output/occupancy_visualizer_node.cpp
    src/nodes/output/temporal_map_visualizer_node.cpp
    src/nodes/output/temporal_map_3d_renderer.cpp
)

if(WITH_OPENCV)
    list(APPEND OUTPUT_NODE_SOURCES
        src/nodes/output/free_view/camera.cpp
        src/nodes/output/free_view/scene.cpp
        src/nodes/output/free_view/raster.cu
        src/nodes/mapping/camera_surface.cpp
        src/nodes/mapping/depth_trt.cu
        src/nodes/mapping/depth_alignment.cpp
        src/nodes/output/free_view/composite.cpp
        src/nodes/output/free_view/perception.cpp
        src/nodes/mapping/gaussian_map.cpp
        src/nodes/mapping/gaussian_map_node.cpp
        src/nodes/output/free_view/visualizer.cpp
    )
endif()

# 跟踪节点
set(TRACK_NODE_SOURCES
    src/nodes/registry/node_registry.cpp
)

if(WITH_TRACK)
    list(APPEND TRACK_NODE_SOURCES
        src/nodes/track/ocsort_adapter.cpp
        src/nodes/track/tracker_node.cpp
        3rd_party/tracker/OCSort/OCSort.cpp
        3rd_party/tracker/OCSort/KalmanBoxTracker.cpp
        3rd_party/tracker/OCSort/KalmanFilter.cpp
        3rd_party/tracker/OCSort/Association.cpp
        3rd_party/tracker/OCSort/Utilities.cpp
        3rd_party/tracker/OCSort/lapjv.cpp
    )
endif()

# 属性节点
if(WITH_ATTRIBUTE)
    set(ATTRIBUTE_NODE_SOURCES
        src/nodes/attribute/attribute_node.cpp
    )
endif()

# 规划节点
if(WITH_PLANNER)
    set(PLANNER_NODE_SOURCES
        src/nodes/planner/occupancy_costmap_node.cpp
        src/nodes/planner/potential_field_planner.cpp
        src/nodes/planner/astar_planner.cpp
        src/nodes/output/trajectory_visualizer_node.cpp
        src/nodes/control/pid_controller.cpp
    )
endif()

add_library(lidar_nodes SHARED
    ${SOURCE_NODE_SOURCES}
    ${MAPPING_NODE_SOURCES}
    ${INFER_NODE_SOURCES}
    ${OUTPUT_NODE_SOURCES}
    ${TRACK_NODE_SOURCES}
    ${ATTRIBUTE_NODE_SOURCES}
    ${PLANNER_NODE_SOURCES}
    ${PROJECT_SOURCE_DIR}/3rd_party/log_mgr/log_mgr.cpp
)

target_include_directories(lidar_nodes
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/registry
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/source
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/common
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/pointpillar
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/second
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/output
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/track
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/attribute
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/planner
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/control
        ${CMAKE_CURRENT_SOURCE_DIR}/3rd_party/tracker/OCSort
)

target_link_libraries(lidar_nodes
    PUBLIC
        spdlog::spdlog
        lidar_core
        Eigen3::Eigen
    PRIVATE
        lidar_sscrs
        libnvinfer.so
        libnvinfer_plugin.so
)

if(WITH_OPENCV)
    target_link_libraries(lidar_nodes PRIVATE ${OpenCV_LIBS})
    target_compile_definitions(lidar_nodes PRIVATE WITH_OPENCV)
endif()

if(WITH_TRACK)
    target_compile_definitions(lidar_nodes PRIVATE WITH_TRACK)
endif()

# ------------------------------------------------------------------------------
# 6. 主程序构建
# ------------------------------------------------------------------------------
add_executable(lidar_app example/main.cpp 
    ${PROJECT_SOURCE_DIR}/3rd_party/log_mgr/log_mgr.cpp)

target_link_libraries(lidar_app
    PRIVATE
        lidar_core
        lidar_nodes
        libnvinfer.so
        libnvinfer_plugin.so
)

set_target_properties(lidar_app PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

# ------------------------------------------------------------------------------
# 7. 测试执行程序
# ------------------------------------------------------------------------------
add_executable(test_second example/test_second_detailed.cpp)

target_include_directories(test_second
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/common
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/pointpillar
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/second
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        $ENV{TensorRT_Inc}
)

target_link_libraries(test_second
    PRIVATE
        lidar_nodes
        lidar_core
        -lcudart
        libnvinfer.so
        libnvinfer_plugin.so
)

# ------------------------------------------------------------------------------
# 7.1 SSC-RS 单元测试
# ------------------------------------------------------------------------------
add_executable(test_occupancy_packet tests/sscrs/test_occupancy_packet.cpp)

target_include_directories(test_occupancy_packet
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
)

target_link_libraries(test_occupancy_packet
    PRIVATE
        lidar_core
        GTest::gtest_main
)

set_target_properties(test_occupancy_packet PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME occupancy_packet COMMAND test_occupancy_packet)

add_executable(test_weights tests/sscrs/test_weights.cpp)

target_include_directories(test_weights
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
)

target_link_libraries(test_weights
    PRIVATE
        lidar_sscrs
        GTest::gtest_main
        -lcudart
)

set_target_properties(test_weights PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME weights COMMAND test_weights)

add_executable(test_sparse_ops tests/sscrs/test_sparse_ops.cpp)

target_include_directories(test_sparse_ops
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
)

target_link_libraries(test_sparse_ops
    PRIVATE
        lidar_sscrs
        GTest::gtest_main
        -lcudart
)

set_target_properties(test_sparse_ops PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME sparse_ops COMMAND test_sparse_ops)

add_executable(test_preprocess tests/sscrs/test_preprocess.cpp)

target_include_directories(test_preprocess
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
)

target_link_libraries(test_preprocess
    PRIVATE
        lidar_sscrs
        GTest::gtest_main
        -lcudart
)

set_target_properties(test_preprocess PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME preprocess COMMAND test_preprocess)

add_executable(test_sparse_conv tests/sscrs/test_sparse_conv.cpp)

target_include_directories(test_sparse_conv
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
)

target_link_libraries(test_sparse_conv
    PRIVATE
        lidar_sscrs
        GTest::gtest_main
        -lcudart
)

set_target_properties(test_sparse_conv PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME sparse_conv COMMAND test_sparse_conv)

add_executable(test_semantic_branch tests/sscrs/test_semantic_branch.cpp)

target_include_directories(test_semantic_branch
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
)

target_link_libraries(test_semantic_branch
    PRIVATE
        lidar_sscrs
        GTest::gtest_main
        -lcudart
)

set_target_properties(test_semantic_branch PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME semantic_branch COMMAND test_semantic_branch)

add_executable(test_dense_engine
    tests/sscrs/test_dense_engine.cpp
    src/nodes/infer/common/tensorrt.cpp
)

target_include_directories(test_dense_engine
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/common
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        $ENV{TensorRT_Inc}
)

target_link_libraries(test_dense_engine
    PRIVATE
        GTest::gtest_main
        -lcudart
        libnvinfer.so
)

set_target_properties(test_dense_engine PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME dense_engine COMMAND test_dense_engine)

add_executable(test_sscrs_engine
    tests/sscrs/test_sscrs_engine.cpp
    src/nodes/infer/common/tensorrt.cpp
)

target_include_directories(test_sscrs_engine
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/common
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        $ENV{TensorRT_Inc}
)

target_link_libraries(test_sscrs_engine
    PRIVATE
        lidar_sscrs
        GTest::gtest_main
        nlohmann_json::nlohmann_json
        -lcudart
        libnvinfer.so
)

set_target_properties(test_sscrs_engine PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME sscrs_engine COMMAND test_sscrs_engine)

add_executable(test_occupancy_infer_node tests/sscrs/test_occupancy_infer_node.cpp)

target_include_directories(test_occupancy_infer_node
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/common
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        $ENV{TensorRT_Inc}
)

target_link_libraries(test_occupancy_infer_node
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
)

set_target_properties(test_occupancy_infer_node PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME occupancy_infer_node COMMAND test_occupancy_infer_node)

if(WITH_OPENCV)
    add_executable(test_occupancy_visualizer tests/sscrs/test_occupancy_visualizer.cpp)

    target_include_directories(test_occupancy_visualizer
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/output
    )

    target_compile_definitions(test_occupancy_visualizer PRIVATE WITH_OPENCV)

    target_link_libraries(test_occupancy_visualizer
        PRIVATE
            lidar_nodes
            lidar_core
            GTest::gtest_main
            ${OpenCV_LIBS}
    )

    set_target_properties(test_occupancy_visualizer PROPERTIES
        LINKER_LANGUAGE CXX
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS OFF
    )

    add_test(NAME occupancy_visualizer COMMAND test_occupancy_visualizer)
endif()

add_executable(test_occupancy_costmap tests/sscrs/test_occupancy_costmap.cpp)

target_include_directories(test_occupancy_costmap
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/planner
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/source
)

if(WITH_OPENCV)
    target_compile_definitions(test_occupancy_costmap PRIVATE WITH_OPENCV)
endif()

target_link_libraries(test_occupancy_costmap
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
)

if(WITH_OPENCV)
    target_link_libraries(test_occupancy_costmap PRIVATE ${OpenCV_LIBS})
endif()

set_target_properties(test_occupancy_costmap PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME occupancy_costmap COMMAND test_occupancy_costmap)

add_executable(test_planner_costmap tests/sscrs/test_planner_costmap.cpp)

target_include_directories(test_planner_costmap
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/planner
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/source
)

target_link_libraries(test_planner_costmap
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
)

set_target_properties(test_planner_costmap PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME planner_costmap COMMAND test_planner_costmap)

add_executable(test_temporal_map_types tests/sscrs/test_temporal_map_types.cpp)

target_include_directories(test_temporal_map_types
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
)

target_link_libraries(test_temporal_map_types
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
        Eigen3::Eigen
)

set_target_properties(test_temporal_map_types PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME temporal_map_types COMMAND test_temporal_map_types)

add_executable(test_temporal_occupancy_map tests/sscrs/test_temporal_occupancy_map.cpp)

target_include_directories(test_temporal_occupancy_map
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
)

target_link_libraries(test_temporal_occupancy_map
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
        Eigen3::Eigen
)

set_target_properties(test_temporal_occupancy_map PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME temporal_occupancy_map COMMAND test_temporal_occupancy_map)

add_executable(test_lidar_odometry tests/sscrs/test_lidar_odometry.cpp)

target_include_directories(test_lidar_odometry
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
)

target_link_libraries(test_lidar_odometry
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
        Eigen3::Eigen
)

set_target_properties(test_lidar_odometry PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME lidar_odometry COMMAND test_lidar_odometry)

add_executable(test_pose_estimator_node tests/sscrs/test_pose_estimator_node.cpp)

target_include_directories(test_pose_estimator_node
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
)

target_link_libraries(test_pose_estimator_node
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
        Eigen3::Eigen
)

set_target_properties(test_pose_estimator_node PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME pose_estimator_node COMMAND test_pose_estimator_node)

add_executable(test_temporal_map_nodes tests/sscrs/test_temporal_map_nodes.cpp)

target_include_directories(test_temporal_map_nodes
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
)

target_link_libraries(test_temporal_map_nodes
    PRIVATE
        lidar_nodes
        lidar_core
        GTest::gtest_main
        Eigen3::Eigen
)

if(WITH_OPENCV)
    target_compile_definitions(test_temporal_map_nodes PRIVATE WITH_OPENCV)
    target_link_libraries(test_temporal_map_nodes PRIVATE ${OpenCV_LIBS})
endif()

set_target_properties(test_temporal_map_nodes PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_test(NAME temporal_map_nodes COMMAND test_temporal_map_nodes)

if(WITH_OPENCV)
    add_executable(test_camera_color_projector tests/sscrs/test_camera_color_projector.cpp)

    target_include_directories(test_camera_color_projector
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
    )

    target_compile_definitions(test_camera_color_projector PRIVATE WITH_OPENCV)

    target_link_libraries(test_camera_color_projector
        PRIVATE
            lidar_nodes
            lidar_core
            GTest::gtest_main
            ${OpenCV_LIBS}
    )

    set_target_properties(test_camera_color_projector PROPERTIES
        LINKER_LANGUAGE CXX
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS OFF
    )

    add_test(NAME camera_color_projector COMMAND test_camera_color_projector)

    add_executable(test_temporal_map_visualizer tests/sscrs/test_temporal_map_visualizer.cpp)

    target_include_directories(test_temporal_map_visualizer
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/output
            ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/mapping
    )

    target_compile_definitions(test_temporal_map_visualizer PRIVATE WITH_OPENCV)

    target_link_libraries(test_temporal_map_visualizer
        PRIVATE
            lidar_nodes
            lidar_core
            GTest::gtest_main
            ${OpenCV_LIBS}
    )

    set_target_properties(test_temporal_map_visualizer PROPERTIES
        LINKER_LANGUAGE CXX
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS OFF
    )

    add_test(NAME temporal_map_visualizer COMMAND test_temporal_map_visualizer)
endif()

# ------------------------------------------------------------------------------
# 7.2 SSC-RS 性能基准
# ------------------------------------------------------------------------------
add_executable(sscrs_benchmark
    tools/benchmark_sscrs.cpp
    src/nodes/infer/common/tensorrt.cpp
)

target_include_directories(sscrs_benchmark
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer
        ${CMAKE_CURRENT_SOURCE_DIR}/src/nodes/infer/sscrs
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        $ENV{TensorRT_Inc}
)

target_link_libraries(sscrs_benchmark
    PRIVATE
        lidar_sscrs
        -lcudart
        libnvinfer.so
)

set_target_properties(sscrs_benchmark PROPERTIES
    LINKER_LANGUAGE CXX
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

# ------------------------------------------------------------------------------
# 8. 输出构建摘要
# ------------------------------------------------------------------------------
message(STATUS "")
message(STATUS "=== lidar_detection_pipeline Configuration Summary ===")
message(STATUS "  Build type:           ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Standard:         ${CMAKE_CXX_STANDARD}")
message(STATUS "  CUDA Compiler:        ${CMAKE_CUDA_COMPILER}")
message(STATUS "  CUDA Architectures:   ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  ROS2 support:         ${WITH_ROS2}")
message(STATUS "  OpenCV support:       ${WITH_OPENCV}")
message(STATUS "  Tracking support:     ${WITH_TRACK}")
message(STATUS "  Planner support:      ${WITH_PLANNER}")
message(STATUS "  Install prefix:       ${CMAKE_INSTALL_PREFIX}")
message(STATUS "=====================================================")

if(WITH_OPENCV)
    add_executable(test_free_view tests/sscrs/test_free_view.cpp)
    target_include_directories(test_free_view PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(test_free_view PRIVATE WITH_OPENCV)
    target_link_libraries(test_free_view PRIVATE lidar_nodes lidar_core GTest::gtest_main ${OpenCV_LIBS})
    add_test(NAME free_view COMMAND test_free_view)
endif()
