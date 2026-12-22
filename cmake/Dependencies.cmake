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
find_package(Eigen3 REQUIRED)

if(WITH_OPENCV)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
endif()

if(WITH_DETECTION OR WITH_OCCUPANCY OR WITH_FREE_VIEW)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
endif()

if(WITH_DETECTION OR WITH_OCCUPANCY OR WITH_DEPTH_TRT)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ENV TensorRT_Inc REQUIRED)
    find_library(TENSORRT_LIBRARY nvinfer HINTS ENV TensorRT_Lib REQUIRED)
    find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin HINTS ENV TensorRT_Lib REQUIRED)
    add_library(lidar_tensorrt INTERFACE)
    target_include_directories(lidar_tensorrt INTERFACE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(lidar_tensorrt INTERFACE CUDA::cudart
        ${TENSORRT_LIBRARY} ${TENSORRT_PLUGIN_LIBRARY})
endif()
