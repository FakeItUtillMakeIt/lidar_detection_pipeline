add_library(lidar_core SHARED
    node.cpp node_factory.cpp pipeline_manager.cpp async_pipeline.cpp
    ${PROJECT_SOURCE_DIR}/3rd_party/log_mgr/log_mgr.cpp)
target_include_directories(lidar_core PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR})
target_link_libraries(lidar_core PUBLIC nlohmann_json::nlohmann_json Eigen3::Eigen spdlog::spdlog)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(lidar_core PRIVATE "LINKER:--no-undefined")
endif()
