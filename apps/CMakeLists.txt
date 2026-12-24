add_executable(lidar_app lidar_app/main.cpp)
target_link_libraries(lidar_app PRIVATE lidar_nodes)

if(WITH_PLANNER AND SQLite3_FOUND)
    add_executable(navigation_sim navigation_sim/main.cpp)
    target_link_libraries(navigation_sim PRIVATE lidar_nodes)
endif()
