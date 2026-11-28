cmake_minimum_required(VERSION 3.16)
project(tcp_edge_icp_registrar LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(verify_cpp_tcp2 verify_cpp_tcp2.cpp)
target_include_directories(verify_cpp_tcp2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(verify_cpp_tcp2 PRIVATE ${OpenCV_LIBS})
