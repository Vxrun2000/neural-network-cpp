add_executable(readimage main.cpp)
target_link_libraries(readimage PRIVATE eigen)
target_compile_features(readimage PRIVATE cxx_std_20)