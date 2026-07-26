cmake_minimum_required(VERSION 3.16)
project(autograd VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(autograd STATIC
    src/memory.cpp
    src/autograd.cpp
    src/tensor.cpp
    src/ops.cpp
    src/linalg.cpp
    src/activations.cpp
    src/losses.cpp
    src/nn.cpp
    src/optim.cpp
)

target_include_directories(autograd PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(autograd PRIVATE -Wall -Wextra -Wpedantic)

add_executable(train_mnist examples/train_mnist.cpp)
target_link_libraries(train_mnist PRIVATE autograd)

enable_testing()
set(TEST_NAMES
    test_memory
    test_tensor
    test_ops
    test_linalg
    test_activations_losses
    test_optim_nn
)

foreach(test_name ${TEST_NAMES})
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE autograd)
    target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
