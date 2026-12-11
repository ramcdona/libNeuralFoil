cmake_minimum_required( VERSION 3.23 )

set( CMAKE_CXX_STANDARD 17 )

add_executable( test
        test.cpp
        test_helpers.cpp
        test_cst.cpp
        test_neuralfoil.cpp
        test_matsolve.cpp
        test_threads.cpp
        test_helpers.h
        test_cst.h
        test_neuralfoil.h
        test_matsolve.h
        test_threads.h
        neuralfoil_public.h
)

find_package( Threads REQUIRED )

target_link_libraries( test PUBLIC
        neuralfoil
        Threads::Threads
)

get_target_property( neuralfoil_RESOURCE_DIR neuralfoil RESOURCE_DIR )

ADD_CUSTOM_COMMAND ( TARGET test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${neuralfoil_RESOURCE_DIR}/
        ${CMAKE_CURRENT_BINARY_DIR}
)
