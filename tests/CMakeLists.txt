if(USE_VCPKG)
    find_package(GTest CONFIG REQUIRED)
else()
    find_package(GTest CONFIG QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()
endif()

# Keep executables beside the loader DLL and preserve existing run commands.
if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endif()

add_test(NAME vcpkg_bootstrap_config
    COMMAND ${CMAKE_COMMAND}
        "-DTEXTURE_LOADER_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/VcpkgBootstrapTests.cmake"
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")

add_executable(texture_loader_tests
    main.cpp
    TextureInfoTests.cpp
    DemandTextureLoaderTests.cpp
    HardwareAbortTests.cpp
    HipSharedArrayTests.cpp
    LoaderClassTests.cpp
    LoaderContractTests.cpp
    LoaderHeaderAlone.cpp
    TextureUploadTests.cpp
    TextureLevelsTests.cpp
    ThreadPoolTests.cpp
    TicketTests.cpp
    TicketTestUtils.cpp
    SharedContractDeviceTests.cpp
    DeviceContextBlockDeviceTests.cpp
    RegistrationErrorTests.cpp
    TextureSamplingHarness.cpp
    TextureSamplingTests.cpp
    ImageSourceAdapterTests.cpp
    VmmDeviceTextureInfoTests.cpp
    VmmPageSystemTests.cpp
    VmmWhiteBlackTileTests.cpp
    VmmStatisticsTests.cpp
    VmmEvictionTests.cpp
    VmmCascadeTests.cpp
    VmmTextureTests.cpp
    VmmRequestTests.cpp
    VmmPreloadTests.cpp
    VmmPageRunTests.cpp
    VmmLifecycleTests.cpp
    VmmPassFailureTests.cpp
    VmmBlockTests.cpp
    VmmSamplerTests.cpp
    VmmSharedImageTests.cpp
)

target_include_directories(texture_loader_tests
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
        ${STB_INCLUDE_DIR}
)

target_link_libraries(texture_loader_tests
    PRIVATE
        hip_demand_texture
        GTest::gtest
        GTest::gtest_main
)

target_compile_definitions(texture_loader_tests PRIVATE __HIP_PLATFORM_AMD__ HIP_DEMAND_TEST_HOOKS)

# The sampler tests launch device code from a code object beside the test executable, as the examples do.
hip_add_executable(
    TARGET vmm_sampler_test_kernel
    SOURCES VmmSamplerTestKernels.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/VmmSamplerTestTypes.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmTextureSampling.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/SrgbDecoding.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContext.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContextBlock.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmDeviceContext.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/LinearMipFootprint.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/CubicFilter.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampling.h
)
add_dependencies(texture_loader_tests vmm_sampler_test_kernel)
add_custom_command(TARGET texture_loader_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_PROPERTY:vmm_sampler_test_kernel,HIP_CODE_OBJECT>
        $<TARGET_FILE_DIR:texture_loader_tests>/vmm_sampler_test_kernel.co
    COMMENT "Copying the sampler test kernel code object"
    VERBATIM
)

if(USE_OIIO)
    target_compile_definitions(texture_loader_tests PRIVATE USE_OIIO)
    target_sources(texture_loader_tests PRIVATE OIIOReaderTests.cpp)
    target_link_libraries(texture_loader_tests PRIVATE OpenImageIO::OpenImageIO)
endif()

include(GoogleTest)
hip_add_executable(
    TARGET shared_contract_kernel
    SOURCES shared_contract_kernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
)
add_custom_command(OUTPUT "${shared_contract_kernel_CODE_OBJECT}" APPEND
    DEPENDS ContractDeviceTestData.h
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/Contracts.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContext.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContextBlock.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampler.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampling.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/CubicFilter.h"
            "${PROJECT_SOURCE_DIR}/include/ShaderUtil/TextureUtil.h")
add_dependencies(texture_loader_tests shared_contract_kernel)
target_compile_definitions(texture_loader_tests PRIVATE
    CONTRACT_KERNEL_PATH="${shared_contract_kernel_CODE_OBJECT}")

# The layout asserts of DeviceContextBlock and of the two typed contexts, for each target. Its kernels take the
# typed context out of a block for the device tests.
hip_add_executable(
    TARGET device_context_block_kernel
    SOURCES DeviceContextBlockTestKernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17
    INCLUDES ${PROJECT_SOURCE_DIR}/include
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/DeviceContextBlockTestData.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContextBlock.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContext.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampler.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmDeviceContext.h
)
add_dependencies(texture_loader_tests device_context_block_kernel)
target_compile_definitions(texture_loader_tests PRIVATE
    DEVICE_CONTEXT_BLOCK_KERNEL_PATH="${device_context_block_kernel_CODE_OBJECT}")

# The kernel of the contract tests of the one loader class: one lookup through the sampler of the backend that
# filled the block of the launch.
hip_add_executable(
    TARGET loader_contract_kernel
    SOURCES LoaderContractTestKernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/LoaderContractTestData.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContextBlock.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContext.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampler.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampling.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/CubicFilter.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/LinearMipFootprint.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/SrgbDecoding.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmDeviceContext.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmDeviceUtils.h
            ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmTextureSampling.h
            ${PROJECT_SOURCE_DIR}/include/ShaderUtil/TextureUtil.h
)
add_dependencies(texture_loader_tests loader_contract_kernel)
target_compile_definitions(texture_loader_tests PRIVATE
    LOADER_CONTRACT_KERNEL_PATH="${loader_contract_kernel_CODE_OBJECT}")

hip_add_executable(
    TARGET texture_sampling_kernel
    SOURCES TextureSamplingTestKernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
)
add_custom_command(OUTPUT "${texture_sampling_kernel_CODE_OBJECT}" APPEND
    DEPENDS TextureSamplingTestData.h
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContext.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContextBlock.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampler.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampling.h"
            "${PROJECT_SOURCE_DIR}/include/DemandLoading/CubicFilter.h"
            "${PROJECT_SOURCE_DIR}/include/ShaderUtil/TextureUtil.h")
target_compile_definitions(texture_loader_tests PRIVATE
    SAMPLING_KERNEL_PATH="${texture_sampling_kernel_CODE_OBJECT}")
add_custom_target(texture_sampling_test_module
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:texture_loader_tests>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${texture_sampling_kernel_CODE_OBJECT}" "$<TARGET_FILE_DIR:texture_loader_tests>"
    DEPENDS texture_sampling_kernel
    VERBATIM)
add_dependencies(texture_loader_tests texture_sampling_test_module)
gtest_discover_tests(texture_loader_tests WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")

# Contract state and ABI tests run without initializing a GPU.
add_executable(shared_contract_tests
    SharedContractTests.cpp
    SharedContractAbiTests.cpp
    DeviceContextBlockTests.cpp
    DeviceContextBlockHeaderAlone.cpp
)
target_include_directories(shared_contract_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(shared_contract_tests PRIVATE __HIP_PLATFORM_AMD__
    CONTRACT_LOADER_PATH="$<TARGET_FILE:hip_demand_texture>")
target_link_libraries(shared_contract_tests PRIVATE hip_demand_texture GTest::gtest_main ${CMAKE_DL_LIBS})
gtest_discover_tests(shared_contract_tests WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")

# Native image decode regressions do not initialize a GPU. This separate
# target can also be built and run with address/undefined sanitizers.
add_executable(image_data_tests ImageDataTests.cpp SamplingTestUtilsTests.cpp)
target_include_directories(image_data_tests PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(image_data_tests PRIVATE hip::host GTest::gtest_main)
target_compile_definitions(image_data_tests PRIVATE __HIP_PLATFORM_AMD__)
if(WIN32)
    add_dependencies(image_data_tests hip_runtime_dlls)
endif()
gtest_discover_tests(image_data_tests WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")

# Times the HIP virtual memory calls behind the VMM loader's page system. A measurement, not a registered test.
add_executable(vmm_mapping_cost VmmMappingCostBenchmark.cpp)
target_include_directories(vmm_mapping_cost PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(vmm_mapping_cost PRIVATE hip_demand_texture)
target_compile_definitions(vmm_mapping_cost PRIVATE __HIP_PLATFORM_AMD__)

install(TARGETS texture_loader_tests image_data_tests RUNTIME DESTINATION bin COMPONENT tests)
install(FILES "${texture_sampling_kernel_CODE_OBJECT}" "${shared_contract_kernel_CODE_OBJECT}"
        "${device_context_block_kernel_CODE_OBJECT}" "${loader_contract_kernel_CODE_OBJECT}"
    DESTINATION bin COMPONENT tests)

message(STATUS "Building unit tests")
