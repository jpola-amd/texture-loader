if(NOT EXISTS "${STB_INCLUDE_DIR}/stb_image_write.h")
    message(FATAL_ERROR "STB_INCLUDE_DIR must contain stb_image_write.h for examples")
endif()

# Keep executables beside the loader DLL and preserve existing run commands.
if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endif()

# The device headers that the kernels of the examples with hardware textures include. A kernel is
# compiled again when one of them changes.
set(HARDWARE_DEVICE_DEPS
    ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContextBlock.h
    ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContext.h
    ${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampler.h
    ${PROJECT_SOURCE_DIR}/include/DemandLoading/TextureSampling.h
    ${PROJECT_SOURCE_DIR}/include/DemandLoading/CubicFilter.h
    ${PROJECT_SOURCE_DIR}/include/DemandLoading/LinearMipFootprint.h
    ${PROJECT_SOURCE_DIR}/include/ShaderUtil/TextureUtil.h
)

# Compile HIP kernels to code objects.
hip_add_executable(
    TARGET render_kernel
    SOURCES simple_render_kernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
    DEPENDS ${HARDWARE_DEVICE_DEPS}
)

hip_add_executable(
    TARGET tiled_render_kernel
    SOURCES tiled_render_kernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
    DEPENDS ${HARDWARE_DEVICE_DEPS}
)

hip_add_executable(
    TARGET mega_texture_kernel
    SOURCES mega_texture_kernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
    DEPENDS ${HARDWARE_DEVICE_DEPS}
)

hip_add_executable(
    TARGET atlas_render_kernel
    SOURCES atlas_render_kernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
    DEPENDS ${HARDWARE_DEVICE_DEPS}
)

hip_add_executable(
    TARGET path_tracing_kernel
    SOURCES path_tracing_kernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
    DEPENDS ${HARDWARE_DEVICE_DEPS}
)

# Example applications (host code only).
add_executable(texture_loader_example simple_render.cpp)
add_executable(tiled_render_example tiled_render.cpp)
add_executable(mega_texture_example mega_texture_render.cpp)
add_executable(atlas_render_example atlas_render.cpp)
add_executable(path_tracing_example path_tracing.cpp)

target_include_directories(texture_loader_example
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${STB_INCLUDE_DIR}
)

target_include_directories(tiled_render_example
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${STB_INCLUDE_DIR}
)

target_include_directories(mega_texture_example
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${STB_INCLUDE_DIR}
)

target_include_directories(atlas_render_example
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${STB_INCLUDE_DIR}
)

target_include_directories(path_tracing_example
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${STB_INCLUDE_DIR}
)

target_link_libraries(texture_loader_example PRIVATE hip_demand_texture)
target_compile_definitions(texture_loader_example PRIVATE __HIP_PLATFORM_AMD__)

target_link_libraries(tiled_render_example PRIVATE hip_demand_texture)
target_compile_definitions(tiled_render_example PRIVATE __HIP_PLATFORM_AMD__)

target_link_libraries(mega_texture_example PRIVATE hip_demand_texture)
target_compile_definitions(mega_texture_example PRIVATE __HIP_PLATFORM_AMD__)

target_link_libraries(atlas_render_example PRIVATE hip_demand_texture)
target_compile_definitions(atlas_render_example PRIVATE __HIP_PLATFORM_AMD__)

target_link_libraries(path_tracing_example PRIVATE hip_demand_texture)
target_compile_definitions(path_tracing_example PRIVATE __HIP_PLATFORM_AMD__)

# Copy kernel code objects to the executable directory.
add_custom_command(TARGET texture_loader_example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_PROPERTY:render_kernel,HIP_CODE_OBJECT>
        $<TARGET_FILE_DIR:texture_loader_example>/render_kernel.co
    COMMENT "Copying HIP kernel code object"
)

add_custom_command(TARGET tiled_render_example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_PROPERTY:tiled_render_kernel,HIP_CODE_OBJECT>
        $<TARGET_FILE_DIR:tiled_render_example>/tiled_render_kernel.co
    COMMENT "Copying HIP kernel code object"
)

add_custom_command(TARGET mega_texture_example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_PROPERTY:mega_texture_kernel,HIP_CODE_OBJECT>
        $<TARGET_FILE_DIR:mega_texture_example>/mega_texture_kernel.co
    COMMENT "Copying HIP kernel code object"
)

add_custom_command(TARGET atlas_render_example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_PROPERTY:atlas_render_kernel,HIP_CODE_OBJECT>
        $<TARGET_FILE_DIR:atlas_render_example>/atlas_render_kernel.co
    COMMENT "Copying HIP kernel code object"
)

add_custom_command(TARGET path_tracing_example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_PROPERTY:path_tracing_kernel,HIP_CODE_OBJECT>
        $<TARGET_FILE_DIR:path_tracing_example>/path_tracing_kernel.co
    COMMENT "Copying HIP kernel code object"
)

add_dependencies(texture_loader_example render_kernel)
add_dependencies(tiled_render_example tiled_render_kernel)
add_dependencies(mega_texture_example mega_texture_kernel)
add_dependencies(atlas_render_example atlas_render_kernel)
add_dependencies(path_tracing_example path_tracing_kernel)

# Benchmark suite.
hip_add_executable(
    TARGET benchmark_kernel
    SOURCES benchmark_kernel.hip
    ARCHITECTURES ${HIP_ARCHITECTURES}
    OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
    INCLUDES ${PROJECT_SOURCE_DIR}/include
    DEPENDS ${HARDWARE_DEVICE_DEPS}
)

add_executable(benchmark_suite benchmark_suite.cpp)
target_include_directories(benchmark_suite PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(benchmark_suite PRIVATE hip_demand_texture hip::host)
target_compile_definitions(benchmark_suite PRIVATE __HIP_PLATFORM_AMD__)

add_custom_command(TARGET benchmark_suite POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_PROPERTY:benchmark_kernel,HIP_CODE_OBJECT>
        $<TARGET_FILE_DIR:benchmark_suite>/benchmark_kernel.co
    COMMENT "Copying HIP kernel code object"
)

add_dependencies(benchmark_suite benchmark_kernel)

install(TARGETS
    texture_loader_example
    tiled_render_example
    mega_texture_example
    atlas_render_example
    path_tracing_example
    benchmark_suite
    RUNTIME DESTINATION bin
)

install(FILES
    $<TARGET_PROPERTY:render_kernel,HIP_CODE_OBJECT>
    DESTINATION bin
    RENAME render_kernel.co
)

install(FILES
    $<TARGET_PROPERTY:tiled_render_kernel,HIP_CODE_OBJECT>
    DESTINATION bin
    RENAME tiled_render_kernel.co
)

install(FILES
    $<TARGET_PROPERTY:mega_texture_kernel,HIP_CODE_OBJECT>
    DESTINATION bin
    RENAME mega_texture_kernel.co
)

install(FILES
    $<TARGET_PROPERTY:atlas_render_kernel,HIP_CODE_OBJECT>
    DESTINATION bin
    RENAME atlas_render_kernel.co
)

install(FILES
    $<TARGET_PROPERTY:path_tracing_kernel,HIP_CODE_OBJECT>
    DESTINATION bin
    RENAME path_tracing_kernel.co
)

install(FILES
    $<TARGET_PROPERTY:benchmark_kernel,HIP_CODE_OBJECT>
    DESTINATION bin
    RENAME benchmark_kernel.co
)

# Examples that are not built. Their sources stay in this folder. They use the loader class of
# before the one class, so they do not compile now.
#
# streaming_scene_example (streaming_scene.cpp, streaming_scene_kernel.hip) waits for
# DemandTextureLoader::updateEvictionPriority(). The example sets the eviction priority of each
# tile in each frame, with that function and with the descriptor field evictionPriority. The one
# loader class has neither: the functions that Arnold does not call are unified later. No image
# source can give a priority. The example moves to the one class when that function is unified.
set(BUILD_STREAMING_SCENE_EXAMPLE OFF)
if(BUILD_STREAMING_SCENE_EXAMPLE)
    hip_add_executable(
        TARGET streaming_scene_kernel
        SOURCES streaming_scene_kernel.hip
        ARCHITECTURES ${HIP_ARCHITECTURES}
        OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
        INCLUDES ${PROJECT_SOURCE_DIR}/include
        DEPENDS ${HARDWARE_DEVICE_DEPS}
    )
    add_executable(streaming_scene_example streaming_scene.cpp)
    target_include_directories(streaming_scene_example
        PRIVATE
            ${PROJECT_SOURCE_DIR}/include
            ${STB_INCLUDE_DIR}
    )
    target_link_libraries(streaming_scene_example PRIVATE hip_demand_texture)
    target_compile_definitions(streaming_scene_example PRIVATE __HIP_PLATFORM_AMD__)
    add_custom_command(TARGET streaming_scene_example POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_PROPERTY:streaming_scene_kernel,HIP_CODE_OBJECT>
            $<TARGET_FILE_DIR:streaming_scene_example>/streaming_scene_kernel.co
        COMMENT "Copying HIP kernel code object"
    )
    add_dependencies(streaming_scene_example streaming_scene_kernel)
    install(TARGETS streaming_scene_example RUNTIME DESTINATION bin)
    install(FILES
        $<TARGET_PROPERTY:streaming_scene_kernel,HIP_CODE_OBJECT>
        DESTINATION bin
        RENAME streaming_scene_kernel.co
    )
endif()

# async_vs_sync_example (async_vs_sync.cpp) waits for no function. It compared the two request
# passes of the loader class of before: processRequests() and processRequestsAsync(). The one
# loader class has one request pass, processRequests(), which returns a ticket. With one pass the
# two scenarios of the example are the same code, so the example shows nothing that
# texture_loader_example does not show. It uses the kernel of texture_loader_example.
set(BUILD_ASYNC_VS_SYNC_EXAMPLE OFF)
if(BUILD_ASYNC_VS_SYNC_EXAMPLE)
    add_executable(async_vs_sync_example async_vs_sync.cpp)
    target_include_directories(async_vs_sync_example
        PRIVATE
            ${PROJECT_SOURCE_DIR}/include
            ${STB_INCLUDE_DIR}
    )
    target_link_libraries(async_vs_sync_example PRIVATE hip_demand_texture)
    target_compile_definitions(async_vs_sync_example PRIVATE __HIP_PLATFORM_AMD__)
    add_custom_command(TARGET async_vs_sync_example POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_PROPERTY:render_kernel,HIP_CODE_OBJECT>
            $<TARGET_FILE_DIR:async_vs_sync_example>/render_kernel.co
        COMMENT "Copying HIP kernel code object"
    )
    add_dependencies(async_vs_sync_example render_kernel)
    install(TARGETS async_vs_sync_example RUNTIME DESTINATION bin)
endif()

if(USE_OIIO)

    # The device headers that the kernels of the examples with the VMM backend include. A kernel is
    # compiled again when one of them changes.
    set(VMM_DEVICE_DEPS
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContext.h
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/DeviceContextBlock.h
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmDeviceContext.h
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmDeviceUtils.h
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/VmmTextureSampling.h
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/SrgbDecoding.h
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/CubicFilter.h
        ${PROJECT_SOURCE_DIR}/include/DemandLoading/LinearMipFootprint.h
    )

    hip_add_executable(
        TARGET vmm_loader_vram_usage_kernel
        SOURCES vmm_loader_vram_usage.hip
        ARCHITECTURES ${HIP_ARCHITECTURES}
        OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
        INCLUDES ${PROJECT_SOURCE_DIR}/include
        DEPENDS ${VMM_DEVICE_DEPS}
    )

    hip_add_executable(
        TARGET vmm_loader_sampler_benchmark_kernel
        SOURCES vmm_loader_sampler_benchmark.hip
        ARCHITECTURES ${HIP_ARCHITECTURES}
        OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
        INCLUDES ${PROJECT_SOURCE_DIR}/include
        DEPENDS ${VMM_DEVICE_DEPS}
    )

    add_executable(vmm_loader_vram_usage vmm_loader_vram_usage.cpp)
    add_executable(vmm_loader_sampler_benchmark vmm_loader_sampler_benchmark.cpp)

    target_include_directories(vmm_loader_vram_usage PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${STB_INCLUDE_DIR}
    )
    target_include_directories(vmm_loader_sampler_benchmark PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${STB_INCLUDE_DIR}
    )

    target_link_libraries(vmm_loader_vram_usage PRIVATE hip_demand_texture)
    target_link_libraries(vmm_loader_sampler_benchmark PRIVATE hip_demand_texture)
    target_compile_definitions(vmm_loader_vram_usage PRIVATE
        __HIP_PLATFORM_AMD__
        TEST_IMAGES_DIR="${PROJECT_SOURCE_DIR}/test_images"
    )
    target_compile_definitions(vmm_loader_sampler_benchmark PRIVATE
        __HIP_PLATFORM_AMD__
        TEST_IMAGES_DIR="${PROJECT_SOURCE_DIR}/test_images"
    )

    include(Mempulse)
    target_link_libraries(vmm_loader_vram_usage PRIVATE Mempulse::Mempulse)
    mempulse_copy_runtime(vmm_loader_vram_usage)

    add_custom_command(TARGET vmm_loader_vram_usage_kernel POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_PROPERTY:vmm_loader_vram_usage_kernel,HIP_CODE_OBJECT>
            $<TARGET_FILE_DIR:vmm_loader_vram_usage>/vmm_loader_vram_usage_kernel.co
        COMMENT "Copying VMM VRAM usage HIP kernel code object"
        VERBATIM
    )
    add_custom_command(TARGET vmm_loader_sampler_benchmark_kernel POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_PROPERTY:vmm_loader_sampler_benchmark_kernel,HIP_CODE_OBJECT>
            $<TARGET_FILE_DIR:vmm_loader_sampler_benchmark>/vmm_loader_sampler_benchmark_kernel.co
        COMMENT "Copying VMM sampler benchmark HIP kernel code object"
        VERBATIM
    )
    add_dependencies(vmm_loader_vram_usage vmm_loader_vram_usage_kernel)
    add_dependencies(vmm_loader_sampler_benchmark vmm_loader_sampler_benchmark_kernel)

    install(TARGETS vmm_loader_vram_usage vmm_loader_sampler_benchmark RUNTIME DESTINATION bin)
    install(FILES
        $<TARGET_PROPERTY:vmm_loader_vram_usage_kernel,HIP_CODE_OBJECT>
        DESTINATION bin
        RENAME vmm_loader_vram_usage_kernel.co
    )
    install(FILES
        $<TARGET_PROPERTY:vmm_loader_sampler_benchmark_kernel,HIP_CODE_OBJECT>
        DESTINATION bin
        RENAME vmm_loader_sampler_benchmark_kernel.co
    )

    # An example that is not built. Its sources stay in this folder. It uses the VMM interface of
    # before the one class, so it does not compile now.
    #
    # vmm_loader_udim (vmm_loader_udim.cpp, vmm_loader_udim.hip) waits for
    # DemandTextureLoader::createUdimTexture(). The example registers a UDIM grid of images as one
    # texture with that function, and its kernel samples the grid with vmm::tex2DGradUdim(). The one
    # loader class has no function that registers a UDIM grid: the functions that Arnold does not
    # call are unified later. No image source can give a grid of images under one texture id. The
    # example moves to the one class when that function is unified.
    set(BUILD_VMM_LOADER_UDIM_EXAMPLE OFF)
    if(BUILD_VMM_LOADER_UDIM_EXAMPLE)
        hip_add_executable(
            TARGET vmm_loader_udim_kernel
            SOURCES vmm_loader_udim.hip
            ARCHITECTURES ${HIP_ARCHITECTURES}
            OPTIONS -O3 --std=c++17 -DHIP_ENABLE_WARP_SYNC_BUILTINS
            INCLUDES ${PROJECT_SOURCE_DIR}/include
            DEPENDS ${VMM_DEVICE_DEPS}
        )
        add_executable(vmm_loader_udim vmm_loader_udim.cpp)
        target_include_directories(vmm_loader_udim PRIVATE
            ${PROJECT_SOURCE_DIR}/include
            ${STB_INCLUDE_DIR}
        )
        target_link_libraries(vmm_loader_udim PRIVATE hip_demand_texture)
        target_compile_definitions(vmm_loader_udim PRIVATE
            __HIP_PLATFORM_AMD__
            TEST_IMAGES_DIR="${PROJECT_SOURCE_DIR}/test_images"
        )
        add_custom_command(TARGET vmm_loader_udim_kernel POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_PROPERTY:vmm_loader_udim_kernel,HIP_CODE_OBJECT>
                $<TARGET_FILE_DIR:vmm_loader_udim>/vmm_loader_udim_kernel.co
            COMMENT "Copying VMM UDIM HIP kernel code object"
            VERBATIM
        )
        add_dependencies(vmm_loader_udim vmm_loader_udim_kernel)
        install(TARGETS vmm_loader_udim RUNTIME DESTINATION bin)
        install(FILES
            $<TARGET_PROPERTY:vmm_loader_udim_kernel,HIP_CODE_OBJECT>
            DESTINATION bin
            RENAME vmm_loader_udim_kernel.co
        )
    endif()

    add_executable(oiio_formats_example oiio_formats.cpp)
    target_include_directories(oiio_formats_example PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_link_libraries(oiio_formats_example PRIVATE hip_demand_texture)
    target_compile_definitions(oiio_formats_example PRIVATE __HIP_PLATFORM_AMD__ USE_OIIO)
    install(TARGETS oiio_formats_example RUNTIME DESTINATION bin)
    message(STATUS "Building OpenImageIO format example")

    # Only a build with OpenImageIO has an image source for a file. With this definition, these
    # examples read the PNG files that an earlier run wrote through hip_demand::createImageSource()
    # (examples::openExistingImage() of example_utils.h). Without it they make their pixels again.
    foreach(example IN ITEMS texture_loader_example tiled_render_example mega_texture_example
                             atlas_render_example path_tracing_example)
        target_compile_definitions(${example} PRIVATE USE_OIIO)
    endforeach()
endif()
