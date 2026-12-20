cmake_minimum_required(VERSION 3.21)

project(nvConvert VERSION 1.0.0 LANGUAGES CXX)

set(NVCONVERT_VERSION_TAG "")
find_package(Git QUIET)
if (DEFINED ENV{GITHUB_REF_NAME})
    set(NVCONVERT_VERSION_TAG "$ENV{GITHUB_REF_NAME}")
elseif (GIT_FOUND)
    execute_process(
            COMMAND "${GIT_EXECUTABLE}" describe --tags --exact-match --match "v[0-9]*"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE NVCONVERT_VERSION_TAG
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
    )
endif ()
set(NVCONVERT_FILE_VERSION "${PROJECT_VERSION}")
if (NVCONVERT_VERSION_TAG MATCHES "^v[0-9]+(\\.[0-9]+)*$")
    string(SUBSTRING "${NVCONVERT_VERSION_TAG}" 1 -1 NVCONVERT_FILE_VERSION)
    set(NVCONVERT_VERSION "${NVCONVERT_FILE_VERSION}")
else ()
    string(TIMESTAMP NVCONVERT_BUILD_DATE "%Y%m%d" UTC)
    set(NVCONVERT_GIT_HASH "unknown")
    if (GIT_FOUND)
        execute_process(
                COMMAND "${GIT_EXECUTABLE}" rev-parse --short=7 HEAD
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                OUTPUT_VARIABLE NVCONVERT_GIT_HASH
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
        )
    endif ()
    set(NVCONVERT_VERSION "${NVCONVERT_BUILD_DATE}+${NVCONVERT_GIT_HASH}")
endif ()
string(REPLACE "." ";" NVCONVERT_VERSION_COMPONENTS "${NVCONVERT_FILE_VERSION}")
list(LENGTH NVCONVERT_VERSION_COMPONENTS NVCONVERT_VERSION_COMPONENT_COUNT)
if (NVCONVERT_VERSION_COMPONENT_COUNT GREATER 4)
    message(FATAL_ERROR "nvConvert version must have no more than four numeric components.")
endif ()
while (NVCONVERT_VERSION_COMPONENT_COUNT LESS 4)
    list(APPEND NVCONVERT_VERSION_COMPONENTS 0)
    math(EXPR NVCONVERT_VERSION_COMPONENT_COUNT "${NVCONVERT_VERSION_COMPONENT_COUNT} + 1")
endwhile ()
list(GET NVCONVERT_VERSION_COMPONENTS 0 NVCONVERT_VERSION_MAJOR)
list(GET NVCONVERT_VERSION_COMPONENTS 1 NVCONVERT_VERSION_MINOR)
list(GET NVCONVERT_VERSION_COMPONENTS 2 NVCONVERT_VERSION_PATCH)
list(GET NVCONVERT_VERSION_COMPONENTS 3 NVCONVERT_VERSION_BUILD)

if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR
            "nvConvert requires a 64-bit target; the NVIDIA Video Effects SDK supports x64 only.")
endif ()

if (WIN32)
    enable_language(RC)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
    configure_file(
            src/base/Version.rc.in
            "${CMAKE_CURRENT_BINARY_DIR}/generated/Version.rc"
            @ONLY
    )
endif ()

include(CTest)

option(
        NVCONVERT_ENABLE_NVIDIA_EFFECTS
        "Build VSR, VFG and TrueHDR support against the NVIDIA VFX SDK in VideoFX/"
        ${WIN32}
)
option(
        NVCONVERT_STAGE_NVIDIA_RUNTIME
        "Copy available local NVIDIA runtime files next to the executable"
        ON
)

find_package(FFMPEG REQUIRED)

add_executable(nvConvert
        src/EffectPipeline.cpp
        src/base/CommandLine.cpp
        src/main.cpp
        src/EffectProcessor.cpp
        src/VideoTranscoder.cpp
)

if (WIN32)
    target_sources(nvConvert PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated/Version.rc")
endif ()
target_compile_features(nvConvert PRIVATE cxx_std_17)
target_compile_definitions(nvConvert PRIVATE NVCONVERT_VERSION="${NVCONVERT_VERSION}")
target_include_directories(nvConvert PRIVATE ${FFMPEG_INCLUDE_DIRS})
target_link_directories(nvConvert PRIVATE ${FFMPEG_LIBRARY_DIRS})
target_link_libraries(nvConvert PRIVATE ${FFMPEG_LIBRARIES})

if (BUILD_TESTING)
    add_executable(nvConvertCliTests
            src/EffectPipeline.cpp
            src/EffectProcessor.cpp
            tests/base/CommandLineTests.cpp
            src/base/CommandLine.cpp
    )
    target_compile_features(nvConvertCliTests PRIVATE cxx_std_17)
    target_include_directories(nvConvertCliTests PRIVATE src ${FFMPEG_INCLUDE_DIRS})
    target_link_libraries(nvConvertCliTests PRIVATE ${FFMPEG_LIBRARIES})
    add_test(NAME command-line COMMAND nvConvertCliTests)
endif ()

if (NVCONVERT_ENABLE_NVIDIA_EFFECTS)
    if (NOT WIN32)
        message(FATAL_ERROR "The NVIDIA VFX SDK integration is currently configured for Windows.")
    endif ()

    find_package(CUDAToolkit 12.8 REQUIRED)

    set(NVCONVERT_CUDA_PTX "${CMAKE_CURRENT_BINARY_DIR}/generated/CudaImageConversion.ptx")
    set(NVCONVERT_CUDA_PTX_HEADER
            "${CMAKE_CURRENT_BINARY_DIR}/generated/CudaImageConversionPtx.h")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_custom_command(
            OUTPUT "${NVCONVERT_CUDA_PTX}"
            COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --ptx
            --gpu-architecture=compute_70
            --std=c++17
            "${CMAKE_CURRENT_SOURCE_DIR}/src/base/CudaImageConversion.cu"
            -o "${NVCONVERT_CUDA_PTX}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/base/CudaImageConversion.cu"
            VERBATIM
    )
    add_custom_command(
            OUTPUT "${NVCONVERT_CUDA_PTX_HEADER}"
            COMMAND "${CMAKE_COMMAND}"
            "-DPTX_INPUT=${NVCONVERT_CUDA_PTX}"
            "-DHEADER_OUTPUT=${NVCONVERT_CUDA_PTX_HEADER}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedPtx.cmake"
            DEPENDS "${NVCONVERT_CUDA_PTX}"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedPtx.cmake"
            VERBATIM
    )

    set(VFXSDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/VideoFX" CACHE PATH
            "Root directory of the NVIDIA Video Effects SDK installation")
    set(NVCONVERT_VFX_ROOT "${VFXSDK_ROOT}")
    set(NVCONVERT_VFX_INCLUDE "${VFXSDK_ROOT}/nvvfx/include")
    set(NVCONVERT_VFX_BIN "${VFXSDK_ROOT}/bin")
    set(NVCONVERT_FEATURES_ROOT "${VFXSDK_ROOT}/features")
    set(NVCONVERT_VSR_ROOT "${NVCONVERT_FEATURES_ROOT}/nvvfxvideosuperres")
    set(NVCONVERT_VFG_ROOT "${NVCONVERT_FEATURES_ROOT}/nvvfxvideoframegeneration")
    set(NVCONVERT_HDR_ROOT "${NVCONVERT_FEATURES_ROOT}/nvvfxtruehdr")

    foreach (required_path
            "${NVCONVERT_VFX_INCLUDE}/nvVideoEffects.h"
            "${NVCONVERT_VFX_INCLUDE}/nvCVImage.h"
            "${NVCONVERT_VFX_ROOT}/nvvfx/src/nvVideoEffectsProxy.cpp"
            "${NVCONVERT_VFX_ROOT}/nvvfx/src/nvCVImageProxy.cpp"
            "${NVCONVERT_VSR_ROOT}/include/nvVFXVideoSuperRes.h"
            "${NVCONVERT_VFG_ROOT}/include/nvVFXVideoFrameGeneration.h"
            "${NVCONVERT_HDR_ROOT}/include/nvVFXTrueHDR.h")
        if (NOT EXISTS "${required_path}")
            message(FATAL_ERROR "Required NVIDIA VFX SDK file is missing: ${required_path}")
        endif ()
    endforeach ()

    add_library(nvidia_vfx_proxy STATIC
            "${NVCONVERT_VFX_ROOT}/nvvfx/src/nvVideoEffectsProxy.cpp"
            "${NVCONVERT_VFX_ROOT}/nvvfx/src/nvCVImageProxy.cpp"
    )
    target_include_directories(nvidia_vfx_proxy PUBLIC
            "${NVCONVERT_VFX_INCLUDE}"
    )
    target_include_directories(nvConvert PRIVATE
            "${NVCONVERT_VFX_INCLUDE}"
            "${NVCONVERT_VSR_ROOT}/include"
            "${NVCONVERT_VFG_ROOT}/include"
            "${NVCONVERT_HDR_ROOT}/include"
    )
    target_sources(nvConvert PRIVATE
            src/base/CudaImageConversion.cpp
            src/NvidiaVideoEffects.cpp
            "${NVCONVERT_CUDA_PTX_HEADER}"
    )
    target_include_directories(nvConvert PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(nvConvert PRIVATE NVCONVERT_ENABLE_NVIDIA_EFFECTS)
    target_link_libraries(nvConvert PRIVATE nvidia_vfx_proxy CUDA::toolkit)

    # These are local development runtime files. The CI artifact deliberately
    # stages only the executable and FFmpeg DLLs because NVIDIA runtime files
    # are governed by NVIDIA's separate licenses.
    if (NVCONVERT_STAGE_NVIDIA_RUNTIME)
        file(GLOB nvidia_runtime_dlls CONFIGURE_DEPENDS
                "${NVCONVERT_VFX_BIN}/*.dll"
                "${NVCONVERT_VSR_ROOT}/bin/*.dll"
                "${NVCONVERT_VFG_ROOT}/bin/*.dll"
                "${NVCONVERT_HDR_ROOT}/bin/*.dll"
        )
        foreach (runtime_dll IN LISTS nvidia_runtime_dlls)
            add_custom_command(TARGET nvConvert POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${runtime_dll}" "$<TARGET_FILE_DIR:nvConvert>"
                    VERBATIM
            )
        endforeach ()
        if (EXISTS "${NVCONVERT_VFX_BIN}/models")
            add_custom_command(TARGET nvConvert POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${NVCONVERT_VFX_BIN}/models" "$<TARGET_FILE_DIR:nvConvert>/models"
                    VERBATIM
            )
        endif ()
    endif ()
endif ()