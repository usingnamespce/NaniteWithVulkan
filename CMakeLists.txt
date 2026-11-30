cmake_minimum_required(VERSION 3.20)
project(NaniteWithVulkan LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Organize projects cleanly in Visual Studio
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# -----------------------------------------------------------------------------
# Dependencies (Vulkan SDK 1.3+ with bundled GLFW & GLM, matching VulkanStudy)
# -----------------------------------------------------------------------------
find_package(Vulkan REQUIRED)

set(VULKAN_SDK_ROOT "$ENV{VULKAN_SDK}")
if(NOT VULKAN_SDK_ROOT)
    get_filename_component(VULKAN_SDK_ROOT "${Vulkan_INCLUDE_DIRS}/.." ABSOLUTE)
endif()

find_library(GLFW3_LIBRARY
    NAMES glfw3
    HINTS "${VULKAN_SDK_ROOT}/Lib"
    REQUIRED
)

find_program(GLSLANG_VALIDATOR
    NAMES glslangValidator
    HINTS "${VULKAN_SDK_ROOT}/Bin"
    REQUIRED
)

message(STATUS "Vulkan SDK Root  : ${VULKAN_SDK_ROOT}")
message(STATUS "Vulkan Include   : ${Vulkan_INCLUDE_DIRS}")
message(STATUS "GLFW3 Library    : ${GLFW3_LIBRARY}")
message(STATUS "glslangValidator : ${GLSLANG_VALIDATOR}")

# -----------------------------------------------------------------------------
# ImGui static library (GLFW + Vulkan backend)
# -----------------------------------------------------------------------------
set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui")
add_library(imgui STATIC
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp"
)
target_include_directories(imgui PUBLIC
    "${IMGUI_DIR}"
    "${IMGUI_DIR}/backends"
    "${Vulkan_INCLUDE_DIRS}"
)
set_target_properties(imgui PROPERTIES FOLDER "ThirdParty")

# -----------------------------------------------------------------------------
# Offline GLSL -> SPIR-V shader compilation target
# -----------------------------------------------------------------------------
set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shader")
set(SHADER_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shader/spv")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS
    "${SHADER_SRC_DIR}/*.comp"
    "${SHADER_SRC_DIR}/*.vert"
    "${SHADER_SRC_DIR}/*.frag"
)
file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS
    "${SHADER_SRC_DIR}/*.glsl"
)

set(SHADER_SPV_OUTPUTS "")
foreach(SHADER_SRC ${SHADER_SOURCES})
    get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME)
    set(SHADER_SPV "${SHADER_OUT_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SHADER_SPV}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -I"${SHADER_SRC_DIR}" "${SHADER_SRC}" -o "${SHADER_SPV}"
        DEPENDS "${SHADER_SRC}" ${SHADER_INCLUDES}
        COMMENT "Compiling shader ${SHADER_NAME} -> spv/${SHADER_NAME}.spv"
        VERBATIM
    )
    list(APPEND SHADER_SPV_OUTPUTS "${SHADER_SPV}")
endforeach()

add_custom_target(CompileShaders ALL DEPENDS ${SHADER_SPV_OUTPUTS})
set_target_properties(CompileShaders PROPERTIES FOLDER "Shaders")

# -----------------------------------------------------------------------------
# Main executable: NaniteWithVulkan
# -----------------------------------------------------------------------------
set(APP_SOURCES
    src/main.cpp
    src/App.h
    src/App.cpp
    src/Camera.h
    src/Camera.cpp
    src/ViewState.h
    src/ViewState.cpp
    src/rhi/VulkanContext.h
    src/rhi/VulkanContext.cpp
    src/rhi/SwapChain.h
    src/rhi/SwapChain.cpp
    src/rhi/GpuBuffer.h
    src/rhi/GpuBuffer.cpp
    src/rhi/GpuImage.h
    src/rhi/GpuImage.cpp
    src/rhi/BarrierHelper.h
    src/rhi/BarrierHelper.cpp
    src/rhi/PipelineHelper.h
    src/rhi/PipelineHelper.cpp
    src/nanite/NaniteTypes.h
    src/nanite/NaniteAsset.h
    src/nanite/NaniteAsset.cpp
    src/nanite/NaniteRenderer.h
    src/nanite/NaniteRenderer.cpp
    src/ui/ImGuiLayer.h
    src/ui/ImGuiLayer.cpp
)

add_executable(NaniteWithVulkan ${APP_SOURCES} ${SHADER_SOURCES} ${SHADER_INCLUDES})
add_dependencies(NaniteWithVulkan CompileShaders)

target_include_directories(NaniteWithVulkan PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${Vulkan_INCLUDE_DIRS}"
)

target_link_libraries(NaniteWithVulkan PRIVATE
    Vulkan::Vulkan
    "${GLFW3_LIBRARY}"
    imgui
)

target_compile_definitions(NaniteWithVulkan PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    GLFW_INCLUDE_VULKAN
)

if(MSVC)
    target_compile_options(NaniteWithVulkan PRIVATE /utf-8 /W3 /permissive-)
endif()

# Visual Studio 2022 UX: clean folder tree & working directory at project root
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" FILES ${APP_SOURCES} ${SHADER_SOURCES} ${SHADER_INCLUDES})
set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY VS_STARTUP_PROJECT NaniteWithVulkan)
set_target_properties(NaniteWithVulkan PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
