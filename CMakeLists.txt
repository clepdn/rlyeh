cmake_minimum_required(VERSION 3.20)

project(strata VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow>"
    "$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow>"
)

option(STRATA_ENABLE_SANITIZERS "Enable address and undefined-behavior sanitizers" OFF)
option(STRATA_ENABLE_CUDA "Build the native CUDA backend when a CUDA compiler is available" ON)
# Production rank-local TP2 decode. OFF keeps every normal build supported and
# unlinked against NCCL; the runtime then rejects --rank-local-decode before
# model loading rather than falling back to centralized execution.
option(STRATA_ENABLE_NCCL "Build the rank-local TP2 decode topology against NCCL" OFF)
set(STRATA_NCCL_INCLUDE_DIR "" CACHE PATH
    "NCCL include directory used by the rank-local decode topology")
set(STRATA_NCCL_LIBRARY "" CACHE FILEPATH
    "NCCL shared library used by the rank-local decode topology")

# Inkling 2 can use Turing CUDA while leaving the shared SM86/SM120 backend off.
option(STRATA_ENABLE_INKLING2_CUDA "Build the Inkling 2 CUDA kernels" ON)
# Validation-only: admit a pre-SM75 device (Pascal GTX 1080, SM61) that the
# shipping build rejects. Every CUDA kernel compiles for sm_61 unchanged, so
# this turns a Pascal box into a way to run the CUDA unit tests and small
# prompts; it is not a supported deployment target and is off by default.
option(STRATA_CUDA_ALLOW_PRE_SM75 "Admit pre-SM75 CUDA devices for local validation" OFF)
set(STRATA_INKLING2_CUDA_ARCHITECTURES "75" CACHE STRING
    "CUDA architectures for the Inkling 2 kernels")
include(CheckLanguage)
if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_INKLING2_CUDA)
    check_language(CUDA)
endif()

if(CMAKE_CUDA_COMPILER AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_INKLING2_CUDA))
    enable_language(CUDA)
    set(STRATA_GGML_QUANT_DEVICE_SOURCE kernels/cuda/ggml_quant_device.cu)
else()
    set(STRATA_GGML_QUANT_DEVICE_SOURCE kernels/cpu/ggml_quant_device.cpp)
endif()
if(STRATA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    set(STRATA_CUDA_SOURCE kernels/cuda/backend.cu)
    set(STRATA_HAS_CUDA ON)
else()
    set(STRATA_CUDA_SOURCE src/platform/cuda_backend_stub.cpp)
    set(STRATA_HAS_CUDA OFF)
endif()
if(STRATA_ENABLE_INKLING2_CUDA AND CMAKE_CUDA_COMPILER)
    set(STRATA_HAS_INKLING2_CUDA ON)
    set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES "")
    set(CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "")
    find_package(Threads REQUIRED)
else()
    set(STRATA_HAS_INKLING2_CUDA OFF)
endif()
if(STRATA_HAS_CUDA OR STRATA_HAS_INKLING2_CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

# Strata is an application, not a C++ SDK. The headers under include/strata
# are build-internal interfaces shared by the application's layered targets;
# they are intentionally not installed and carry no source or ABI guarantee.
# Phase 1 architecture review: strata_core split into six layered
# targets, dependencies pointing strictly downward:
#   platform -> device -> kernels -> engine -> models -> app
# Phase 3 subsequently moved the sources into per-tier directories, which is
# why the paths below read src/platform/..., src/models/deepseek/... and so on.
# There is still no per-target include directory, so the compiler alone cannot
# catch a boundary violation: scripts/check_layers.py enforces the include
# graph and scripts/check_symbols.py the link graph, and both run in
# `make check`.
#
# strata_core is kept as a thin alias so every existing
# `target_link_libraries(<binary> PRIVATE strata_core)` line below keeps
# working unchanged; it forwards to strata_app, which pulls in the other
# five PUBLICly through the chain.

add_library(strata_platform STATIC
    src/platform/attention.cpp
    src/platform/checkpoint_io.cpp
    src/platform/compressed_tensors.cpp
    src/platform/diagnostics.cpp
    src/platform/diagnostics_json.cpp
    src/platform/gguf.cpp
    src/platform/hardware_profile.cpp
    src/platform/json_cursor.cpp
    src/platform/json_value.cpp
    src/platform/numa_topology.cpp
    src/platform/numerics.cpp
    src/platform/process_stats.cpp
    src/platform/safetensors.cpp
    src/platform/trace.cpp
    src/platform/worker_pool.cpp
)
target_include_directories(strata_platform PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(strata_platform PUBLIC STRATA_VERSION="${PROJECT_VERSION}")

add_library(strata_device STATIC
    ${STRATA_CUDA_SOURCE}
)
target_include_directories(strata_device PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_device PUBLIC strata_platform)

if(STRATA_HAS_CUDA)
    target_sources(strata_device PRIVATE kernels/cuda/marlin_adapter.cu)
    set_property(TARGET strata_device PROPERTY CUDA_ARCHITECTURES 86 120)
    set_property(TARGET strata_device PROPERTY CUDA_STANDARD 20)
    set_property(TARGET strata_device PROPERTY CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(strata_device PUBLIC STRATA_HAS_CUDA=1)
    target_compile_options(strata_device PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda;-Xcompiler=-Wall,-Wextra>
    )
else()
    target_compile_definitions(strata_device PUBLIC STRATA_HAS_CUDA=0)
endif()

add_library(strata_kernels STATIC
    kernels/cpu/q4_reference.cpp
    kernels/cpu/glm_int4.cpp
    kernels/cpu/attention_reference.cpp
    kernels/cpu/ggml_half.cpp
    kernels/cpu/ggml_q8_0.cpp
    kernels/cpu/ggml_q5_k.cpp
    ${STRATA_GGML_QUANT_DEVICE_SOURCE}
)
target_include_directories(strata_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_kernels PUBLIC strata_device)
# Q5_K decode uses the same separately rounded weight expression as ggml.
set_source_files_properties(kernels/cpu/ggml_q5_k.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
if(STRATA_HAS_CUDA OR STRATA_HAS_INKLING2_CUDA)
    target_compile_definitions(strata_kernels PUBLIC STRATA_HAS_GGML_CUDA=1)
    # Leave the shared backend and Marlin unchanged. The quantized GGML
    # projections belong to strata_kernels in either CUDA profile.
    set_target_properties(strata_kernels PROPERTIES CUDA_ARCHITECTURES 75 CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY None)
    if(STRATA_CUDA_ALLOW_PRE_SM75)
        # Validation-only: the shared quant kernels need SM61 code too, or a
        # Pascal device fails with "no kernel image is available for execution".
        set_property(TARGET strata_kernels PROPERTY CUDA_ARCHITECTURES 75 61)
    endif()
    if(STRATA_HAS_INKLING2_CUDA AND NOT STRATA_HAS_CUDA)
        target_link_libraries(strata_kernels PUBLIC
            "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" dl rt Threads::Threads)
    endif()
else()
    target_compile_definitions(strata_kernels PUBLIC STRATA_HAS_GGML_CUDA=0)
endif()

add_library(strata_engine STATIC
    src/engine/chat_protocol.cpp
    src/engine/expert_record.cpp
    src/engine/expert_substitution.cpp
    src/engine/expert_frequency.cpp
    src/engine/expert_tiers.cpp
    src/engine/load_report.cpp
    src/engine/placement.cpp
    src/engine/placement_cache.cpp
    src/engine/model_registry.cpp
    src/engine/residency.cpp
    src/engine/route_predictor.cpp
    src/engine/runtime_support.cpp
    src/engine/sampling.cpp
    src/engine/simulator.cpp
)
target_include_directories(strata_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_engine PUBLIC strata_kernels)

add_library(strata_models STATIC
    src/models/deepseek/deepseek_executor.cpp
    src/models/glm52/glm52_executor.cpp
    src/models/glm53/glm53_executor.cpp
    src/models/gemma4/gemma4_executor.cpp
    src/models/kimi_k3/kimi_k3_executor.cpp
    src/models/laguna/laguna_executor.cpp
    src/models/inkling/inkling_executor.cpp
    src/models/qwen4exp/qwen4exp_executor.cpp
    src/models/qwen4exp/qwen4exp_runtime.cpp
    src/models/flint/flint_executor.cpp
    src/models/flint/flint_runtime.cpp
    src/models/flint/flint_checkpoint.cpp
    src/models/flint/flint_routing.cpp
    src/models/flint/flint_speculation.cpp
    src/models/flint/flint_cpu_experts.cpp
    src/models/glm52/glm52_ops.cpp
    src/models/gemma4/gemma4_ops.cpp
    src/models/gemma4/gemma4_checkpoint.cpp
    src/models/gemma4/gemma4_image.cpp
    src/models/gemma4/gemma4_runtime.cpp
    src/models/glm52/glm52_runtime.cpp
    src/models/glm52/glm52_manifest.cpp
    src/models/glm53/glm53_manifest.cpp
    src/models/glm53/glm53_sequence.cpp
    src/models/glm53/glm53_checkpoint.cpp
    src/models/glm53/glm53_expert_profile.cpp
    src/models/glm53/glm53_runtime.cpp
    src/models/kimi_k3/kimi_k3_ops.cpp
    src/models/kimi_k3/kimi_k3_manifest.cpp
    src/models/kimi_k3/kimi_k3_checkpoint.cpp
    src/models/kimi_k3/kimi_k3_kv_cache.cpp
    src/models/kimi_k3/kimi_k3_expert_arena.cpp
    src/models/kimi_k3/kimi_k3_layer.cpp
    src/models/kimi_k3/kimi_k3_runtime.cpp
    src/models/laguna/laguna_ops.cpp
    src/models/laguna/laguna_checkpoint.cpp
    src/models/laguna/laguna_runtime.cpp
    src/models/inkling/inkling_ops.cpp
    src/models/inkling/inkling_checkpoint.cpp
    src/models/inkling/inkling_device.cpp
    src/models/inkling/inkling_runtime.cpp
    src/models/inkling2/inkling2_checkpoint.cpp
    src/models/inkling2/inkling2_runtime.cpp
    src/models/inkling2/inkling2_executor.cpp
    src/models/inkling2/inkling2_tokenizer.cpp
    src/models/inkling2/inkling2_chat.cpp
    src/models/inkling2/inkling2_reference.cpp
    src/models/inkling2/inkling2_cpu_experts.cpp
    src/models/inkling2/inkling2_cpu_workers.cpp
    src/models/inkling2/inkling2_prefill_span.cpp
    src/models/inkling2/inkling2_mtp_reference.cpp
    src/models/inkling2/inkling2_mtp.cpp
    src/models/inkling2/inkling2_loopcd.cpp
    src/models/inkling2/inkling2_vram_experts.cpp
    src/models/deepseek/deepseek_manifest.cpp
    src/models/deepseek/deepseek_kv_cache.cpp
    src/models/deepseek/deepseek_attention_kv.cpp
    src/models/deepseek/deepseek_expert_residency.cpp
    src/models/deepseek/deepseek_static_expert_tier.cpp
    src/models/deepseek/deepseek_ops.cpp
    src/models/deepseek/deepseek_checkpoint.cpp
    src/models/deepseek/deepseek_rank_shard.cpp
    src/models/deepseek/deepseek_host_moe_executor.cpp
    src/models/deepseek/deepseek_rank_local_topology.cpp
    src/models/deepseek/deepseek_rank_local_kv.cpp
    src/models/deepseek/deepseek_rank_local_weights.cpp
    src/models/deepseek/deepseek_admission.cpp
    src/models/deepseek/deepseek_runtime.cpp
    src/models/common/model.cpp
    src/models/common/placement_model.cpp
    src/models/common/tokenizer.cpp
    src/models/glm52/checkpoint.cpp
    kernels/cpu/deepseek_fp4_expert.cpp
)
set_source_files_properties(src/models/inkling2/inkling2_cpu_experts.cpp
    PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
target_include_directories(strata_models PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_models PUBLIC strata_engine)

# Qwen4-Exp device kernels. Independent of the shared CUDA backend so the model
# can be built for architectures that backend does not target (Turing SM75).
# Without a CUDA compiler the stub is linked; it fails every entry point and
# never computes on the host.
option(STRATA_ENABLE_QWEN4EXP_CUDA "Build the Qwen4-Exp CUDA kernels" ON)
set(STRATA_QWEN4EXP_CUDA_ARCHITECTURES "75;86" CACHE STRING
    "CUDA architectures for the Qwen4-Exp kernels")
if(STRATA_ENABLE_QWEN4EXP_CUDA AND NOT CMAKE_CUDA_COMPILER)
    check_language(CUDA)
endif()
if(STRATA_ENABLE_QWEN4EXP_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    # Link the device archive with the host toolchain only. nvcc's host
    # compiler may come from a different C library build (as on NixOS, where
    # it does); inheriting its implicit link directories would bind the
    # executable to that libc at run time.
    set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES "")
    set(CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "")
    find_package(CUDAToolkit REQUIRED)
    find_package(Threads REQUIRED)
    add_library(strata_qwen4exp_device STATIC
        src/models/qwen4exp/qwen4exp_device.cu
)
    target_include_directories(strata_qwen4exp_device PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_property(TARGET strata_qwen4exp_device PROPERTY CUDA_ARCHITECTURES ${STRATA_QWEN4EXP_CUDA_ARCHITECTURES})
    set_property(TARGET strata_qwen4exp_device PROPERTY CUDA_STANDARD 17)
    set_property(TARGET strata_qwen4exp_device PROPERTY CUDA_RUNTIME_LIBRARY None)
    set_property(TARGET strata_qwen4exp_device PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_compile_options(strata_qwen4exp_device PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
    target_link_libraries(strata_qwen4exp_device PUBLIC
        "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" dl rt Threads::Threads)
    target_link_directories(strata_qwen4exp_device INTERFACE "${CUDAToolkit_LIBRARY_DIR}")
    target_link_libraries(strata_models PUBLIC strata_qwen4exp_device)
else()
    target_sources(strata_models PRIVATE src/models/qwen4exp/qwen4exp_device_stub.cpp)
endif()

# Flint device kernels. Private for the same reason as Qwen4-Exp's: the shared
# backend targets SM86/SM120, and the local card is Turing (SM75). Without a
# CUDA compiler the stub is linked; it fails every entry point and never
# computes on the host.
option(STRATA_ENABLE_FLINT_CUDA "Build the Flint CUDA kernels" ON)
set(STRATA_FLINT_CUDA_ARCHITECTURES "75" CACHE STRING
    "CUDA architectures for the Flint kernels (RTX 2080 SUPER is SM75)")
if(STRATA_ENABLE_FLINT_CUDA AND NOT CMAKE_CUDA_COMPILER)
    check_language(CUDA)
endif()
if(STRATA_ENABLE_FLINT_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES "")
    set(CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "")
    find_package(CUDAToolkit REQUIRED)
    find_package(Threads REQUIRED)
    add_library(strata_flint_device STATIC
        src/models/flint/flint_device.cu
)
    target_include_directories(strata_flint_device PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_property(TARGET strata_flint_device PROPERTY CUDA_ARCHITECTURES ${STRATA_FLINT_CUDA_ARCHITECTURES})
    set_property(TARGET strata_flint_device PROPERTY CUDA_STANDARD 17)
    set_property(TARGET strata_flint_device PROPERTY CUDA_RUNTIME_LIBRARY None)
    set_property(TARGET strata_flint_device PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_compile_options(strata_flint_device PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
    target_link_libraries(strata_flint_device PUBLIC
        "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" dl rt Threads::Threads)
    target_link_directories(strata_flint_device INTERFACE "${CUDAToolkit_LIBRARY_DIR}")
    target_link_libraries(strata_models PUBLIC strata_flint_device)
else()
    target_sources(strata_models PRIVATE src/models/flint/flint_device_stub.cpp)
endif()

if(STRATA_HAS_INKLING2_CUDA)
    set(STRATA_INKLING2_RUNTIME_SOURCE src/models/inkling2/inkling2_runtime_device.cu)
    set(STRATA_INKLING2_MOE_SOURCE src/models/inkling2/inkling2_moe.cu)
    set(STRATA_INKLING2_MOE_GROUPED_SOURCE src/models/inkling2/inkling2_moe_grouped.cu)
    set(STRATA_INKLING2_ATTENTION_SOURCE src/models/inkling2/inkling2_attention.cu)
    set(STRATA_INKLING2_MTP_SOURCE src/models/inkling2/inkling2_mtp.cu)
else()
    set(STRATA_INKLING2_RUNTIME_SOURCE src/models/inkling2/inkling2_runtime_device_stub.cpp)
    set(STRATA_INKLING2_MOE_SOURCE src/models/inkling2/inkling2_moe_stub.cpp)
    set(STRATA_INKLING2_ATTENTION_SOURCE src/models/inkling2/inkling2_attention_stub.cpp)
    set(STRATA_INKLING2_MTP_SOURCE src/models/inkling2/inkling2_mtp_stub.cpp)
endif()
add_library(strata_inkling2_device STATIC
    ${STRATA_INKLING2_RUNTIME_SOURCE}
    ${STRATA_INKLING2_MOE_SOURCE}
    ${STRATA_INKLING2_MOE_GROUPED_SOURCE}
    ${STRATA_INKLING2_ATTENTION_SOURCE}
    ${STRATA_INKLING2_MTP_SOURCE}
    # The four-bit KV format and its host oracle: the kernels that produce
    # those bytes live here, so the format header is owned here too. Plain
    # host C++, built in CUDA and CPU-only configurations alike.
    src/models/inkling2/inkling2_kv4.cpp
    # The cartridge layout, index and planner: host-only, so the model-free
    # tests and the packer share exactly the code a mount runs.
    src/models/inkling2/inkling2_cartridge.cpp
    # Sparse page sketches and their host oracle, same ownership: the kernels
    # that produce these bytes live in this target.
    src/models/inkling2/inkling2_sparse.cpp
)
target_include_directories(strata_inkling2_device PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(STRATA_HAS_INKLING2_CUDA)
    set_target_properties(strata_inkling2_device PROPERTIES
        CUDA_ARCHITECTURES "${STRATA_INKLING2_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY None
        POSITION_INDEPENDENT_CODE ON)
    target_compile_options(strata_inkling2_device PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    if(STRATA_CUDA_ALLOW_PRE_SM75)
        target_compile_definitions(strata_inkling2_device PRIVATE STRATA_CUDA_ALLOW_PRE_SM75=1)
        target_compile_definitions(strata_kernels PRIVATE STRATA_CUDA_ALLOW_PRE_SM75=1)
    endif()
    # The prefill tensor-core kernels (mma.sync m16n8k8) need SM75. A target
    # without one compiles the FP32 CUDA-core prefill kernels instead, which is
    # what makes the SM61 validation build (STRATA_CUDA_ALLOW_PRE_SM75) work.
    set(STRATA_INKLING2_TENSOR_CORES OFF)
    foreach(arch ${STRATA_INKLING2_CUDA_ARCHITECTURES})
        if(arch GREATER_EQUAL 75)
            set(STRATA_INKLING2_TENSOR_CORES ON)
        endif()
    endforeach()
    if(STRATA_INKLING2_TENSOR_CORES)
        target_compile_definitions(strata_inkling2_device PRIVATE STRATA_HAS_INKLING2_TENSOR_CORES=1)
    endif()
    target_link_libraries(strata_inkling2_device PUBLIC
        "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" dl rt Threads::Threads)
    target_link_directories(strata_inkling2_device INTERFACE "${CUDAToolkit_LIBRARY_DIR}")
    target_link_libraries(strata_inkling2_device PUBLIC strata_kernels)
    target_compile_definitions(strata_inkling2_device INTERFACE STRATA_HAS_INKLING2_ATTENTION_CUDA=1)
endif()
target_link_libraries(strata_models PUBLIC strata_inkling2_device)

if(STRATA_HAS_INKLING2_CUDA)
    # Standalone check of the opt-in four-bit KV format. It uses no tensor
    # cores, so it is also runnable in an SM61 fallback build; the attention
    # kernels themselves still require SM75 at run time.
    add_executable(strata-inkling2-kv4-device
        tests/cuda/inkling2_kv4_device.cu
        src/models/inkling2/inkling2_kv4.cpp
    )
    target_include_directories(strata-inkling2-kv4-device PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(strata-inkling2-kv4-device PROPERTIES
        CUDA_ARCHITECTURES "${STRATA_INKLING2_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(strata-inkling2-kv4-device PRIVATE
        strata_kernels "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" dl rt Threads::Threads)
    target_link_directories(strata-inkling2-kv4-device PRIVATE "${CUDAToolkit_LIBRARY_DIR}")
    add_test(NAME strata-inkling2-kv4-device COMMAND strata-inkling2-kv4-device)

    # Standalone check of opt-in sparse paging: the device page sketch, the
    # page selection and paged attention against the host oracle in
    # inkling2_sparse.hpp. Like the four-bit check it uses no tensor cores and
    # also runs on the SM61 fallback build.
    add_executable(strata-inkling2-sparse-device
        tests/cuda/inkling2_sparse_device.cu
        src/models/inkling2/inkling2_sparse.cpp
        src/models/inkling2/inkling2_kv4.cpp
    )
    target_include_directories(strata-inkling2-sparse-device PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(strata-inkling2-sparse-device PROPERTIES
        CUDA_ARCHITECTURES "${STRATA_INKLING2_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(strata-inkling2-sparse-device PRIVATE
        strata_kernels "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" dl rt Threads::Threads)
    target_link_directories(strata-inkling2-sparse-device PRIVATE "${CUDAToolkit_LIBRARY_DIR}")
    add_test(NAME strata-inkling2-sparse-device COMMAND strata-inkling2-sparse-device)
endif()

add_library(strata_app STATIC
    src/app/runtime.cpp
    src/app/openai_protocol.cpp
    src/app/openai_named_json.cpp
    src/app/model_catalog.cpp
)
target_include_directories(strata_app PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_app PUBLIC strata_models)
# Scoped to this one file, not a warnings-as-errors push: runtime.cpp's model
# dispatch relies on -Wswitch (part of -Wall) actually failing the build when
# a RuntimeModel enumerator is added without a matching case (Phase 2, B7). A
# blanket -Werror would also turn deepseek_runtime.cpp:4185's pre-existing
# -Wconversion warning into a build break as an unrelated side effect.
set_source_files_properties(src/app/runtime.cpp PROPERTIES COMPILE_OPTIONS "-Werror=switch")

add_library(strata_core INTERFACE)
# --whole-archive around strata_models is what makes self-registration work.
# Each model's *_executor.cpp declares a file-scope ModelRegistrar whose
# constructor runs before main; nothing references those objects by name, so a
# static library drops every one of them and find_model returns null for every
# model. This flag is the price of "adding a model touches zero shared files";
# the alternative is a central list of register_<model>() calls, which is the
# thing Phase 4 exists to remove.
# strata_app first: GNU ld resolves in a single pass, so an archive only
# satisfies undefined symbols from objects that came before it. strata_engine
# (pulled in transitively by strata_app) still references strata_models -- the
# link cycle check-symbols reports under the placement-model-inventory-registry
# exception -- so strata_models has to follow it on the line.
target_link_libraries(strata_core INTERFACE
    strata_app -Wl,--whole-archive strata_models -Wl,--no-whole-archive)

if(STRATA_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(strata_layer IN ITEMS strata_platform strata_device strata_kernels
                                  strata_engine strata_models strata_app)
        target_compile_options(${strata_layer} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${strata_layer} PUBLIC -fsanitize=address,undefined)
    endforeach()
endif()

add_executable(strata-sim apps/strata_sim.cpp)
target_link_libraries(strata-sim PRIVATE strata_core)

add_executable(strata-inspect apps/strata_inspect.cpp)
target_link_libraries(strata-inspect PRIVATE strata_core)

add_executable(strata-tokenize apps/strata_tokenize.cpp)
target_link_libraries(strata-tokenize PRIVATE strata_core)

add_executable(strata-run apps/strata_run.cpp)
target_link_libraries(strata-run PRIVATE strata_core)

add_executable(strata-deepseek-run apps/strata_deepseek_run.cpp)
target_link_libraries(strata-deepseek-run PRIVATE strata_core)

add_executable(strata-gemma4-run apps/strata_gemma4_run.cpp)
target_link_libraries(strata-gemma4-run PRIVATE strata_core)

add_executable(strata-chat apps/strata_chat.cpp)
target_link_libraries(strata-chat PRIVATE strata_core)

add_executable(strata-server apps/strata_server.cpp)
target_link_libraries(strata-server PRIVATE strata_core)

# One layer-page of GLM-5.3 sparse attention at any history, in seconds rather
# than the hours a full prefill at that shape costs (record 0269).
add_executable(strata-glm53-attnbench apps/strata_glm53_attnbench.cpp)
target_link_libraries(strata-glm53-attnbench PRIVATE strata_core)

if(STRATA_HAS_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(strata_device PUBLIC CUDA::cublas)
    target_link_libraries(strata_kernels PUBLIC CUDA::cudart)

    if(STRATA_ENABLE_NCCL)
        # NCCL is rarely installed system-wide. In practice it arrives with the
        # CUDA toolkit or as the nvidia-nccl-cu12 wheel inside a Python
        # environment, so search those before asking the user to locate it by
        # hand.
        #
        # Detection resolves a header and a library from the *same* root and
        # never mixes two installations: a glob over python* matches every
        # interpreter version present, and pairing one version's header with
        # another's library is an ABI mismatch that would surface as a link or
        # runtime failure rather than as a configure error.
        #
        # Auto-detection runs only when neither option is set. Supplying one
        # half is a user decision that detection must not complete, for the
        # same mismatch reason.
        if(STRATA_NCCL_INCLUDE_DIR AND NOT STRATA_NCCL_LIBRARY)
            message(FATAL_ERROR
                "STRATA_NCCL_INCLUDE_DIR is set but STRATA_NCCL_LIBRARY is not. "
                "Set both, from the same NCCL installation, or neither to "
                "auto-detect.")
        endif()
        if(STRATA_NCCL_LIBRARY AND NOT STRATA_NCCL_INCLUDE_DIR)
            message(FATAL_ERROR
                "STRATA_NCCL_LIBRARY is set but STRATA_NCCL_INCLUDE_DIR is not. "
                "Set both, from the same NCCL installation, or neither to "
                "auto-detect.")
        endif()
        if(NOT STRATA_NCCL_INCLUDE_DIR AND NOT STRATA_NCCL_LIBRARY)
            # Ordered most specific first: an environment the user has
            # deliberately activated outranks a system-wide install.
            #
            #   nvidia-nccl-cu12 wheel   <env>/lib/python*/site-packages/nvidia/nccl
            #   NCCL tar / "local installer"  NCCL_HOME, /usr/local/nccl*, /opt/nccl*
            #   apt or yum packages (libnccl2, libnccl-dev)   /usr
            #   CUDA toolkit bundle      CUDA_HOME, /usr/local/cuda*
            #
            # See the NCCL installation guide for the package and tar layouts.
            file(GLOB STRATA_NCCL_ROOTS
                "$ENV{VIRTUAL_ENV}/lib/python*/site-packages/nvidia/nccl"
                "$ENV{CONDA_PREFIX}/lib/python*/site-packages/nvidia/nccl")
            list(APPEND STRATA_NCCL_ROOTS "$ENV{NCCL_HOME}" "$ENV{CUDA_HOME}")
            file(GLOB STRATA_NCCL_TARBALL_ROOTS
                "/usr/local/nccl*" "/opt/nccl*")
            list(APPEND STRATA_NCCL_ROOTS ${STRATA_NCCL_TARBALL_ROOTS})
            list(APPEND STRATA_NCCL_ROOTS
                "${CUDAToolkit_LIBRARY_ROOT}" "/usr/local/cuda")
            file(GLOB STRATA_NCCL_CUDA_ROOTS "/usr/local/cuda-*")
            list(APPEND STRATA_NCCL_ROOTS ${STRATA_NCCL_CUDA_ROOTS})
            list(APPEND STRATA_NCCL_ROOTS "/usr/local" "/usr")
            foreach(nccl_root IN LISTS STRATA_NCCL_ROOTS)
                if(NOT nccl_root OR NOT EXISTS "${nccl_root}/include/nccl.h")
                    continue()
                endif()
                # The wheel ships only the versioned soname, with no
                # unversioned libnccl.so symlink, so the bare "nccl" name that
                # find_library derives is not enough on its own. The distro
                # packages do ship the symlink but place it in the multiarch
                # directory, which CMAKE_LIBRARY_ARCHITECTURE names for
                # whichever architecture this is -- x86_64 and aarch64 both
                # matter here, since NCCL ships for Grace and Jetson too.
                unset(STRATA_NCCL_ROOT_LIBRARY CACHE)
                find_library(STRATA_NCCL_ROOT_LIBRARY
                    NAMES nccl libnccl.so.2
                    HINTS "${nccl_root}/lib" "${nccl_root}/lib64"
                          "${nccl_root}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
                          "${nccl_root}/targets/${CMAKE_SYSTEM_PROCESSOR}-linux/lib"
                    NO_DEFAULT_PATH)
                if(STRATA_NCCL_ROOT_LIBRARY)
                    set(STRATA_NCCL_INCLUDE_DIR "${nccl_root}/include")
                    set(STRATA_NCCL_LIBRARY "${STRATA_NCCL_ROOT_LIBRARY}")
                    break()
                endif()
            endforeach()
            unset(STRATA_NCCL_ROOT_LIBRARY CACHE)
        endif()
        # One diagnosis for both halves, naming what was searched and how to
        # override it. Reporting only "requires STRATA_NCCL_INCLUDE_DIR" leaves
        # a reader who has never installed NCCL with nowhere to go.
        if(NOT STRATA_NCCL_INCLUDE_DIR OR NOT EXISTS "${STRATA_NCCL_INCLUDE_DIR}/nccl.h"
           OR NOT STRATA_NCCL_LIBRARY OR NOT EXISTS "${STRATA_NCCL_LIBRARY}")
            message(FATAL_ERROR
                "STRATA_ENABLE_NCCL=ON but NCCL was not found.\n"
                "  header: ${STRATA_NCCL_INCLUDE_DIR}\n"
                "  library: ${STRATA_NCCL_LIBRARY}\n"
                "Searched the active Python environment, the CUDA toolkit, "
                "NCCL_HOME, and CUDA_HOME.\n"
                "Install it with 'pip install nvidia-nccl-cu12', or point at an "
                "existing copy:\n"
                "  -DSTRATA_NCCL_INCLUDE_DIR=<dir containing nccl.h>\n"
                "  -DSTRATA_NCCL_LIBRARY=<path to libnccl.so>\n"
                "Both must come from the same NCCL installation. Configure "
                "without -DSTRATA_ENABLE_NCCL=ON to build everything except "
                "rank-local TP2 decode.")
        endif()
        message(STATUS "NCCL header: ${STRATA_NCCL_INCLUDE_DIR}")
        message(STATUS "NCCL library: ${STRATA_NCCL_LIBRARY}")
        get_filename_component(STRATA_NCCL_LIBRARY_DIR "${STRATA_NCCL_LIBRARY}" DIRECTORY)
        # Compiled into strata_models rather than a separate archive: the
        # executor needs CudaBackend (strata_device) and deepseek_runtime.cpp
        # (strata_models) needs the executor, so a distinct library between
        # them would be a cycle. Phase 1 note: this is itself a case worth
        # watching once headers move in phase 3 -- a device-tier kernel that
        # only a models-tier consumer uses is exactly the shape that makes a
        # clean device/models split hard, and it's already here today.
        target_sources(strata_models PRIVATE
            kernels/cuda/deepseek_rank_local_layer_executor.cu)
        target_include_directories(strata_models PRIVATE "${STRATA_NCCL_INCLUDE_DIR}")
        target_link_libraries(strata_models PUBLIC "${STRATA_NCCL_LIBRARY}" ${CMAKE_DL_LIBS} ${NUMA_LIBRARY})
        set_target_properties(strata_models PROPERTIES BUILD_RPATH "${STRATA_NCCL_LIBRARY_DIR}")
        # PUBLIC so the runtime, CLI, chat and server all agree on whether the
        # rank-local topology exists at all.
        target_compile_definitions(strata_models PUBLIC STRATA_HAS_NCCL=1)
        set_property(TARGET strata_models PROPERTY CUDA_ARCHITECTURES 86 120)
        set_property(TARGET strata_models PROPERTY CUDA_STANDARD 20)
        set_property(TARGET strata_models PROPERTY CUDA_STANDARD_REQUIRED ON)
    endif()
endif()

# Experiments are intentionally local-only. A developer may provide an ignored
# experiments/CMakeLists.txt to restore private probes without adding them to
# the production project or installation.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/experiments/CMakeLists.txt")
    add_subdirectory(experiments EXCLUDE_FROM_ALL)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(strata-tests
        tests/test_main.cpp
        tests/test_attention.cpp
        tests/test_compressed_tensors.cpp
        tests/test_cuda_backend.cpp
        tests/test_deepseek_expert_residency.cpp
        tests/test_expert_frequency.cpp
        tests/test_expert_tiers.cpp
        tests/test_fp4_decode.cpp
        tests/test_glm52_ops.cpp
        tests/test_load_report.cpp
        tests/test_glm53_host_expert.cpp
        tests/test_glm53_indexer_oracle.cpp
        tests/test_glm53_manifest.cpp
        tests/test_gemma4_ops.cpp
        tests/test_gemma4_checkpoint.cpp
        tests/test_gemma4_image.cpp
        tests/test_glm_int4.cpp
        tests/test_kimi_k3_ops.cpp
        tests/test_kimi_k3_manifest.cpp
        tests/test_kimi_k3_checkpoint.cpp
        tests/test_kimi_k3_kv_cache.cpp
        tests/test_kimi_k3_expert_arena.cpp
        tests/test_kimi_k3_backbone.cpp
        tests/test_kimi_k3_layer.cpp
        tests/test_kimi_k3_tokenizer.cpp
        tests/test_laguna_ops.cpp
        tests/test_laguna_checkpoint.cpp
        tests/test_inkling_ops.cpp
        tests/test_inkling_checkpoint.cpp
        tests/test_inkling2_checkpoint.cpp
        tests/test_inkling2_moe.cpp
        tests/test_inkling2_cpu_experts.cpp
        tests/test_inkling2_moe_grouped.cpp
        tests/test_inkling2_attention.cpp
        tests/test_inkling2_kv4.cpp
        tests/test_inkling2_cartridge.cpp
        tests/test_inkling2_sparse.cpp
        tests/test_inkling2_runtime.cpp
        tests/test_inkling2_prefill_span.cpp
        tests/test_inkling2_vram_experts.cpp
        tests/test_inkling_runtime.cpp
        tests/test_inkling2_tokenizer.cpp
        tests/test_inkling2_reference.cpp
        tests/test_inkling2_prefix.cpp
        tests/test_inkling2_batch_host.cpp
        tests/test_inkling2_batch.cpp
        tests/test_inkling2_spec.cpp
        tests/test_inkling2_spec_plan.cpp
        tests/test_inkling2_mtp_reference.cpp
        tests/test_inkling2_mtp.cpp
        tests/test_inkling2_mtp_device.cpp
        tests/test_inkling2_loopcd.cpp
        tests/test_qwen4exp.cpp
        tests/test_flint_device.cpp
        tests/test_flint.cpp
        tests/test_flint_speculation.cpp
        tests/test_flint_cpu_experts.cpp
        tests/test_flint_gguf.cpp
        tests/test_gguf.cpp
        tests/test_ggml_quant.cpp
        tests/test_deepseek_manifest.cpp
        tests/test_deepseek_rank_shard.cpp
        tests/test_deepseek_rank_local_topology.cpp
        tests/test_deepseek_rank_local_kv.cpp
        tests/test_deepseek_kv_cache.cpp
        tests/test_deepseek_ops.cpp
        tests/test_deepseek_host_expert.cpp
        tests/test_deepseek_diagnostics.cpp
        tests/test_deepseek_runtime.cpp
        tests/test_model.cpp
        tests/test_model_catalog.cpp
        tests/test_openai_protocol.cpp
        tests/test_json_value.cpp
        tests/test_placement.cpp
        tests/test_q4.cpp
        tests/test_trace.cpp
        tests/test_predictor.cpp
        tests/test_residency.cpp
        tests/test_runtime.cpp
        tests/test_sampling.cpp
        tests/test_safetensors.cpp
        tests/test_tokenizer.cpp
        tests/test_worker_pool.cpp
    )
    set_source_files_properties(tests/test_ggml_quant.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
    if(STRATA_HAS_CUDA OR STRATA_HAS_INKLING2_CUDA)
        target_include_directories(strata-tests SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    endif()
    target_link_libraries(strata-tests PRIVATE strata_core)
    target_compile_definitions(strata-tests PRIVATE STRATA_HAS_INKLING2_CUDA=$<BOOL:${STRATA_HAS_INKLING2_CUDA}>)
    target_compile_definitions(strata-tests PRIVATE
        STRATA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    add_test(NAME strata-tests COMMAND strata-tests)

    # Cartridge packer/inspector/comparator (docs/models/inkling2-cartridges.md).
    # `pack` needs the checkpoint; `inspect` and the planning paths do not.
    add_executable(strata-inkling2-cartridge apps/strata_inkling2_cartridge.cpp)
    target_link_libraries(strata-inkling2-cartridge PRIVATE strata_core)
    # One-shot prefill/decode benchmark that drives Inkling2Runtime directly and
    # prints the device's CUDA-event profile (apps/strata_inkling2_prefill.cpp).
    add_executable(strata-inkling2-prefill apps/strata_inkling2_prefill.cpp)
    target_link_libraries(strata-inkling2-prefill PRIVATE strata_core)

    add_executable(strata-inkling2-long-context tests/inkling2_long_context.cpp)
    target_link_libraries(strata-inkling2-long-context PRIVATE strata_core)
    foreach(mode gpu-3k gpu-10k gpu-32k fp32 llamacpp)
        add_test(NAME strata-inkling2-long-${mode} COMMAND strata-inkling2-long-context ${mode})
        if(mode MATCHES "^gpu-")
            set(long_timeout 1800)
        else()
            set(long_timeout 43200)
        endif()
        set_tests_properties(strata-inkling2-long-${mode} PROPERTIES
            LABELS "inkling2-long" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT ${long_timeout})
    endforeach()

    # Verify-cost probe for speculative decoding: a human-run measurement tool,
    # not part of the suite (it needs the checkpoint and a GPU).
    add_executable(strata-inkling2-spec-bench tests/inkling2_spec_bench.cpp)
    target_link_libraries(strata-inkling2-spec-bench PRIVATE strata_core)
    # Opt-in sparse paging of the eight full-attention visits
    # (docs/models/inkling2-sparse.md): the same needle recall and prefill/decode
    # benchmark with STRATA_INKLING2_SPARSE flipped between runs. `selftest`
    # touches no CUDA, model or GGUF, so it also runs under the build wrapper;
    # the real-model modes skip without a checkpoint. Deliberately serial: each
    # one owns the device for minutes.
    if(STRATA_HAS_INKLING2_CUDA)
        add_executable(strata-inkling2-sparse-bench tests/inkling2_sparse_bench.cpp)
        target_link_libraries(strata-inkling2-sparse-bench PRIVATE strata_core)
        foreach(mode selftest needle-32k needle-100k bench-32k bench-64k bench-128k)
            add_test(NAME strata-inkling2-sparse-${mode}
                COMMAND strata-inkling2-sparse-bench ${mode})
            if(mode STREQUAL "selftest")
                set(sparse_timeout 600)
            else()
                # 128k prefill plus 32 decode tokens; the expert cache makes
                # this minutes-to-hours, never a default-suite cost.
                set(sparse_timeout 43200)
            endif()
            set_tests_properties(strata-inkling2-sparse-${mode} PROPERTIES
                LABELS "inkling2-sparse" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT ${sparse_timeout})
        endforeach()
    endif()

    add_executable(strata-router-test-child tests/router_test_child.cpp)
    add_test(
        NAME strata-router-smoke
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_model_router.sh
            $<TARGET_FILE:strata-server>
            $<TARGET_FILE:strata-router-test-child>
    )
    add_test(
        NAME strata-front-router
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strata_router.py
    )
    add_test(
        NAME strata-sim-smoke
        COMMAND strata-sim
            --trace ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/route_trace_v1.txt
            --policy lease
            --ram 64M
            --vram 32M
            --expert-bytes 4M
            --prefetch 4
            --lease 8
            --json
    )
    # Phase 0's equivalence oracle (brief 05, F2): re-runs the committed
    # Gemma 4 layer-hash fixture and diffs it against a fresh
    # strata-gemma4-run --layer-hash-trace capture. Before this test existed,
    # tests/fixtures/gemma4/layer-hash-trace.json was referenced by nothing
    # outside its own README -- re-verification was a human typing a diff by
    # hand, and nothing failed if it never happened. Guarded on the pinned
    # checkpoint's presence, same as every other real-checkpoint test in this
    # suite; SKIP_RETURN_CODE makes ctest report an absent checkpoint as
    # skipped, not passed.
    add_test(
        NAME strata-equivalence-gemma4
        COMMAND ${CMAKE_COMMAND} -E env python3
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_equivalence.py
    )
    set_tests_properties(strata-equivalence-gemma4 PROPERTIES SKIP_RETURN_CODE 77)
endif()

install(TARGETS strata-sim strata-inspect strata-tokenize strata-run
        strata-deepseek-run strata-gemma4-run strata-chat strata-server
        RUNTIME DESTINATION bin)
