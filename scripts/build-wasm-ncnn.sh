#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EMSDK_IMAGE="${EMSDK_IMAGE:-emscripten/emsdk:4.0.6}"
NCNN_REV="71c7b46a62f3ab6705ac3c8abc2a1aa9030812eb"
LIBJPEG_TURBO_VER="3.1.0"

BUILD_ROOT="${ROOT_DIR}/.private/wasm-build"
OUT_DIR="${ROOT_DIR}/frontend/private-runtime"
mkdir -p "${BUILD_ROOT}" "${OUT_DIR}"

# Prepare pinned ncnn source (reuse .private/native-tools/ncnn if present)
if [ -d "${ROOT_DIR}/.private/native-tools/ncnn/CMakeLists.txt" ] || [ -f "${ROOT_DIR}/.private/native-tools/ncnn/CMakeLists.txt" ]; then
    NCNN_SRC="/work/.private/native-tools/ncnn"
else
    if [ ! -f "${BUILD_ROOT}/ncnn/CMakeLists.txt" ]; then
        git clone --filter=blob:none --no-checkout https://github.com/Tencent/ncnn.git "${BUILD_ROOT}/ncnn"
        git -C "${BUILD_ROOT}/ncnn" checkout "${NCNN_REV}"
    fi
    NCNN_SRC="/work/.private/wasm-build/ncnn"
fi

# Apply reproducible ncnn patches idempotently
NCNN_HOST_SRC="${ROOT_DIR}/${NCNN_SRC#/work/}"
for PATCH_FILE in "${ROOT_DIR}/scripts/patches"/ncnn-*.patch; do
    [ -f "${PATCH_FILE}" ] || continue
    if git -C "${NCNN_HOST_SRC}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
        : # already applied
    else
        echo "Applying ncnn patch: $(basename "${PATCH_FILE}")"
        git -C "${NCNN_HOST_SRC}" apply "${PATCH_FILE}"
    fi
done

# Prepare pinned libjpeg-turbo source
if [ ! -f "${BUILD_ROOT}/libjpeg-turbo-${LIBJPEG_TURBO_VER}/CMakeLists.txt" ]; then
    echo "Downloading libjpeg-turbo ${LIBJPEG_TURBO_VER}..."
    curl -fsSL "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VER}/libjpeg-turbo-${LIBJPEG_TURBO_VER}.tar.gz" \
        | tar -xz -C "${BUILD_ROOT}"
fi

# Apply reproducible libjpeg-turbo patches idempotently
JPEG_HOST_SRC="${BUILD_ROOT}/libjpeg-turbo-${LIBJPEG_TURBO_VER}"
for PATCH_FILE in "${ROOT_DIR}/scripts/patches"/jpeg-*.patch; do
    [ -f "${PATCH_FILE}" ] || continue
    if patch --dry-run -s -R -p1 -d "${JPEG_HOST_SRC}" < "${PATCH_FILE}" >/dev/null 2>&1; then
        : # already applied
    else
        echo "Applying libjpeg-turbo patch: $(basename "${PATCH_FILE}")"
        patch -p1 -d "${JPEG_HOST_SRC}" < "${PATCH_FILE}"
    fi
done

docker run --rm \
    -u "$(id -u):$(id -g)" \
    -v "${ROOT_DIR}:/work" \
    -w /work \
    -e NCNN_SRC="${NCNN_SRC}" \
    -e LIBJPEG_TURBO_VER="${LIBJPEG_TURBO_VER}" \
    "${EMSDK_IMAGE}" \
    bash -euo pipefail -c '
JOBS="${JOBS:-2}"
BUILD_ROOT="/work/.private/wasm-build"
OUT_DIR="/work/frontend/private-runtime"
JPEG_SRC="${BUILD_ROOT}/libjpeg-turbo-${LIBJPEG_TURBO_VER}"

build_variant() {
    local VARIANT="$1" # st or mt
    local SIMD_MODE="${2:-simd}" # simd or rsimd
    local THREAD_FLAGS=""
    local NCNN_THREAD_OPTS=""
    local LINK_THREAD_FLAGS=""
    local EXTRA_DEFINES=""
    local SIMD_FLAGS="-msimd128"
    local APP_FP_CONTRACT="-ffp-contract=off"
    local SUFFIX=""

    if [ "${SIMD_MODE}" = "rsimd" ]; then
        SIMD_FLAGS="-msimd128 -mrelaxed-simd -ffp-contract=fast"
        APP_FP_CONTRACT="-ffp-contract=fast"
        SUFFIX="-rsimd"
    fi

    if [ "${VARIANT}" = "mt" ]; then
        THREAD_FLAGS="-pthread -matomics -mbulk-memory"
        NCNN_THREAD_OPTS="-DNCNN_THREADS=ON -DNCNN_OPENMP=ON -DNCNN_SIMPLEOMP=ON"
        LINK_THREAD_FLAGS="-pthread -sPTHREAD_POOL_SIZE=Module['pthreadPoolSize']||4"
        EXTRA_DEFINES="-DSWM_MULTITHREADED=1 -fopenmp"
    else
        NCNN_THREAD_OPTS="-DNCNN_THREADS=OFF -DNCNN_OPENMP=OFF -DNCNN_SIMPLEOMP=OFF"
    fi

    local JPEG_BUILD="${BUILD_ROOT}/jpeg-${VARIANT}"
    local JPEG_INST="${BUILD_ROOT}/jpeg-inst-${VARIANT}"
    if [ ! -f "${JPEG_INST}/lib/libjpeg.a" ]; then
        echo "=== Building libjpeg-turbo (${VARIANT}) ==="
        emcmake cmake -S "${JPEG_SRC}" -B "${JPEG_BUILD}" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX="${JPEG_INST}" \
            -DENABLE_SHARED=OFF \
            -DENABLE_STATIC=ON \
            -DWITH_SIMD=OFF \
            -DWITH_TURBOJPEG=OFF \
            -DWITH_TESTS=OFF \
            -DCMAKE_C_FLAGS="-O3 -msimd128 ${THREAD_FLAGS}"
        cmake --build "${JPEG_BUILD}" -j"${JOBS}"
        cmake --install "${JPEG_BUILD}"
    fi

    local NCNN_BUILD="${BUILD_ROOT}/ncnn-pruned-${VARIANT}${SUFFIX}"
    local NCNN_INST="${BUILD_ROOT}/ncnn-pruned-inst-${VARIANT}${SUFFIX}"
    if [ ! -f "${NCNN_INST}/lib/libncnn.a" ]; then
        echo "=== Building pruned ncnn (${VARIANT}${SUFFIX}) ==="
        emcmake cmake -S "${NCNN_SRC}" -B "${NCNN_BUILD}" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX="${NCNN_INST}" \
            ${NCNN_THREAD_OPTS} \
            -DNCNN_RUNTIME_CPU=OFF \
            -DNCNN_VULKAN=OFF \
            -DNCNN_STDIO=ON \
            -DNCNN_STRING=ON \
            -DNCNN_PIXEL=ON \
            -DNCNN_PIXEL_ROTATE=OFF \
            -DNCNN_PIXEL_AFFINE=OFF \
            -DNCNN_PIXEL_DRAWING=OFF \
            -DNCNN_INT8=OFF \
            -DNCNN_WEIGHT_QUANT=OFF \
            -DNCNN_DISABLE_RTTI=ON \
            -DNCNN_C_API=OFF \
            -DNCNN_BUILD_TOOLS=OFF \
            -DNCNN_BUILD_EXAMPLES=OFF \
            -DNCNN_BUILD_BENCHMARK=OFF \
            -DNCNN_BUILD_TESTS=OFF \
            -DWITH_LAYER_argmax=OFF -DWITH_LAYER_batchnorm=OFF -DWITH_LAYER_bias=OFF -DWITH_LAYER_bnll=OFF \
            -DWITH_LAYER_deconvolution=OFF -DWITH_LAYER_embed=OFF -DWITH_LAYER_exp=OFF -DWITH_LAYER_log=OFF \
            -DWITH_LAYER_lrn=OFF -DWITH_LAYER_mvn=OFF -DWITH_LAYER_power=OFF -DWITH_LAYER_proposal=OFF \
            -DWITH_LAYER_reduction=OFF -DWITH_LAYER_roipooling=OFF -DWITH_LAYER_slice=OFF -DWITH_LAYER_spp=OFF \
            -DWITH_LAYER_threshold=OFF -DWITH_LAYER_tile=OFF -DWITH_LAYER_rnn=OFF -DWITH_LAYER_lstm=OFF \
            -DWITH_LAYER_unaryop=OFF -DWITH_LAYER_expanddims=OFF -DWITH_LAYER_normalize=OFF -DWITH_LAYER_priorbox=OFF \
            -DWITH_LAYER_detectionoutput=OFF -DWITH_LAYER_deconvolutiondepthwise=OFF -DWITH_LAYER_shufflechannel=OFF \
            -DWITH_LAYER_instancenorm=OFF -DWITH_LAYER_reorg=OFF -DWITH_LAYER_yolodetectionoutput=OFF \
            -DWITH_LAYER_quantize=OFF -DWITH_LAYER_dequantize=OFF -DWITH_LAYER_yolov3detectionoutput=OFF \
            -DWITH_LAYER_psroipooling=OFF -DWITH_LAYER_roialign=OFF -DWITH_LAYER_requantize=OFF -DWITH_LAYER_selu=OFF \
            -DWITH_LAYER_pixelshuffle=OFF -DWITH_LAYER_deepcopy=OFF -DWITH_LAYER_statisticspooling=OFF \
            -DWITH_LAYER_groupnorm=OFF -DWITH_LAYER_softplus=OFF -DWITH_LAYER_gru=OFF -DWITH_LAYER_convolution1d=OFF \
            -DWITH_LAYER_pooling1d=OFF -DWITH_LAYER_convolutiondepthwise1d=OFF -DWITH_LAYER_convolution3d=OFF \
            -DWITH_LAYER_convolutiondepthwise3d=OFF -DWITH_LAYER_pooling3d=OFF -DWITH_LAYER_deconvolution1d=OFF \
            -DWITH_LAYER_deconvolutiondepthwise1d=OFF -DWITH_LAYER_deconvolution3d=OFF \
            -DWITH_LAYER_deconvolutiondepthwise3d=OFF -DWITH_LAYER_einsum=OFF -DWITH_LAYER_deformableconv2d=OFF \
            -DWITH_LAYER_glu=OFF -DWITH_LAYER_fold=OFF -DWITH_LAYER_unfold=OFF -DWITH_LAYER_gridsample=OFF \
            -DWITH_LAYER_cumulativesum=OFF -DWITH_LAYER_copyto=OFF -DWITH_LAYER_erf=OFF -DWITH_LAYER_diag=OFF \
            -DWITH_LAYER_celu=OFF -DWITH_LAYER_shrink=OFF -DWITH_LAYER_rmsnorm=OFF -DWITH_LAYER_spectrogram=OFF \
            -DWITH_LAYER_inversespectrogram=OFF -DWITH_LAYER_flip=OFF -DWITH_LAYER_rotaryembed=OFF \
            -DWITH_LAYER_swiglu=OFF \
            -DCMAKE_C_FLAGS="-O3 ${SIMD_FLAGS} ${THREAD_FLAGS}" \
            -DCMAKE_CXX_FLAGS="-O3 ${SIMD_FLAGS} ${THREAD_FLAGS}"
        cmake --build "${NCNN_BUILD}" -j"${JOBS}"
        cmake --install "${NCNN_BUILD}"
    fi

    echo "=== Linking ncnn-worker-${VARIANT}${SUFFIX}.{js,wasm} ==="
    em++ -std=c++17 -O3 ${SIMD_FLAGS} ${APP_FP_CONTRACT} -fwasm-exceptions -fno-rtti ${THREAD_FLAGS} ${EXTRA_DEFINES} \
        -I/work/native/src \
        -I"${NCNN_INST}/include/ncnn" \
        -I"${JPEG_INST}/include" \
        /work/native/src/models.cpp \
        /work/native/src/crop_selector.cpp \
        /work/native/src/resize_lean.cpp \
        /work/native/src/jpeg_lean.cpp \
        /work/native/wasm/wasm_api.cpp \
        "${NCNN_INST}/lib/libncnn.a" \
        "${JPEG_INST}/lib/libjpeg.a" \
        ${LINK_THREAD_FLAGS} \
        -sMODULARIZE=1 \
        -sEXPORT_ES6=1 \
        -sENVIRONMENT=worker,node \
        -sALLOW_MEMORY_GROWTH=1 \
        -sINITIAL_MEMORY=33554432 \
        -sMAXIMUM_MEMORY=536870912 \
        -sMEMORY_GROWTH_LINEAR_STEP=2097152 \
        -sSTACK_SIZE=262144 \
        -sNO_EXIT_RUNTIME=1 \
        -sEXPORTED_FUNCTIONS="[\"_malloc\",\"_free\",\"_swm_init\",\"_swm_predict_jpeg\",\"_swm_predict_rgba\",\"_swm_reset_allocators\",\"_swm_clear_diagnostics\",\"_swm_get_memory_stats\",\"_swm_dispose\",\"_swm_result_ptr\",\"_swm_result_len\",\"_swm_error_ptr\",\"_swm_diag_mask448_ptr\",\"_swm_diag_mask448_len\",\"_swm_diag_mask224_ptr\",\"_swm_diag_mask224_len\",\"_swm_diag_jpeg_ptr\",\"_swm_diag_jpeg_len\"]" \
        -sEXPORTED_RUNTIME_METHODS="[\"HEAPU8\",\"UTF8ToString\"]" \
        -o "${OUT_DIR}/ncnn-worker-${VARIANT}${SUFFIX}.js"
}

build_variant st simd
build_variant mt simd
build_variant st rsimd
build_variant mt rsimd
ls -lh "${OUT_DIR}"/ncnn-worker-*.{js,wasm}
'

sha256sum "${OUT_DIR}"/ncnn-worker-*.{js,wasm}
