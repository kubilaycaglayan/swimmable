#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelDir = path.join(root, ".private/native-conversion/pinned-001");
const jpegPath = path.join(root, ".private/sample-converted.jpg");
const assetsDir = path.join(root, "frontend/public/assets");

const segParam = fs.readFileSync(path.join(modelDir, "segformer_b0_step1_448.ncnn.param"));
const segBin = fs.readFileSync(path.join(modelDir, "segformer_b0_step1_448.ncnn.bin"));
const regParam = fs.readFileSync(path.join(modelDir, "regressor_fast_v2.2.ncnn.param"));
const regBin = fs.readFileSync(path.join(modelDir, "regressor_fast_v2.2.ncnn.bin"));
const sampleJpeg = fs.readFileSync(jpegPath);

const EXPECTED_SCORE = 0.581; // From Linux ncnn resize-parity-test on sample-converted.jpg

function copyBuf(mod, buf) {
  const ptr = mod._malloc(buf.byteLength);
  if (!ptr) throw new Error("malloc failed");
  mod.HEAPU8.set(buf, ptr);
  return ptr;
}

async function testVariant(variant, numThreads, useFp16, iterations) {
  const jsPath = path.join(assetsDir, `ncnn-worker-${variant}.js`);
  const wasmPath = path.join(assetsDir, `ncnn-worker-${variant}.wasm`);
  if (!fs.existsSync(jsPath) || !fs.existsSync(wasmPath)) {
    throw new Error(`Missing Wasm bundle for ${variant}`);
  }
  const { default: createModule } = await import(pathToFileURL(jsPath).href);
  const t0 = performance.now();
  const mod = await createModule({
    locateFile: (f) => path.join(assetsDir, f),
  });
  const compileMs = performance.now() - t0;

  const tInit = performance.now();
  const sp = copyBuf(mod, segParam);
  const sb = copyBuf(mod, segBin);
  const rp = copyBuf(mod, regParam);
  const rb = copyBuf(mod, regBin);
  const rcInit = mod._swm_init(
    sp, segParam.byteLength,
    sb, segBin.byteLength,
    rp, regParam.byteLength,
    rb, regBin.byteLength,
    numThreads,
    useFp16 ? 1 : 0,
  );
  mod._free(sp);
  mod._free(sb);
  mod._free(rp);
  mod._free(rb);
  if (rcInit !== 0) {
    throw new Error(`swm_init(${variant}) failed: ${mod.UTF8ToString(mod._swm_error_ptr())}`);
  }
  const initMs = performance.now() - tInit;
  const readyStats = JSON.parse(mod.UTF8ToString(mod._swm_get_memory_stats()));

  const heaps = [];
  const mallocUsed = [];
  const totals = [];
  let lastScore = null;

  for (let i = 0; i < iterations; i++) {
    const jp = copyBuf(mod, sampleJpeg);
    const rc = mod._swm_predict_jpeg(jp, sampleJpeg.byteLength, i === 0 ? 1 : 0);
    mod._free(jp);
    if (rc !== 0) {
      throw new Error(`swm_predict_jpeg(${variant}) iter ${i} failed: ${mod.UTF8ToString(mod._swm_error_ptr())}`);
    }
    const res = JSON.parse(mod.UTF8ToString(mod._swm_result_ptr()));
    if (i === 0) {
      const m448 = mod._swm_diag_mask448_len();
      const m224 = mod._swm_diag_mask224_len();
      const jpgLen = mod._swm_diag_jpeg_len();
      if (m448 !== 448 * 448 || m224 !== 224 * 224 || jpgLen < 1000) {
        throw new Error(`Invalid diagnostic sizes: m448=${m448} m224=${m224} jpg=${jpgLen}`);
      }
      mod._swm_clear_diagnostics();
    }
    const stats = JSON.parse(mod.UTF8ToString(mod._swm_get_memory_stats()));
    heaps.push(stats.wasm_heap_bytes);
    mallocUsed.push(stats.malloc_used_bytes);
    totals.push(res.timings.total_ms);
    lastScore = res.score;
  }

  // Also test raw 720x1280 RGBA frame path (live camera format)
  const rgba = new Uint8Array(720 * 1280 * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 40;
    rgba[i + 1] = 110;
    rgba[i + 2] = 160;
    rgba[i + 3] = 255;
  }
  const rpPtr = copyBuf(mod, rgba);
  const rcRgba = mod._swm_predict_rgba(rpPtr, 720, 1280, 0);
  mod._free(rpPtr);
  if (rcRgba !== 0) {
    throw new Error(`swm_predict_rgba(${variant}) failed: ${mod.UTF8ToString(mod._swm_error_ptr())}`);
  }
  const rgbaRes = JSON.parse(mod.UTF8ToString(mod._swm_result_ptr()));

  const heapGrowthAfterIter1 = heaps[heaps.length - 1] - heaps[0];
  const mallocGrowthAfterIter1 = mallocUsed[mallocUsed.length - 1] - mallocUsed[0];
  const scoreDiff = Math.abs(lastScore - EXPECTED_SCORE);

  console.log(
    JSON.stringify({
      variant,
      numThreads,
      useFp16,
      compileMs: Math.round(compileMs),
      initMs: Math.round(initMs),
      readyHeapMiB: +(readyStats.wasm_heap_bytes / 1048576).toFixed(1),
      iter1HeapMiB: +(heaps[0] / 1048576).toFixed(1),
      iterNHeapMiB: +(heaps[heaps.length - 1] / 1048576).toFixed(1),
      heapGrowthAfterIter1Bytes: heapGrowthAfterIter1,
      mallocGrowthAfterIter1Bytes: mallocGrowthAfterIter1,
      medianTotalMs: +totals.slice().sort((a, b) => a - b)[Math.floor(totals.length / 2)].toFixed(1),
      score: +lastScore.toFixed(6),
      scoreDiffFromLinux: +scoreDiff.toFixed(6),
      rgbaTotalMs: +rgbaRes.timings.total_ms.toFixed(1),
      simdEnabled: readyStats.simd_enabled,
    }),
  );

  mod._swm_dispose();
  if (scoreDiff > 0.002) {
    throw new Error(`Score drift too large for ${variant} fp16=${useFp16}: got ${lastScore}, expected ${EXPECTED_SCORE}`);
  }
  if (heapGrowthAfterIter1 !== 0) {
    throw new Error(`Heap grew after iter 1 for ${variant}: +${heapGrowthAfterIter1} bytes`);
  }
  if (mallocGrowthAfterIter1 > 4096) {
    throw new Error(`Malloc leak detected for ${variant}: +${mallocGrowthAfterIter1} bytes`);
  }
}

await testVariant("st", 1, false, 10);
await testVariant("st", 1, true, 3);
await testVariant("mt", 4, false, 10);
console.log("ALL WASM PARITY AND 10-ITERATION HEAP STABILITY TESTS PASSED");
process.exit(0);
