#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const modelDirArgIdx = args.indexOf("--model-dir");
const modelDir = modelDirArgIdx >= 0
  ? path.resolve(args[modelDirArgIdx + 1])
  : path.join(root, ".private/native-conversion/pinned-002-fp16");
const skipMulti = args.includes("--quick");
const assetsDir = path.join(root, "frontend/public/assets");

const segParam = fs.readFileSync(path.join(modelDir, "segformer_b0_step1_448.ncnn.param"));
const segBin = fs.readFileSync(path.join(modelDir, "segformer_b0_step1_448.ncnn.bin"));
const regParam = fs.readFileSync(path.join(modelDir, "regressor_fast_v2.2.ncnn.param"));
const regBin = fs.readFileSync(path.join(modelDir, "regressor_fast_v2.2.ncnn.bin"));
const sampleJpeg = fs.readFileSync(path.join(root, ".private/sample-converted.jpg"));

const PARITY_FIXTURES = [
  { name: "sample-converted", file: ".private/sample-converted.jpg", expectedScore: 0.581, noWater: false },
  { name: "low-0.078", file: ".private/photos/originals/a86019f9-d639-403f-9416-5121e032047b.img", expectedScore: 0.07758367, noWater: false },
  { name: "mid-0.369", file: ".private/photos/originals/82a9383a-133e-46e9-925a-c70259abf899.img", expectedScore: 0.36949429, noWater: false },
  { name: "mid-0.539", file: ".private/photos/originals/11d607f1-30c7-46f8-87bb-7334c9eaf8ab.img", expectedScore: 0.53891283, noWater: false },
  { name: "high-0.729", file: ".private/photos/originals/87085cc2-5cdf-4c4a-8f32-361fb1bde9a9.img", expectedScore: 0.72949445, noWater: false },
  { name: "high-0.948", file: ".private/photos/originals/9d0ea88d-b1f4-4c7b-be7a-480ee4afb51a.img", expectedScore: 0.94798505, noWater: false },
  { name: "no-water", file: ".private/photos/originals/69e881f7-cc70-479e-80c9-bf7d1bbf25a4.jpg", expectedScore: null, noWater: true },
].filter((f) => fs.existsSync(path.join(root, f.file)));

function copyBuf(mod, buf) {
  const ptr = mod._malloc(buf.byteLength);
  if (!ptr) throw new Error("malloc failed");
  mod.HEAPU8.set(buf, ptr);
  return ptr;
}

function mib(bytes) {
  return +(bytes / 1048576).toFixed(1);
}

async function initModule(variant, numThreads, useFp16) {
  const jsPath = path.join(assetsDir, `ncnn-worker-${variant}.js`);
  const wasmPath = path.join(assetsDir, `ncnn-worker-${variant}.wasm`);
  if (!fs.existsSync(jsPath) || !fs.existsSync(wasmPath)) {
    throw new Error(`Missing Wasm bundle for ${variant}`);
  }
  const { default: createModule } = await import(`${pathToFileURL(jsPath).href}?t=${Date.now()}`);
  const t0 = performance.now();
  const mod = await createModule({ locateFile: (f) => path.join(assetsDir, f) });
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
  return { mod, compileMs, initMs, readyStats };
}

async function testVariant(variant, numThreads, useFp16, iterations) {
  // 1. Fresh instance for 720x1280 RGBA (live camera RAM profile)
  const live = await initModule(variant, numThreads, useFp16);
  const rgba = new Uint8Array(720 * 1280 * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 40;
    rgba[i + 1] = 110;
    rgba[i + 2] = 160;
    rgba[i + 3] = 255;
  }
  let liveRes = null;
  const liveHeaps = [];
  const liveTotals = [];
  for (let i = 0; i < 3; i++) {
    const rpPtr = copyBuf(live.mod, rgba);
    const rc = live.mod._swm_predict_rgba(rpPtr, 720, 1280, 0);
    live.mod._free(rpPtr);
    if (rc !== 0) {
      throw new Error(`swm_predict_rgba(${variant}) failed: ${live.mod.UTF8ToString(live.mod._swm_error_ptr())}`);
    }
    liveRes = JSON.parse(live.mod.UTF8ToString(live.mod._swm_result_ptr()));
    const st = JSON.parse(live.mod.UTF8ToString(live.mod._swm_get_memory_stats()));
    liveHeaps.push(st.wasm_heap_bytes);
    liveTotals.push(liveRes.timings.total_ms);
  }
  live.mod._swm_dispose();

  // 2. Fresh instance for JPEG parity + 10-iteration heap stability
  const { mod, compileMs, initMs, readyStats } = await initModule(variant, numThreads, useFp16);
  const heaps = [];
  const mallocUsed = [];
  const totals = [];
  let sampleRes = null;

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
    sampleRes = res;
  }

  let maxScoreDiff = Math.abs(sampleRes.score - 0.581);
  let noWaterOk = true;
  const fixtureResults = [];
  if (!skipMulti) {
    for (const fx of PARITY_FIXTURES) {
      const buf = fs.readFileSync(path.join(root, fx.file));
      const jp = copyBuf(mod, buf);
      const rc = mod._swm_predict_jpeg(jp, buf.byteLength, 0);
      mod._free(jp);
      if (rc !== 0) {
        throw new Error(`fixture ${fx.name} failed: ${mod.UTF8ToString(mod._swm_error_ptr())}`);
      }
      const res = JSON.parse(mod.UTF8ToString(mod._swm_result_ptr()));
      if (fx.noWater) {
        if (!res.no_water) noWaterOk = false;
        fixtureResults.push({ name: fx.name, no_water: res.no_water });
      } else {
        if (res.no_water) noWaterOk = false;
        const diff = Math.abs(res.score - fx.expectedScore);
        if (diff > maxScoreDiff) maxScoreDiff = diff;
        fixtureResults.push({ name: fx.name, score: +res.score.toFixed(5), diff: +diff.toFixed(6) });
      }
    }
  }

  const heapGrowthAfterIter1 = heaps[heaps.length - 1] - heaps[0];
  const mallocGrowthAfterIter1 = mallocUsed[mallocUsed.length - 1] - mallocUsed[0];
  const liveHeapGrowth = liveHeaps[liveHeaps.length - 1] - liveHeaps[0];

  console.log(
    JSON.stringify({
      variant,
      numThreads,
      useFp16,
      modelDir: path.basename(modelDir),
      compileMs: Math.round(compileMs),
      initMs: Math.round(initMs),
      readyHeapMiB: mib(readyStats.wasm_heap_bytes),
      readyMallocMiB: mib(readyStats.malloc_used_bytes),
      liveHeapMiB: mib(liveHeaps[liveHeaps.length - 1]),
      liveHeapGrowthBytes: liveHeapGrowth,
      liveMedianMs: +liveTotals.slice().sort((a, b) => a - b)[Math.floor(liveTotals.length / 2)].toFixed(1),
      segBlobPeakMiB: mib(liveRes.memory.seg_blob_peak_bytes || 0),
      segWsPeakMiB: mib(liveRes.memory.seg_ws_peak_bytes || 0),
      segMaxAllocMiB: mib(liveRes.memory.seg_max_alloc_bytes || 0),
      segAllocCount: liveRes.memory.seg_alloc_count || 0,
      regBlobPeakMiB: mib(sampleRes.memory.reg_blob_peak_bytes || 0),
      regWsPeakMiB: mib(sampleRes.memory.reg_ws_peak_bytes || 0),
      jpegIter1HeapMiB: mib(heaps[0]),
      jpegIterNHeapMiB: mib(heaps[heaps.length - 1]),
      heapGrowthAfterIter1Bytes: heapGrowthAfterIter1,
      mallocGrowthAfterIter1Bytes: mallocGrowthAfterIter1,
      jpegMedianMs: +totals.slice().sort((a, b) => a - b)[Math.floor(totals.length / 2)].toFixed(1),
      maxScoreDiff: +maxScoreDiff.toFixed(6),
      noWaterOk,
      simdEnabled: readyStats.simd_enabled,
    }),
  );

  mod._swm_dispose();
  if (maxScoreDiff > 0.01) {
    throw new Error(`Score drift > 0.01 for ${variant}: maxScoreDiff=${maxScoreDiff} ${JSON.stringify(fixtureResults)}`);
  }
  if (!noWaterOk) {
    throw new Error(`no_water mismatch for ${variant}: ${JSON.stringify(fixtureResults)}`);
  }
  if (heapGrowthAfterIter1 !== 0 || liveHeapGrowth !== 0) {
    throw new Error(`Heap grew after iter 1 for ${variant}: jpeg=+${heapGrowthAfterIter1} live=+${liveHeapGrowth}`);
  }
  if (mallocGrowthAfterIter1 > 4096) {
    throw new Error(`Malloc leak detected for ${variant}: +${mallocGrowthAfterIter1} bytes`);
  }
}

await testVariant("st", 1, false, 10);
await testVariant("mt", 4, false, 10);
console.log("ALL WASM PARITY AND HEAP STABILITY TESTS PASSED");
process.exit(0);
