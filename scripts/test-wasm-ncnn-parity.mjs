#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const idx = args.indexOf(flag);
  return idx >= 0 && idx + 1 < args.length ? path.resolve(args[idx + 1]) : fallback;
};
const modelDir = getArg("--model-dir", path.join(root, ".private/native-conversion/pinned-002-fp16"));
const assetsDir = getArg("--assets-dir", path.join(root, "frontend/private-runtime"));
const skipMulti = args.includes("--quick");
const skipHeic = args.includes("--no-heic");
const allowDrift = args.includes("--allow-drift");
const useRsimd = args.includes("--rsimd");
const variantSuffix = useRsimd ? "-rsimd" : "";

const segParam = fs.readFileSync(path.join(modelDir, "segformer_b0_step1_448.ncnn.param"));
const segBin = fs.readFileSync(path.join(modelDir, "segformer_b0_step1_448.ncnn.bin"));
const regParam = fs.readFileSync(path.join(modelDir, "regressor_fast_v2.2.ncnn.param"));
const regBin = fs.readFileSync(path.join(modelDir, "regressor_fast_v2.2.ncnn.bin"));
const sampleJpeg = fs.readFileSync(path.join(root, ".private/sample-converted.jpg"));

const HEIC_REF_PATH = path.join(root, ".private/native-heif-reference.rgb");
const HEIC_EXPECTED_SCORE = 0.5721224546432495; // From docs/migration-plan/native-latency-profile.md
const HEIC_W = 3024;
const HEIC_H = 4032;
const HEIC_CAP_W = 640;
const HEIC_CAP_H = 853;
const REAL_720_W = 720;
const REAL_720_H = 1280;
const JIT_448 = 448;

function resizeRgbToRgba(rgb, srcW, srcH, dstW, dstH) {
  const out = new Uint8Array(dstW * dstH * 4);
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor(((y + 0.5) * srcH) / dstH));
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.floor(((x + 0.5) * srcW) / dstW));
      const si = (sy * srcW + sx) * 3;
      const di = (y * dstW + x) * 4;
      out[di] = rgb[si];
      out[di + 1] = rgb[si + 1];
      out[di + 2] = rgb[si + 2];
      out[di + 3] = 255;
    }
  }
  return out;
}

let heicRgbaFull = null;
let heicRgba640 = null;
let realWater720 = null;
let realWater448 = null;
if (!skipHeic && fs.existsSync(HEIC_REF_PATH)) {
  const rgb = fs.readFileSync(HEIC_REF_PATH);
  if (rgb.byteLength === HEIC_W * HEIC_H * 3) {
    heicRgbaFull = new Uint8Array(HEIC_W * HEIC_H * 4);
    for (let i = 0, j = 0; i < rgb.byteLength; i += 3, j += 4) {
      heicRgbaFull[j] = rgb[i];
      heicRgbaFull[j + 1] = rgb[i + 1];
      heicRgbaFull[j + 2] = rgb[i + 2];
      heicRgbaFull[j + 3] = 255;
    }
    heicRgba640 = resizeRgbToRgba(rgb, HEIC_W, HEIC_H, HEIC_CAP_W, HEIC_CAP_H);
    realWater720 = resizeRgbToRgba(rgb, HEIC_W, HEIC_H, REAL_720_W, REAL_720_H);
    realWater448 = resizeRgbToRgba(rgb, HEIC_W, HEIC_H, JIT_448, JIT_448);
  }
}

const PARITY_FIXTURES = [
  { name: "sample-converted", file: ".private/sample-converted.jpg", expectedScore: 0.581, noWater: false },
  { name: "low-0.078", file: ".private/photos/originals/a86019f9-d639-403f-9416-5121e032047b.img", expectedScore: 0.07758367, noWater: false },
  { name: "mid-0.369", file: ".private/photos/originals/82a9383a-133e-46e9-925a-c70259abf899.img", expectedScore: 0.36949429, noWater: false },
  { name: "mid-0.539", file: ".private/photos/originals/11d607f1-30c7-46f8-87bb-7334c9eaf8ab.img", expectedScore: 0.53891283, noWater: false },
  { name: "high-0.729", file: ".private/photos/originals/87085cc2-5cdf-4c4a-8f32-361fb1bde9a9.img", expectedScore: 0.72949445, noWater: false },
  { name: "high-0.948", file: ".private/photos/originals/9d0ea88d-b1f4-4c7b-be7a-480ee4afb51a.img", expectedScore: 0.94798505, noWater: false },
  { name: "no-water", file: ".private/photos/originals/69e881f7-cc70-479e-80c9-bf7d1bbf25a4.jpg", expectedScore: null, noWater: true },
  // 6 recent labeled photos from Hugging Face kubilaycaglayan/sea-wave-photos (labels 0.20..0.90)
  { name: "hf-IMG_8033-lbl0.20", file: ".private/hf-sea-wave-photos/IMG_8033.jpg", expectedScore: 0.33152047, noWater: false },
  { name: "hf-IMG_8044-lbl0.30", file: ".private/hf-sea-wave-photos/IMG_8044.jpg", expectedScore: 0.29750019, noWater: false },
  { name: "hf-IMG_8068-lbl0.40", file: ".private/hf-sea-wave-photos/IMG_8068.jpg", expectedScore: 0.34818587, noWater: false },
  { name: "hf-IMG_8069-lbl0.50", file: ".private/hf-sea-wave-photos/IMG_8069.jpg", expectedScore: 0.47267002, noWater: false },
  { name: "hf-IMG_8067-lbl0.70", file: ".private/hf-sea-wave-photos/IMG_8067.jpg", expectedScore: 0.69092059, noWater: false },
  { name: "hf-IMG_8048-lbl0.90", file: ".private/hf-sea-wave-photos/IMG_8048.jpg", expectedScore: 0.79109180, noWater: false },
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
  const jsPath = path.join(assetsDir, `ncnn-worker-${variant}${variantSuffix}.js`);
  const wasmPath = path.join(assetsDir, `ncnn-worker-${variant}${variantSuffix}.wasm`);
  if (!fs.existsSync(jsPath) || !fs.existsSync(wasmPath)) {
    throw new Error(`Missing Wasm bundle for ${variant} in ${assetsDir}`);
  }
  const { default: createModule } = await import(`${pathToFileURL(jsPath).href}?t=${Date.now()}-${Math.random()}`);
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

async function runRgbaBench(variant, numThreads, useFp16, rgba, w, h, iters) {
  const inst = await initModule(variant, numThreads, useFp16);
  let lastRes = null;
  const heaps = [];
  const totals = [];
  for (let i = 0; i < iters; i++) {
    const ptr = copyBuf(inst.mod, rgba);
    const rc = inst.mod._swm_predict_rgba(ptr, w, h, 0);
    inst.mod._free(ptr);
    if (rc !== 0) {
      throw new Error(`swm_predict_rgba(${variant} ${w}x${h}) failed: ${inst.mod.UTF8ToString(inst.mod._swm_error_ptr())}`);
    }
    lastRes = JSON.parse(inst.mod.UTF8ToString(inst.mod._swm_result_ptr()));
    const st = JSON.parse(inst.mod.UTF8ToString(inst.mod._swm_get_memory_stats()));
    heaps.push(st.wasm_heap_bytes);
    totals.push(lastRes.timings.total_ms);
  }
  inst.mod._swm_dispose();
  const sorted = totals.slice().sort((a, b) => a - b);
  return {
    heapMiB: mib(heaps[heaps.length - 1]),
    heapGrowthBytes: heaps[heaps.length - 1] - heaps[0],
    medianMs: +sorted[Math.floor(sorted.length / 2)].toFixed(1),
    score: lastRes.score,
    noWater: lastRes.no_water,
    memory: lastRes.memory,
  };
}

async function runLiveJitBench(variant, numThreads, useFp16, rgba448) {
  const inst = await initModule(variant, numThreads, useFp16);
  const ptr = copyBuf(inst.mod, rgba448);
  const keyTimes = [];
  const trackTimes = [];
  const heaps = [];
  let lastScore = null;
  // 2 cycles of 1 keyframe + 2 tracked frames (warm + steady)
  for (let c = 0; c < 2; c++) {
    for (let f = 0; f < 3; f++) {
      const flags = f === 0 ? 2 : 6;
      const rc = inst.mod._swm_predict_rgba(ptr, JIT_448, JIT_448, flags);
      if (rc !== 0) {
        inst.mod._free(ptr);
        throw new Error(`swm_predict_rgba live_jit(${variant}) failed: ${inst.mod.UTF8ToString(inst.mod._swm_error_ptr())}`);
      }
      const res = JSON.parse(inst.mod.UTF8ToString(inst.mod._swm_result_ptr()));
      const st = JSON.parse(inst.mod.UTF8ToString(inst.mod._swm_get_memory_stats()));
      heaps.push(st.wasm_heap_bytes);
      if (f === 0) keyTimes.push(res.timings.total_ms);
      else trackTimes.push(res.timings.total_ms);
      lastScore = res.score;
    }
  }
  inst.mod._free(ptr);
  inst.mod._swm_dispose();
  const keyMs = keyTimes[keyTimes.length - 1];
  const trackMs = trackTimes.slice(2).reduce((a, b) => a + b, 0) / Math.max(1, trackTimes.length - 2);
  const cadence12Ms = (keyMs + 2 * trackMs) / 3;
  return {
    heapMiB: mib(heaps[heaps.length - 1]),
    heapGrowthBytes: heaps[heaps.length - 1] - heaps[0],
    keyMs: +keyMs.toFixed(1),
    trackMs: +trackMs.toFixed(1),
    cadence12Ms: +cadence12Ms.toFixed(1),
    score: lastScore,
  };
}

async function testVariant(variant, numThreads, useFp16, iterations) {
  // 1. Fresh instance for 720x1280 RGBA (synthetic no_water + real water photo)
  const rgba = new Uint8Array(720 * 1280 * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 40;
    rgba[i + 1] = 110;
    rgba[i + 2] = 160;
    rgba[i + 3] = 255;
  }
  const live = await runRgbaBench(variant, numThreads, useFp16, rgba, 720, 1280, 3);
  const liveReal720 = realWater720 ? await runRgbaBench(variant, numThreads, useFp16, realWater720, REAL_720_W, REAL_720_H, 3) : null;
  const liveJit448 = realWater448 ? await runLiveJitBench(variant, numThreads, useFp16, realWater448) : null;

  // 2. Fresh instances for decoded HEIC (3024x4032 full + 640x853 capped)
  let heicFull = null;
  let heic640 = null;
  if (heicRgbaFull && heicRgba640) {
    heicFull = await runRgbaBench(variant, numThreads, useFp16, heicRgbaFull, HEIC_W, HEIC_H, 2);
    heic640 = await runRgbaBench(variant, numThreads, useFp16, heicRgba640, HEIC_CAP_W, HEIC_CAP_H, 2);
  }

  // 3. Fresh instance for JPEG parity + N-iteration heap stability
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
  const jpeg13Totals = [];
  const jpeg13Decodes = [];
  const jpeg13SegResizes = [];
  const jpeg13SegExtracts = [];
  const jpeg13RegExtracts = [];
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
      jpeg13Totals.push(res.timings.total_ms);
      jpeg13Decodes.push(res.timings.decode_ms);
      jpeg13SegResizes.push(res.timings.seg_resize_ms);
      jpeg13SegExtracts.push(res.timings.seg_extract_ms);
      if (!fx.noWater) jpeg13RegExtracts.push(res.timings.reg_extract_ms);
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
  const avg = (arr) => (arr.length ? +(arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1) : null);

  const heicFullDiff = heicFull && !heicFull.noWater ? Math.abs(heicFull.score - HEIC_EXPECTED_SCORE) : null;
  const heic640Diff = heic640 && !heic640.noWater ? Math.abs(heic640.score - HEIC_EXPECTED_SCORE) : null;
  if (heicFull && heicFull.noWater) noWaterOk = false;
  if (heic640 && heic640.noWater) noWaterOk = false;
  if (heicFullDiff !== null && heicFullDiff > maxScoreDiff) maxScoreDiff = heicFullDiff;

  const heapGrowthAfterIter1 = heaps[heaps.length - 1] - heaps[0];
  const mallocGrowthAfterIter1 = mallocUsed[mallocUsed.length - 1] - mallocUsed[0];

  console.log(
    JSON.stringify({
      variant,
      numThreads,
      modelDir: path.basename(modelDir),
      compileMs: Math.round(compileMs),
      initMs: Math.round(initMs),
      readyHeapMiB: mib(readyStats.wasm_heap_bytes),
      readyMallocMiB: mib(readyStats.malloc_used_bytes),
      liveHeapMiB: live.heapMiB,
      liveMedianMs: live.medianMs,
      liveReal720HeapMiB: liveReal720 ? liveReal720.heapMiB : null,
      liveReal720Ms: liveReal720 ? liveReal720.medianMs : null,
      liveJitHeapMiB: liveJit448 ? liveJit448.heapMiB : null,
      liveJitKeyMs: liveJit448 ? liveJit448.keyMs : null,
      liveJitTrackMs: liveJit448 ? liveJit448.trackMs : null,
      liveJit12Ms: liveJit448 ? liveJit448.cadence12Ms : null,
      heicFullHeapMiB: heicFull ? heicFull.heapMiB : null,
      heicFullMs: heicFull ? heicFull.medianMs : null,
      heicFullDiff: heicFullDiff !== null ? +heicFullDiff.toFixed(6) : null,
      heic640HeapMiB: heic640 ? heic640.heapMiB : null,
      heic640Ms: heic640 ? heic640.medianMs : null,
      heic640Diff: heic640Diff !== null ? +heic640Diff.toFixed(6) : null,
      segBlobPeakMiB: mib(live.memory.seg_blob_peak_bytes || 0),
      segWsPeakMiB: mib(live.memory.seg_ws_peak_bytes || 0),
      jpegIter1HeapMiB: mib(heaps[0]),
      jpegMedianMs: +totals.slice().sort((a, b) => a - b)[Math.floor(totals.length / 2)].toFixed(1),
      jpeg13AvgMs: avg(jpeg13Totals),
      jpeg13DecodeMs: avg(jpeg13Decodes),
      jpeg13SegResizeMs: avg(jpeg13SegResizes),
      jpeg13SegMs: avg(jpeg13SegExtracts),
      jpeg13RegMs: avg(jpeg13RegExtracts),
      heapGrowthAfterIter1Bytes: heapGrowthAfterIter1,
      mallocGrowthAfterIter1Bytes: mallocGrowthAfterIter1,
      maxScoreDiff: +maxScoreDiff.toFixed(6),
      noWaterOk,
    }),
  );

  mod._swm_dispose();
  if (!allowDrift && maxScoreDiff > 0.01) {
    throw new Error(`Score drift > 0.01 for ${variant}: maxScoreDiff=${maxScoreDiff} ${JSON.stringify(fixtureResults)}`);
  }
  if (!allowDrift && !noWaterOk) {
    throw new Error(`no_water mismatch for ${variant}: ${JSON.stringify(fixtureResults)}`);
  }
  if (heapGrowthAfterIter1 !== 0 || live.heapGrowthBytes !== 0 || (liveReal720 && liveReal720.heapGrowthBytes !== 0) || (liveJit448 && liveJit448.heapGrowthBytes !== 0)) {
    throw new Error(`Heap grew after iter 1 for ${variant}: jpeg=+${heapGrowthAfterIter1} live=+${live.heapGrowthBytes}`);
  }
  if (mallocGrowthAfterIter1 > 4096) {
    throw new Error(`Malloc leak detected for ${variant}: +${mallocGrowthAfterIter1} bytes`);
  }
}

await testVariant("st", 1, false, skipMulti ? 3 : 10);
await testVariant("mt", 4, false, skipMulti ? 3 : 10);
console.log("ALL WASM PARITY AND HEAP STABILITY TESTS PASSED");
process.exit(0);
