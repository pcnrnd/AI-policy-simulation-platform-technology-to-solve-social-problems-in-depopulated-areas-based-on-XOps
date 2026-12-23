// 시·군·구 경계로 자른 격자 검사 (vitest 미도입 → node 직접 실행).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { boundaryGrid, clipRing, gridDensity, ringAreaKm2, scaleToPopulation } from "./regionGrid.js";
import { ANALYSIS_ALL, accessSummary, radiusKmOf } from "./accessGap.js";

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} ≉ ${b}`);
const box = [[0, 0], [1, 1]]; // [[남, 서], [북, 동]]

// ── 사각 칸 자르기: 오목한 해안이 칸을 둘로 가르면 조각 2개(면적은 두 조각의 합) ──
// U자 땅([경도, 위도]): x -0.5~1.5, y -1~1에서 가운데 만(x 0.1~0.9, y -0.4 위)이 파였다.
// 칸(경도 -0.2~1.2, 위도 0~0.8)은 만에 가로막혀 왼쪽(x -0.2~0.1)·오른쪽(x 0.9~1.2) 두 조각이 된다.
const comb = [[0, 0], [1, 0], [1, 1], [0.7, 1], [0.7, 0.3], [0.3, 0.3], [0.3, 1], [0, 1], [0, 0]].map(([x, y]) => [x * 2 - 0.5, y * 2 - 1]);
const cell = [[0, -0.2], [0.8, 1.2]];
const split = clipRing(comb, cell);
assert.equal(split.length, 2, "U자 해안이 칸을 둘로 가르면 조각 2개");
const planar = (ring) => Math.abs(ring.reduce((s, [x1, y1], k) => { const [x2, y2] = ring[(k + 1) % ring.length]; return s + x1 * y2 - x2 * y1; }, 0)) / 2;
near(split.map(planar).sort((a, b) => a - b).reduce((s, a) => s + a, 0), 0.3 * 0.8 * 2, 1e-9);

// ── 칸 안에 통째로 든 작은 섬은 그대로 한 조각 ──
const islet = [[0.4, 0.4], [0.45, 0.4], [0.45, 0.45], [0.4, 0.45], [0.4, 0.4]];
assert.equal(clipRing(islet, box).length, 1);
// ── 칸을 통째로 덮는 땅은 칸 사각형 한 조각 ──
const cover = clipRing([[-1, -1], [2, -1], [2, 2], [-1, 2], [-1, -1]], box);
assert.equal(cover.length, 1);
assert.equal(cover[0].length, 4);
// ── 칸과 떨어진 땅은 조각 없음 ──
assert.equal(clipRing([[3, 3], [4, 3], [4, 4], [3, 3]], box).length, 0);
// 시계 방향 고리도 같은 결과
assert.equal(clipRing([...comb].reverse(), cell).length, 2);

// ── 경계 격자: 섬 둘(떨어진 다각형)·구멍·바다 칸 ──
const region = { id: "shinan", name: "신안군", population: 41858, riskIndex: 0.122 };
const sq = (x, y, s) => [[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]];
const twoIslands = { type: "MultiPolygon", coordinates: [[sq(126.0, 34.8, 0.2)], [[...sq(126.6, 34.8, 0.2)]]] };
const grid = boundaryGrid(region, twoIslands, 16);
assert.ok(grid.length > 0);
const west = grid.filter((c) => c.point.lng < 126.3), east = grid.filter((c) => c.point.lng > 126.5);
assert.ok(west.length > 0 && east.length > 0, "두 섬 모두 칸이 생긴다");
assert.equal(grid.filter((c) => c.point.lng > 126.21 && c.point.lng < 126.59).length, 0, "바다만 덮는 칸은 빠진다");
// 칸 ID는 지역·행·열로 정해지고 겹치지 않는다
assert.equal(new Set(grid.map((c) => c.gridId)).size, grid.length);
assert.ok(grid.every((c) => /^SHINAN-G\d+-\d+$/.test(c.gridId)));
// 조각 면적 합 = 섬 면적 합(바다 칸 없음, 자르기 손실 없음)
const islandKm2 = ringAreaKm2(sq(126.0, 34.8, 0.2)) + ringAreaKm2(sq(126.6, 34.8, 0.2));
near(grid.reduce((s, c) => s + c.areaKm2, 0), islandKm2, islandKm2 * 0.01);
// 대표점은 자른 땅 조각 안
for (const c of grid) assert.ok(c.parts.some((p) => insidePart(c.point, p)), `${c.gridId} 대표점이 땅 밖`);

// 구멍: 가운데 호수가 있는 섬 — 구멍이 걸친 칸은 면적이 줄고 구멍 고리를 함께 가진다
const lake = { type: "Polygon", coordinates: [sq(126.0, 34.8, 0.4), [...sq(126.1, 34.9, 0.2)].reverse()] };
const lakeGrid = boundaryGrid(region, lake, 16);
const full = ringAreaKm2(sq(126.0, 34.8, 0.4)), hole = ringAreaKm2(sq(126.1, 34.9, 0.2));
near(lakeGrid.reduce((s, c) => s + c.areaKm2, 0), full - hole, full * 0.01);
assert.ok(lakeGrid.some((c) => c.parts.some((p) => p.length > 1)), "구멍 고리를 가진 조각이 있다");
assert.equal(lakeGrid.filter((c) => c.point.lng > 126.12 && c.point.lng < 126.28 && c.point.lat > 34.92 && c.point.lat < 35.08).length, 0,
  "호수만 덮는 칸은 빠진다");

// 작은 섬: 칸 하나 안에 통째로 든 섬도 칸으로 남는다(칸 중심 검사를 쓰지 않음)
const withIslet = { type: "MultiPolygon", coordinates: [[sq(126.0, 34.8, 0.4)], [sq(126.395, 34.405, 0.004)]] };
const isletGrid = boundaryGrid(region, withIslet, 16);
assert.ok(isletGrid.some((c) => c.point.lat < 34.42), "작은 섬 칸이 남는다");

// 같은 입력이면 같은 결과(지도·상세표·판정이 한 결과를 나눠 쓴다)
assert.deepEqual(boundaryGrid(region, twoIslands, 16), grid);

// ── 합성 밀도: 3×3이면 옛 식(buildRegionGrid)과 같은 값 ──
const namwon = { id: "namwon", population: 74272, riskIndex: 0.204 };
const oldDensity = (r, i, j, size = 3) => {
  const base = (r.population / 1000) * (1 - r.riskIndex) * 2.2;
  const dist = Math.abs(i - (size - 1) / 2) + Math.abs(j - (size - 1) / 2);
  return Math.max(5, Math.round(base * (1.1 - dist * 0.18 + ((i * size + j) % 3) * 0.05)));
};
for (let i = 0; i < 3; i += 1) for (let j = 0; j < 3; j += 1) assert.equal(gridDensity(namwon, i, j, 3, 3), oldDensity(namwon, i, j));
assert.equal(gridDensity(namwon, 0, 0, 1, 1), oldDensity(namwon, 0, 0, 1)); // 한 칸

// ── 지도·상세표가 같은 격자를 쓴다(따로 만드는 3×3 격자 없음) ──
const here = dirname(fileURLToPath(import.meta.url));
const map = readFileSync(join(here, "..", "components", "SimulatorMap.jsx"), "utf-8");
assert.doesNotMatch(map, /buildRegionGrid|L\.rectangle\(cell/);
assert.match(map, /L\.polygon\(cell\.parts/);
assert.match(map, /usePager\(allowSeed \? grids\[currentRegion\.id\] \?\? \[\] : \[\], undefined, currentRegion\.id\)/);
assert.doesNotMatch(readFileSync(join(here, "geo.js"), "utf-8"), /buildRegionGrid/);

function insidePart(pt, rings) {
  const inRing = (ring) => {
    let inside = false;
    for (let a = 0, b = ring.length - 1; a < ring.length; b = a, a += 1) {
      const [ya, xa] = ring[a], [yb, xb] = ring[b];
      if (ya > pt.lat !== yb > pt.lat && pt.lng < ((xb - xa) * (pt.lat - ya)) / (yb - ya) + xa) inside = !inside;
    }
    return inside;
  };
  return inRing(rings[0]) && !rings.slice(1).some(inRing);
}

// ── 지역 인구 맞춤(v1.10 보정 2): 칸 인구 합 = 시연 자료 지역 인구, 칸별 분포 비율은 그대로 ──
// 비율 = 지역 인구 ÷ 전체 격자 조각 인구 합을 모든 칸의 밀도·인구에 곱한다. 반올림은 표시할 때만.
const raw = [{ gridId: "A", density: 10, areaKm2: 2, population: 20 }, { gridId: "B", density: 30, areaKm2: 1, population: 30 }];
const scaled = scaleToPopulation(raw, 100);
assert.deepEqual(scaled.map((c) => [c.density, c.population]), [[20, 40], [60, 60]]);
assert.equal(raw[0].population, 20, "원본 칸은 바꾸지 않는다");
near(scaled[0].population / scaled[1].population, raw[0].population / raw[1].population, 1e-12);
assert.deepEqual(scaleToPopulation(raw, undefined), raw, "지역 인구가 없으면 그대로");
assert.deepEqual(scaleToPopulation([], 100), [], "칸이 없으면 빈 결과");
const regions = JSON.parse(readFileSync(join(dirname(fileURLToPath(import.meta.url)), "..", "assets", "mock_data.json"), "utf-8")).regions;
const fixtures = {
  namwon: { type: "Polygon", coordinates: [sq(127.2, 35.3, 0.45), [...sq(127.3, 35.4, 0.1)].reverse()] },
  shinan: { type: "MultiPolygon", coordinates: [[sq(126.0, 34.8, 0.2)], [sq(126.6, 34.8, 0.2)], [sq(126.395, 34.405, 0.004)]] }
};
for (const [id, geometry] of Object.entries(fixtures)) {
  const r = regions.find((x) => x.id === id);
  const g = boundaryGrid(r, geometry, 16);
  const total = g.reduce((sum, c) => sum + c.population, 0);
  near(total, r.population, r.population * 1e-9);
  for (const c of g) near(c.population, c.density * c.areaKm2, 1e-6);
  const facility = { id: "f", type: "임대주택", lat: g[0].point.lat, lng: g[0].point.lng };
  for (const facilities of [[], [facility]]) {
    const outside = accessSummary(g, facilities, radiusKmOf(r), ANALYSIS_ALL).outsidePop;
    assert.ok(outside <= r.population * (1 + 1e-9), `${id} 기준 거리 밖 인구 ${outside} ≤ 지역 인구 ${r.population}`);
  }
  // 분포 비율: 칸 밀도 ÷ 합성 밀도(맞추기 전)가 모든 칸에서 같다
  const rows = Math.max(...g.map((c) => c.row)) + 1, cols = Math.max(...g.map((c) => c.col)) + 1;
  const ratios = g.map((c) => c.density / gridDensity(r, c.row, c.col, rows, cols));
  for (const k of ratios) near(k, ratios[0], 1e-9);
}
// 지도 팝업·상세 목록은 같은 조정값을 반올림해서만 보인다
const mapSrc = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "..", "components", "SimulatorMap.jsx"), "utf-8");
assert.match(mapSrc, /fillColor: densityColor\(cell\.density\)/);
assert.equal((mapSrc.match(/Math\.round\(cell\.density\)/g) ?? []).length, 2);
assert.doesNotMatch(mapSrc, /\$\{cell\.density\}|\{cell\.density\}명/);

console.log("regionGrid: 오목 해안 두 조각·작은 섬·덮는 땅·떨어진 땅·두 섬·구멍·ID·면적·대표점·옛 밀도 식·지역 인구 맞춤·지도/상세표 공유 PASS");
