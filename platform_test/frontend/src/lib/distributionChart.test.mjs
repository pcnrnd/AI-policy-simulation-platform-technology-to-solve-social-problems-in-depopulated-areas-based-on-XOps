import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { showDistributionChart, distributionPoints, populationTick, REGION_CODES } from "./distributionChart.js";

const readJson = (name) => JSON.parse(readFileSync(new URL(`../assets/${name}`, import.meta.url), "utf8"));
const seed = readJson("mock_data.json");
const national = readJson("national_regions.json");
const source = { riskIndex: "source", population: "source" };
const data = { regions: [{ id: "a", basis: source }] };
const nat = { basis: source, regions: [{ name: "가", riskIndex: 0.3, population: 10000 }] };

// 표시 조건 — 데모: 요인분석 완료 뒤에만
assert.equal(showDistributionChart({ demo: true, analysisDone: false, data, national: nat }), false);
assert.equal(showDistributionChart({ demo: true, analysisDone: true, data, national: nat }), true);
// 실데이터: 요인분석과 무관하게 공표 통계면 그린다
assert.equal(showDistributionChart({ demo: false, analysisDone: false, data, national: nat }), true);
assert.equal(showDistributionChart({ demo: false, analysisDone: false, data: seed, national }), true);
// 실데이터: 전국 목록의 basis를 확인한다(하나라도 공표 통계가 아니거나 목록이 비면 그리지 않는다)
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data, national: { ...nat, basis: { ...source, population: "estimate" } } }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data, national: { ...nat, basis: undefined } }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data, national: { ...nat, regions: [] } }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data, national: undefined }), false);
// 실데이터: 시뮬레이션 지역 값이 공표 통계가 아니어도 그리지 않는다
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data: { regions: [{ id: "a", basis: { riskIndex: "source" } }] }, national: nat }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data: { regions: [] }, national: nat }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data: undefined, national: nat }), false);

// 전국 목록: 공표 통계, 코드·이름 중복 없음, 시드 시뮬레이션 지역 값과 같음
assert.deepEqual(national.basis, source);
assert.deepEqual(national.periods, { riskIndex: "2025-06", population: "2025-12" });
assert.deepEqual(national.sources.map((s) => s.fields), [["riskIndex"], ["population"]]);
assert.ok(national.regions.length >= 226, `전국 시·군·구 ${national.regions.length}곳`);
assert.equal(new Set(national.regions.map((r) => r.code)).size, national.regions.length);
assert.equal(new Set(national.regions.map((r) => r.name)).size, national.regions.length);
for (const r of national.regions) {
  assert.ok(r.riskIndex > 0 && Number.isInteger(Math.round(r.riskIndex * 1000)), r.name);
  assert.ok(Number.isInteger(r.population) && r.population > 0, r.name);
}
assert.deepEqual(Object.keys(REGION_CODES).sort(), seed.regions.map((r) => r.id).sort());
for (const region of seed.regions) {
  const row = national.regions.find((r) => r.code === REGION_CODES[region.id]);
  assert.ok(row, `${region.name} 전국 목록에 있음`);
  assert.equal(row.name, region.name);
  assert.equal(row.riskIndex, region.riskIndex);
  assert.equal(row.population, region.population);
}

// 남원·신안을 번갈아 골라도 파란 점 1개, 회색 점 = 전체 − 1, 전체 수 일정
const total = national.regions.length;
for (const region of [...seed.regions, ...seed.regions]) {
  const d = distributionPoints(national, region);
  assert.equal(d.total, total);
  assert.equal(d.others.length, total - 1);
  assert.equal(d.others.some((r) => r.code === REGION_CODES[region.id]), false);
  assert.equal(d.current, region);
  // 순위는 같은 목록(회색 + 파랑)에서 계산
  const all = [...d.others, d.current];
  assert.equal(d.riskRank, all.filter((r) => r.riskIndex < region.riskIndex).length + 1);
  assert.equal(d.populationRank, all.filter((r) => r.population > region.population).length + 1);
  assert.ok(d.riskRank >= 1 && d.riskRank <= total && d.populationRank >= 1 && d.populationRank <= total);
}
// 이름 표기가 달라도 코드가 같으면 같은 지역: 파랑 1개, 회색 = 전체 − 1(예: 신안군의 2025년 이름)
const renamed = { ...seed.regions.find((r) => r.id === "shinan"), name: "전라남도 신안군" };
const byCode = distributionPoints(national, renamed);
assert.deepEqual([byCode.total, byCode.others.length], [total, total - 1]);
assert.equal(byCode.others.some((r) => r.code === "46910"), false);
// 화면 순위 값: 남원 65·152번째, 신안 18·185번째(229곳)
const ranks = (id) => { const d = distributionPoints(national, seed.regions.find((r) => r.id === id)); return [d.total, d.riskRank, d.populationRank]; };
assert.deepEqual(ranks("namwon"), [229, 65, 152]);
assert.deepEqual(ranks("shinan"), [229, 18, 185]);
assert.deepEqual([byCode.riskRank, byCode.populationRank], [18, 185]);
// 목록에 없는 지역도 파랑 1개로 더해 센다
const outside = distributionPoints(nat, { name: "나", riskIndex: 0.1, population: 5000 });
assert.deepEqual([outside.total, outside.others.length, outside.riskRank, outside.populationRank], [2, 1, 1, 2]);

// 로그 인구 축 눈금은 명수로
assert.deepEqual([1000, 10000, 100000, 1000000, 10000000].map(populationTick), ["1,000", "1만", "10만", "100만", "1000만"]);
assert.deepEqual([2000, 30000, 500000].map(populationTick), ["", "", ""]);

console.log("distributionChart ok");
