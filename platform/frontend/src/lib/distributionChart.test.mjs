import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { showDistributionChart } from "./distributionChart.js";

const seed = JSON.parse(readFileSync(new URL("../assets/mock_data.json", import.meta.url), "utf8"));
const source = { riskIndex: "source", population: "source" };
const data = { benchmark_basis: { basis: source }, regions: [{ id: "a", basis: source }] };

// 데모: 요인분석 완료 뒤에만
assert.equal(showDistributionChart({ demo: true, analysisDone: false, data }), false);
assert.equal(showDistributionChart({ demo: true, analysisDone: true, data }), true);
// 실데이터: 요인분석과 무관하게 공표 통계면 그린다
assert.equal(showDistributionChart({ demo: false, analysisDone: false, data }), true);
assert.equal(showDistributionChart({ demo: false, analysisDone: false, data: seed }), true);
// 실데이터: 점 값 중 하나라도 공표 통계가 아니면 그리지 않는다
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data: { ...data, benchmark_basis: { basis: { ...source, population: "estimate" } } } }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data: { ...data, regions: [{ id: "a", basis: { riskIndex: "source" } }] } }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data: { benchmark_basis: { basis: source }, regions: [] } }), false);
assert.equal(showDistributionChart({ demo: false, analysisDone: true, data: undefined }), false);

console.log("distributionChart ok");
