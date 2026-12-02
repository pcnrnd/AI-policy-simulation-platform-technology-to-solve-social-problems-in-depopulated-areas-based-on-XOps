// 데이터 분포 변화 시각화 — 같은 구간·같은 값의 선 2개 검사 (vitest 미도입 → node 직접 실행).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { driftLineData } from "./driftChart.js";
import { compactRangeLabel } from "./realSimulation.js";

const here = dirname(fileURLToPath(import.meta.url));
const read = (...p) => readFileSync(join(here, "..", ...p), "utf-8");
const seed = JSON.parse(read("assets", "mock_data.json")).drift_distribution;

const check = (input, injected) => {
  const data = driftLineData({ ...input, injected });
  assert.deepEqual(data.labels, input.buckets.map(compactRangeLabel), "구간 라벨은 기존 축약 규칙 그대로");
  assert.equal(data.datasets.length, 2);
  const [ref, cur] = data.datasets;
  assert.equal(ref.data, input.reference, "참조 값 배열을 바꾸지 않고 그대로 넘긴다");
  assert.equal(cur.data, input.current, "유입 값 배열을 바꾸지 않고 그대로 넘긴다");
  assert.deepEqual([ref.label, cur.label], ["참조 분포", "실시간 유입 데이터 분포"]);
  for (const ds of data.datasets) {
    assert.equal(ds.fill, false);
    assert.equal(ds.tension, 0);
    assert.equal("borderRadius" in ds, false);
  }
  assert.equal(ref.borderColor, "rgba(59, 130, 246, 1)");
  assert.equal(cur.borderColor, injected ? "rgba(239, 68, 68, 1)" : "rgba(16, 185, 129, 1)");
  return data;
};

// 실측 10구간
const ten = { buckets: Array.from({ length: 10 }, (_, i) => [i * 10, (i + 1) * 10]).map(([a, b]) => `${a}~${b}`),
  reference: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], current: [10, 9, 8, 7, 6, 5, 4, 3, 2, 1] };
assert.equal(check(ten, false).labels.length, 10);
// 시연 대체값 7구간(mock_data)
assert.equal(seed.buckets.length, 7);
assert.equal(check({ buckets: seed.buckets, reference: seed.reference, current: seed.current_drifted }, true).labels.length, 7);
// 실측 없음 → 빈 선(축만)
assert.equal(check({ buckets: [], reference: [], current: [] }, false).labels.length, 0);

// 화면: 선 차트로 그리고 막대는 쓰지 않는다. 데이터는 이 함수 하나에서 만든다.
const page = read("pages", "MonitorPage.jsx");
assert.match(page, /<Line data=\{driftData\} options=\{AXIS_OPTS\} \/>/);
assert.doesNotMatch(page, /<Bar data=\{driftData\}/);
assert.match(page, /driftLineData\(\{/);
console.log("driftChart: 10구간·7구간·실측 없음 값 그대로 선 2개·색·막대 없음 PASS");
