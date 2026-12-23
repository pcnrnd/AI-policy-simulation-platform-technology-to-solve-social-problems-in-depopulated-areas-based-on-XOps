// 시뮬레이터 ③ 시설 추가 → ④ 추천 후보 검사 (vitest 미도입 → node 직접 실행).
// 계산 검사는 실명 지역 시드 통계와 독립된 합성 지역 통계로 한다(공표 통계 값을 시험 기대값에 쓰지 않는다).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { facilityRows, optionCandidates, scaleGrade } from "./facilityRecommendation.js";
import {
  ADDABLE_TYPES, ADD_LOCK_TEXT, FACILITY_TYPE_COLORS, SCALE_GRADES, addFacilityLock, addedFacility, addedPopupHtml, defaultGrade,
  facilityColor, pickableItems, recoMarkerBorder, recoMarkerClick, recoSelectedOf
} from "./facilityAdd.js";
import { CHART_ITEMS, overviewRows, stageWord } from "./recoText.js";
import { RISK_GRADES } from "./riskGrade.js";
import { DENSITY_LEGEND } from "./geo.js";

const here = dirname(fileURLToPath(import.meta.url));
const read = (...path) => readFileSync(join(here, "..", ...path), "utf-8");
const seed = JSON.parse(read("assets", "mock_data.json"));
const conversion = { ...seed.conversion, regions: {
  namwon: { stay_monthly: 250000, inflow_total: 6000, inflow_external: 3000, persons_per_household: 2 },
  shinan: { stay_monthly: 150000, inflow_total: 7500, inflow_external: 7000, persons_per_household: 2 }
} };
const rules = conversion.synthetic.rules;
const rowsWith = (added) => facilityRows("namwon", [...seed.facilities, ...added], [], {}, conversion);
const at = { lat: 35.41, lng: 127.37 };

// ── 유형 8종·규모 3단계: 모두 기존 계산 규칙이 있다(새 가정값 없음) ──
assert.equal(ADDABLE_TYPES.length, 8);
assert.deepEqual(SCALE_GRADES, ["소형", "중형", "대형"]);
const fallbackText = optionCandidates({ type: "규칙 없는 유형" })[0].text;
for (const type of ADDABLE_TYPES) {
  assert.notEqual(optionCandidates({ type, stage: "계획" })[0].text, fallbackText, `${type}: 전환 방안 규칙 있음`);
  assert.ok(SCALE_GRADES.includes(defaultGrade(type, rules)), `${type}: 기본 규모`);
}

// ── 추가 시설 레코드: 계획 단계·"<유형> 추가 N"·등급 대표 면적(기존 등급 판정과 같은 등급) ──
const first = addedFacility({ type: "임대주택", grade: "중형", ...at, regionId: "namwon", existing: [] }, rules);
assert.equal(first.name, "임대주택 추가 1");
assert.equal(first.stage, "계획");
assert.equal(first.region_id, "namwon");
assert.equal(first.lat, at.lat);
assert.equal(first.lng, at.lng);
assert.equal(first.added, true);
for (const grade of SCALE_GRADES) {
  const f = addedFacility({ type: "교육", grade, ...at, regionId: "namwon", existing: [] }, rules);
  assert.equal(scaleGrade(f, rules), grade, `${grade}: 기존 등급 판정과 같음`);
}
const second = addedFacility({ type: "임대주택", grade: "소형", ...at, regionId: "namwon", existing: [first] }, rules);
assert.equal(second.name, "임대주택 추가 2");
assert.notEqual(second.id, first.id);
// 1을 지운 뒤에도 이름·id가 겹치지 않는다(가장 큰 번호 + 1)
assert.equal(addedFacility({ type: "임대주택", grade: "중형", ...at, regionId: "namwon", existing: [second] }, rules).name, "임대주택 추가 3");
// 유형마다 번호를 따로 센다
assert.equal(addedFacility({ type: "스마트팜", grade: "중형", ...at, regionId: "namwon", existing: [first, second] }, rules).name, "스마트팜 추가 1");

// ── ④ 계산: 추가 시설이 없으면 기존 결과 그대로, 있으면 같은 규칙으로 후보·순위·효과를 받는다 ──
const base = rowsWith([]);
assert.deepEqual(base, facilityRows("namwon", seed.facilities, [], {}, conversion));
const one = rowsWith([first]);
assert.equal(one.length, base.length + 1);
const row = one.find((r) => r.id === first.id);
assert.ok(row.options?.length >= 2, "전환 방안 후보");
assert.ok(Number.isFinite(row.index) && row.rank >= 1, "추천 지수·순위");
assert.ok(row.options.some((o) => o.chosen), "고른 방안");
assert.ok(row.util >= 0 && row.util <= 10, "계획 단계 현재 사용률 범위");
assert.deepEqual(one.map((r) => r.rank), one.map((_, i) => i + 1));
// 다른 지역에 둔 추가 시설은 이 지역 후보가 아니다
const elsewhere = addedFacility({ type: "문화관광", grade: "대형", lat: 34.8, lng: 126.1, regionId: "shinan", existing: [] }, rules);
assert.equal(rowsWith([elsewhere]).length, base.length);

// ── 6위 아래 추가 시설도 바로 열린다(기존 시설은 1~5순위만 그대로) ──
const many = ["폐교 활용", "신재생", "정원수", "임대주택"].map((type, k) =>
  addedFacility({ type, grade: "소형", lat: 35.4 + k / 100, lng: 127.3, regionId: "namwon", existing: [] }, rules));
const items = rowsWith(many);
const lowAdded = items.find((r) => r.facility.added && r.rank > CHART_ITEMS);
assert.ok(lowAdded, "6위 아래 추가 시설이 있는 시험 조건");
assert.equal(recoSelectedOf(items, lowAdded.id)?.id, lowAdded.id);
const lowSeed = items.find((r) => !r.facility.added && r.rank > CHART_ITEMS);
if (lowSeed) assert.equal(recoSelectedOf(items, lowSeed.id)?.id, items[0].id);
assert.equal(recoSelectedOf(items, null)?.id, items[0].id);
assert.equal(recoSelectedOf([], "x"), null);
// 지도 추천 표시: 1~5순위 + 추가 시설 전부
const onMap = pickableItems(items).map((r) => r.id);
assert.ok(onMap.includes(lowAdded.id));
assert.deepEqual(onMap.filter((id) => !items.find((r) => r.id === id).facility.added), items.filter((r) => !r.facility.added && r.rank <= CHART_ITEMS).map((r) => r.id));

// ── ④ 문구: 계획 단계·위치·규모는 사용자 입력으로 보인다 ──
assert.equal(stageWord(first), "계획");
assert.deepEqual(overviewRows(row).slice(0, 2).map(([, v]) => v), ["지도에서 선택한 위치", "계획 · 중형"]);

// ── 실데이터 표시: 입력 잠금 + 행동 안내 한 줄 ──
assert.equal(ADD_LOCK_TEXT, "시설을 추가하려면 설정에서 '데모 데이터 표시'를 켜세요.");
assert.equal(addFacilityLock(true), null);
assert.equal(addFacilityLock(false), ADD_LOCK_TEXT);

// ── 유형 색: 8종 모두 서로 다른 색, 위험등급·인구밀도 색과 겹치지 않음, 지도 표식·범례·팝업이 같은 함수 ──
const colors = ADDABLE_TYPES.map((t) => FACILITY_TYPE_COLORS[t]);
assert.ok(colors.every((c) => /^#[0-9a-f]{6}$/.test(c)), "8종 색 정의");
assert.equal(new Set(colors).size, 8);
const taken = new Set([...RISK_GRADES.map((g) => g.markerColor), ...DENSITY_LEGEND.map((d) => d.color)]);
assert.ok(colors.every((c) => !taken.has(c)), "다른 지도 층 색과 겹치지 않음");
for (const t of ADDABLE_TYPES) assert.equal(facilityColor(t), FACILITY_TYPE_COLORS[t]);
assert.ok(!colors.includes(facilityColor("규칙 없는 유형")));
const mapSource = read("components", "SimulatorMap.jsx");
assert.ok(!/FACILITY_COLORS\s*=/.test(mapSource), "지도 안에 따로 둔 색표 없음");
assert.ok(mapSource.includes("facilityColor("), "표식·범례가 공통 색 함수 사용");
assert.ok(mapSource.includes("시설·추천 순위"), "레이어 체크 이름");
assert.ok(!mapSource.includes("관리자에게") && !mapSource.includes("공개 지도 타일로 표시 중"), "지도 인증키 안내 문단 없음");

// ── 지도 순위 표식: 추가 시설은 유형 색 테두리, 누르면 ④ 선택 + 3줄 팝업. 기존 시설은 선택만(바뀌지 않음) ──
const addedRow = items.find((r) => r.facility.added);
const seedRow = items.find((r) => !r.facility.added);
assert.equal(recoMarkerBorder(addedRow), facilityColor(addedRow.type));
assert.equal(recoMarkerBorder(seedRow), null);
const clicks = (row) => {
  const log = { picked: [], popups: [] };
  recoMarkerClick(row, { onPick: (id) => log.picked.push(id), openPopup: (at, html) => log.popups.push({ at, html }) });
  return log;
};
const onAdded = clicks(addedRow);
assert.deepEqual(onAdded.picked, [addedRow.id]);
assert.equal(onAdded.popups.length, 1);
assert.deepEqual(onAdded.popups[0].at, [addedRow.facility.lat, addedRow.facility.lng]);
assert.equal(onAdded.popups[0].html, addedPopupHtml(addedRow.facility));
for (const text of [addedRow.facility.name, `시설 유형: <strong>${addedRow.type}</strong>`, "계획 · 소형"]) assert.ok(onAdded.popups[0].html.includes(text), text);
assert.equal(addedPopupHtml({ ...addedRow.facility, name: "<b>" }).includes("<b>"), false, "이름 이스케이프");
const onSeed = clicks(seedRow);
assert.deepEqual(onSeed, { picked: [seedRow.id], popups: [] });
assert.ok(mapSource.includes("recoMarkerClick(") && mapSource.includes("recoMarkerBorder("), "지도 순위 표식이 공통 함수 사용");
assert.ok(mapSource.includes("addedPopupHtml("), "시설 층 팝업과 같은 마크업");

// 지도 왼쪽 패널은 지도 안(아래 출처 아이콘 위)에 맞춘다 — 지도 높이 480px(1200px 이하)에서도 넘치지 않게.
const css = read("styles", "simulator.css");
const panelRule = css.match(/\.map-float-tl\s*\{([^}]*)\}/)[1];
assert.match(panelRule, /max-height:\s*calc\(100% - \d+px\)/, "패널 높이 상한");
assert.match(panelRule, /overflow-y:\s*auto/);

console.log("facilityAdd ok");
