// 접근 거리 부족 격자·처음과 지금 비교 검사 (vitest 미도입 → node 직접 실행).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  ANALYSIS_ALL, MIN_TARGET_POP, accessCompare, accessSummary, compareRows, convertHint, convertTargets, convertTypes, distanceKm,
  radiusKmOf, scenarioFacilities
} from "./accessGap.js";

// 거리: 위도 평균 코사인 보정 평면 근사(SW 프로그램 spatial.js와 같은 식)
assert.equal(distanceKm({ lat: 35, lng: 127 }, { lat: 35, lng: 127 }), 0);
assert.ok(Math.abs(distanceKm({ lat: 35, lng: 127 }, { lat: 35.1, lng: 127 }) - 11.057) < 1e-3);
assert.ok(Math.abs(distanceKm({ lat: 35, lng: 127 }, { lat: 35, lng: 127.1 }) - 11.132 * Math.cos((35 * Math.PI) / 180)) < 1e-3);

// 기준 거리: 시 3km, 군 5km
assert.equal(radiusKmOf({ name: "전북특별자치도 남원시" }), 3);
assert.equal(radiusKmOf({ name: "전라남도 신안군" }), 5);

// 위도 1도 = 110.57km. 칸 대표점을 시설에서 위도로 떨어뜨려 거리를 정확히 맞춘다.
const KM = 1 / 110.57;
const at = (km) => ({ lat: 35 + km * KM, lng: 127 });
const cell = (id, km, pop) => ({ gridId: id, point: at(km), population: pop });
const fac = (id, type, km = 0) => ({ id, type, ...at(km) });

// ── 판정 규칙: 기준 거리와 같은 칸은 밖이 아님, 거리 밖 인구는 20명 미만 칸도 합산, 부족 칸은 20명 이상만 ──
const cells = [cell("A", 1, 100), cell("B", 3, 50), cell("C", 4, 10), cell("D", 6, 40), cell("E", 8, MIN_TARGET_POP)];
const base = [fac("f1", "교육")];
const s = accessSummary(cells, base, 3, ANALYSIS_ALL);
assert.equal(s.outsidePop, 10 + 40 + 20, "3km 정확히(B)는 밖이 아니고, 20명 미만(C)도 밖 인구에 더한다");
assert.deepEqual(s.shortageIds, ["D", "E"], "부족 칸은 거리 밖이면서 20명 이상");
assert.equal(s.shortageCells, 2);
assert.ok(Math.abs(s.meanKm - (100 * 1 + 50 * 3 + 10 * 4 + 40 * 6 + 20 * 8) / 220) < 1e-9, "인구 가중 평균 거리");
// 대상 유형 시설이 0곳이면 평균 거리는 미산정(null), 모든 칸이 거리 밖
const none = accessSummary(cells, base, 3, "스마트팜");
assert.equal(none.meanKm, null);
assert.equal(none.outsidePop, 220);
assert.equal(none.shortageCells, 4);

// ── 시나리오: 처음 = 조작 0건, 추가·전환·되돌리기 ──
const region = [fac("f1", "교육", 0), fac("f2", "문화관광", 7)];
const added = [{ ...fac("a1", "교육", 6), added: true }];
const conv = [{ id: "c1", from: "f2", to: "교육" }];
assert.deepEqual(scenarioFacilities(region, [], []), region, "처음은 기존 시설 그대로");
// 추가: 거리 밖 칸(D·E)이 추가 시설 근처면 지표가 준다
const before = accessSummary(cells, scenarioFacilities(region, [], []), 3, "교육");
const afterAdd = accessSummary(cells, scenarioFacilities(region, added, []), 3, "교육");
assert.ok(afterAdd.outsidePop < before.outsidePop && afterAdd.shortageCells < before.shortageCells && afterAdd.meanKm < before.meanKm);
// 전환: 원래 시설을 빼고 같은 좌표에 새 유형을 넣는다
const converted = scenarioFacilities(region, [], conv);
assert.equal(converted.length, 2);
assert.equal(converted.find((f) => f.id === "f2"), undefined);
const nf = converted.find((f) => f.converted);
assert.deepEqual([nf.type, nf.lat, nf.lng, nf.from], ["교육", region[1].lat, region[1].lng, "f2"]);
// 전환 전후 양쪽 유형의 변화: 새 유형(교육)은 좋아지고, 원래 유형(문화관광)은 시설이 0곳이 되어 미산정
const eduBefore = accessSummary(cells, region, 3, "교육"), eduAfter = accessSummary(cells, converted, 3, "교육");
assert.ok(eduAfter.shortageCells < eduBefore.shortageCells);
const culBefore = accessSummary(cells, region, 3, "문화관광"), culAfter = accessSummary(cells, converted, 3, "문화관광");
assert.ok(culBefore.meanKm !== null && culAfter.meanKm === null);
assert.ok(culAfter.outsidePop > culBefore.outsidePop);
// 전체 시설 기준: 같은 좌표라 전환은 거리를 바꾸지 않는다
assert.deepEqual(accessSummary(cells, converted, 3, ANALYSIS_ALL), accessSummary(cells, region, 3, ANALYSIS_ALL));
// 되돌리기: 조작을 빼면 처음과 같다
assert.deepEqual(scenarioFacilities(region, [], conv.filter((c) => c.id !== "c1")), region);
assert.deepEqual(accessSummary(cells, scenarioFacilities(region, [], []), 3, "교육"), before);
// 전환 후보: 이미 전환한 시설은 다시 고르지 않는다
assert.deepEqual(convertTargets(region, conv).map((f) => f.id), ["f1"]);

// ── 비교 행: 처음·지금 값과 단위, 미산정 ──
const rows = compareRows(before, afterAdd, 3);
assert.deepEqual(rows.map((r) => r.label), ["3km 밖 인구", "부족 격자", "평균 거리"]);
assert.deepEqual(rows.map((r) => [r.before, r.after]), [[before.outsidePop, afterAdd.outsidePop], [before.shortageCells, afterAdd.shortageCells], [before.meanKm, afterAdd.meanKm]]);
assert.equal(compareRows(none, none, 5)[2].text(null), "미산정");
assert.equal(compareRows(none, none, 5)[0].label, "5km 밖 인구");

// ── 화면 연결: 두 모드 같은 구조, 실데이터는 잠금 안내 ──
const here = dirname(fileURLToPath(import.meta.url));
const read = (...p) => readFileSync(join(here, "..", ...p), "utf-8");
const dock = read("components", "SimulatorDock.jsx"), map = read("components", "SimulatorMap.jsx"), page = read("pages", "SimulatorPage.jsx");
assert.match(dock, /data-slot="sim\.dock\.facility-compare"/);
assert.match(dock, /처음과 지금/);
for (const word of ["전환", "되돌리기"]) assert.match(dock, new RegExp(`>\\s*(?:<i[^>]*><\\/i>\\s*)?${word}`));
assert.match(dock, /--accent-teal|is-now/);
assert.doesNotMatch(dock, /demo \?|mockDataVisible/, "독은 모드에 따라 구조를 나누지 않는다");
assert.match(map, /부족 격자/);
assert.match(map, /layerVis\.gap/);

// ── 처음과 지금 표 폭: 묶음 전체 폭을 쓰고 6자리 인구·거리 값이 두 열에서 겹치지 않는다(v1.10 촬영 보정 2) ──
// ⑦-3 예측 비교 카드의 `.sim-compare`(2칸 grid)와 이름이 겹쳐 표가 한 칸(144px)에 갇혔다 — 묶음은 자기 이름만 쓴다.
const styles = ["components.css", "simulator.css", "policy.css", "dataops.css"].map((f) => readFileSync(join(here, "..", "styles", f), "utf-8")).join("\n");
const rootClass = dock.match(/<div className="([^"]+)" data-slot="sim\.dock\.facility-compare">/)?.[1];
assert.ok(rootClass, "처음과 지금 묶음 바깥 요소");
for (const cls of rootClass.split(" ")) {
  const rules = styles.match(new RegExp(String.raw`\.${cls}\s*\{[^}]*\}`, "g")) ?? [];
  assert.equal(rules.length, 1, `.${cls} 규칙은 한 곳에서만 정의한다`);
  assert.doesNotMatch(rules[0], /display:\s*(grid|flex)/, `.${cls}는 표를 칸에 가두지 않는다`);
}
assert.notEqual(rootClass, "sim-compare", "⑦-3 예측 비교 카드와 다른 이름");
const tableRule = styles.match(/\.sim-compare-table\s*\{([^}]*)\}/)[1];
assert.match(tableRule, /width:\s*100%/);
assert.match(tableRule, /table-layout:\s*fixed/);
// 촬영 기준 묶음 폭 300px(1280x800). 지표 열 38%, 값 두 열이 나머지를 나눈다. 12px 글자: 숫자·영문 0.65em, 쉼표·점 0.3em, 한글 1em — 촬영에서 잰 '53,962명' 55.1px에 맞춘 값(이 식으로 54.6px).
const pct = Number(styles.match(/\.sim-compare-table tbody th\s*\{[^}]*width:\s*(\d+)%/)[1]);
const pad = Number(styles.match(/\.sim-compare-table th,\s*\.sim-compare-table td\s*\{[^}]*padding:\s*\d+px\s+(\d+)px/)[1]);
const valueCol = (300 * (1 - pct / 100)) / 2 - pad * 2;
const textWidth = (s) => [...s].reduce((w, ch) => w + 12 * (/[0-9a-z]/.test(ch) ? 0.65 : /[,.]/.test(ch) ? 0.3 : 1), 0);
const widest = [compareRows({ outsidePop: 123456, shortageCells: 123, meanKm: 123.4 }, { outsidePop: 123456, shortageCells: 123, meanKm: 123.4 }, 5)]
  .flatMap((rows) => rows.map((r) => r.text(r.before)));
assert.deepEqual(widest, ["123,456명", "123칸", "123.4km"], "숫자 형식은 그대로");
assert.ok(Math.abs(textWidth("53,962명") - 55.125) < 1, "촬영 측정값과 식이 맞는다");
for (const text of widest) assert.ok(textWidth(text) < valueCol, `${text}(${textWidth(text)}px)가 값 칸 ${valueCol}px 안에 든다`);
// ── 격자 준비 전·경계 조회 실패: 세 지표 모두 미산정, 계산을 마친 경우에만 0(v1.10 최종 검증 3) ──
const pending = accessCompare(null, region, scenarioFacilities(region, added, conv), 3, ANALYSIS_ALL);
assert.deepEqual(pending.rows.map((r) => [r.text(r.before), r.text(r.after)]), [["미산정", "미산정"], ["미산정", "미산정"], ["미산정", "미산정"]]);
assert.deepEqual(pending.after.shortageIds, [], "준비 전에는 부족 격자 층도 비운다");
const near = [cell("N1", 1, 30), cell("N2", 2, 40)];
const ready = accessCompare(near, region, region, 3, ANALYSIS_ALL);
assert.deepEqual(ready.rows.map((r) => r.text(r.before)), ["0명", "0칸", `${((30 * 1 + 40 * 2) / 70).toFixed(1)}km`], "계산을 마친 0은 0으로 보인다");
assert.deepEqual(accessCompare(cells, region, region, 3, "교육").after, accessSummary(cells, region, 3, "교육"));
assert.match(page, /accessCompare\(/);
assert.doesNotMatch(page, /regionGrids\[currentRegion\.id\]\s*\?\?\s*NO_CELLS\s*;/, "격자가 없을 때 빈 격자로 0을 계산하지 않는다");

// ── 전환 유형: 지금 유형은 고를 수 없고, 전환 처리에서도 막는다(v1.10 최종 검증 4) ──
const TYPES = ["문화관광", "교육", "임대주택"];
assert.deepEqual(convertTypes(TYPES, { type: "문화관광" }), ["교육", "임대주택"]);
assert.deepEqual(convertTypes(TYPES, { type: "의료" }), TYPES, "목록 밖 유형이면 모두 고를 수 있다");
assert.deepEqual(convertTypes(TYPES, undefined), TYPES);
assert.match(page, /facility\.type === convertTo/, "같은 유형 전환은 처리에서도 막는다");
assert.match(dock, /convertTypes\.map\(/, "새 유형 선택지는 지금 유형을 뺀 목록");
// 후보를 다 쓴 빈 상태는 할 일만 안내한다(내부 구현명·한계·출처 문구 없음)
const used = convertHint([], [{ id: "c1" }]);
assert.match(used, /되돌리기/);
assert.doesNotMatch(used, /없습니다|데모|mock|시연 자료|구현|지원하지/);
assert.equal(convertHint([fac("f9", "교육")], []), undefined, "후보가 있으면 안내 없음");
assert.ok(convertHint([], []), "지역에 기존 시설이 없을 때도 할 일 안내");
assert.doesNotMatch(dock, /전환할 시설이 없습니다/);

// ── 밀도 격자 층: 고른 지역의 격자만 그린다(지도를 축소해도 다른 지역 격자 없음, v1.10 최종 검증 2) ──
const effectAt = map.indexOf("appData.regions.forEach");
const mapEffect = map.slice(effectAt, map.indexOf("// 부족 격자", effectAt));
assert.ok(effectAt > 0 && mapEffect.length > 0, "지도 표식·격자 층 효과");
assert.doesNotMatch(mapEffect, /grids\[region\.id\]/, "지역마다 격자를 그리지 않는다");
assert.match(map, /grids\[currentRegion\?\.id\]|grids\[currentRegion\.id\]/);
assert.match(mapEffect, /currentRegion/, "고른 지역이 바뀌면 격자 층을 다시 그린다");
console.log("accessGap: 거리·기준 거리·판정 경계값·미산정·추가·전환·되돌리기·비교 행·화면 연결·표 폭·준비 전 미산정·전환 유형·밀도 층 지역 PASS");
