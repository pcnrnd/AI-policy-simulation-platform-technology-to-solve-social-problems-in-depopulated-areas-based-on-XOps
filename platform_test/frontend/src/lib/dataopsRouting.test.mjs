// DataOps 3-3 메타데이터 가상화 라우팅 — 세로 단계 표 검사 (vitest 미도입 → node 직접 실행).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { adapterOf, buildQuery, routingSteps } from "./dataopsApi.js";

const here = dirname(fileURLToPath(import.meta.url));
const read = (...p) => readFileSync(join(here, "..", ...p), "utf-8");

// SQL(공간 DB) — 4쪽 촬영 소스와 같은 모양
const geo = { id: "ds_08_admin_boundary", source: "공간 DB · PostGIS", object: "geo_admin_boundary",
  range: { column: "adm_code", from: "11010", to: "39020" } };
const sqlRows = routingSteps("GET", geo, adapterOf(geo), "SQL");
assert.deepEqual(sqlRows.map((r) => [r.title, r.result]), [
  ["GET 요청", "API Endpoint"],
  ["메타데이터 검색", "공간 DB · PostGIS · geo_admin_boundary · adm_code 11010~39020"],
  ["Adapter 선택", "PostGISAdapter (EPSG:4326)"],
  ["SQL 생성·실행", ""],
  ["REST 응답", "표준 JSON"]
]);
assert.ok(sqlRows[3].pointsDown, "④는 아래 질의문을 가리키는 화살표만 둔다");
// MQL(문서 저장소) — 범위 없는 소스
const doc = { id: "ds_x", source: "문서 DB · MongoDB", object: "events" };
const mqlRows = routingSteps("POST", doc, adapterOf(doc), "MQL");
assert.deepEqual(mqlRows.map((r) => [r.title, r.result]), [
  ["POST 요청", "API Endpoint"],
  ["메타데이터 검색", "문서 DB · MongoDB · events"],
  ["Adapter 선택", "MongoAdapter (Document Store)"],
  ["MQL 생성·실행", ""],
  ["REST 응답", "표준 JSON"]
]);
assert.equal(typeof buildQuery, "function");

// 렌더 구조: 3-3 구역 = 단계 표(행은 routingSteps 순서 그대로) → 바로 아래 생성 질의문
const page = read("pages", "DataOpsPage.jsx");
const zone = page.slice(page.indexOf("3-3 · 메타데이터 가상화 라우팅"), page.indexOf("builder-action-row"));
assert.ok(zone.indexOf("<RoutingFlow") < zone.indexOf('<pre className="sql-preview">'), "질의문은 단계 표 아래");
const flow = page.slice(page.indexOf("function RoutingFlow"), page.indexOf("export default function DataOpsPage"));
assert.match(flow, /routingSteps\(method, source, adapter, queryLang\)/);
assert.match(flow, /<table className="routing-table"/);
assert.match(flow, /rows\.map\(\(row\) => \(\s*<tr key=\{row\.title\}>/);
assert.doesNotMatch(flow, /routing-arrow|fa-chevron-right/, "가로 흐름 화살표 없음");
// 단어 중간 줄바꿈 금지: 표 칸은 단어 단위로만 줄을 바꾼다
const css = read("styles", "dataops.css");
const table = css.slice(css.indexOf(".routing-table"), css.indexOf("/* SQL 미리보기"));
assert.match(table, /word-break: keep-all/);
assert.doesNotMatch(table, /overflow-wrap: anywhere|word-break: break-all/);
console.log("dataopsRouting: SQL·MQL 다섯 행 순서·값·질의문 위치·줄바꿈 규칙 PASS");
