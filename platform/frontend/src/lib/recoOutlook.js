// 정책 효과 전망 — 생활인구·정주인구 두 그래프의 값. 관측 8분기 → 현재 → 전망 12분기.
// 관측: 플랫폼 공표 통계 API(분기 등록·체류 인구, 만 명). 데모 표시만 관측이 8분기보다 짧으면 앞 분기를
//   전년 동기 평균 변화율로 거꾸로 채운다(합성). 실데이터 표시는 있는 분기만 그린다.
// 반영 전: populationForecast의 정책 미반영 값(추세 감쇠). 반영 후: 반영 전 + 고른 방안 효과 × 도입 곡선(recoSynthetic).
import { FORECAST_QUARTERS, populationForecast } from "./facilityRecommendation.js";

export const OUTLOOK_OBSERVED = 8;
const PERSONS_PER_MAN = 10000;
const round1 = (v) => Math.round(v * 10) / 10;
const keyOf = (p) => p.year * 4 + p.quarter;
const fromKey = (k) => { const year = Math.floor((k - 1) / 4); return { year, quarter: k - year * 4 }; };
const quarterText = (p) => `${String(p.year).slice(2)}년 ${p.quarter}분기`;

/** 두 그래프 자리 — 두 모드 같은 자리, 값이 없으면 같은 자리에 행동 안내. */
export const OUTLOOK_CHARTS = [
  { id: "population", title: "생활인구 전망", observed: (p) => round1(p.registered + p.stay), forecast: (p) => p.registered + p.stay, path: "livingPath" },
  { id: "settle", title: "정주인구 전망", observed: (p) => p.registered, forecast: (p) => p.registered, path: "settlePath" }
];

// 같은 분기 전년 대비 평균 변화율(관측 쌍이 없으면 null)
function meanGrowth(byKey, field) {
  const g = [...byKey.values()].filter((p) => byKey.has(keyOf(p) - 4)).map((p) => p[field] / byKey.get(keyOf(p) - 4)[field] - 1);
  return g.length ? g.reduce((a, b) => a + b, 0) / g.length : null;
}

// 앞 분기 거꾸로 채우기(데모 합성) — 1년 뒤 같은 분기 ÷ (1 + 평균 전년 동기 변화율)
function backcast(points, need) {
  const byKey = new Map(points.map((p) => [keyOf(p), p]));
  const gReg = meanGrowth(byKey, "registered");
  const gStay = meanGrowth(byKey, "stay");
  if (gReg === null || gStay === null) return [];
  const first = keyOf(points[0]);
  const out = [];
  for (let back = need; back >= 1; back -= 1) {
    const next = byKey.get(first - back + 4) ?? out.find((p) => keyOf(p) === first - back + 4);
    if (!next) continue;
    out.push({ ...fromKey(first - back), registered: round1(next.registered / (1 + gReg)), stay: round1(next.stay / (1 + gStay)) });
  }
  return out;
}

/**
 * 가로축 이름표 자리 — 시작·현재·끝 세 개. 시작은 왼쪽 끝, 끝은 오른쪽 끝에 붙이고,
 * 현재는 구분선(기준선) 가운데에 둔다. 시작·끝 이름표와 겹치면 현재 이름표를 실제 글자 폭의 절반 이내에서만
 * 옮겨 기준선이 글자 아래에 계속 걸리게 하고, 그래도 겹치면 현재 이름표는 기준선에 둔 채
 * 부딪히는 시작(또는 끝) 이름표를 그리지 않는다. 분기 값·구분선 위치는 바꾸지 않는다.
 * @param {string[]} labels 분기 이름표 전체
 * @param {number} cur 현재 분기의 자리 번호
 * @param {(i: number) => number} x 자리 번호 → 가로 좌표
 * @param {number} charPx 글자 하나의 가로 폭 추정값(px) — 시작·끝과의 간격 계산에 쓴다
 * @param {number} gap 이름표 사이 최소 간격(px)
 * @param {((text: string) => number) | null} measure 그려지는 글자 폭을 재는 함수 — 이동 한도에만 쓴다. 없으면 추정 반폭의 0.9배
 * @returns {{ i: number, x: number, anchor: "start" | "middle" | "end" }[]}
 */
export function axisLabelSlots(labels, cur, x, charPx = 7.5, gap = 6, measure = null) {
  const last = labels.length - 1;
  const width = (i) => labels[i].length * charPx;
  const first = { i: 0, x: x(0), anchor: "start" };
  const end = { i: last, x: x(last), anchor: "end" };
  if (cur <= 0 || cur >= last) return [first, end];
  const half = width(cur) / 2;
  const drawn = measure?.(labels[cur]);
  const reach = (Number.isFinite(drawn) && drawn > 0 ? drawn : width(cur) * 0.9) / 2; // 이동 한도: 실제 글자 반폭
  const line = x(cur);
  const lo = x(0) + width(0) + gap + half; // 시작 이름표와 간격을 두는 가장 왼쪽 가운데 위치
  const hi = x(last) - width(last) - gap - half; // 끝 이름표와 간격을 두는 가장 오른쪽 가운데 위치
  let center = line;
  if (lo <= hi && line < lo && lo - line <= reach) center = lo;
  else if (lo <= hi && line > hi && line - hi <= reach) center = hi;
  return [center >= lo && first, { i: cur, x: center, anchor: "middle" }, center <= hi && end].filter(Boolean);
}

/**
 * 고른 사업과 관계없는 전망 바탕 — 관측 분기·반영 전 전망. 공표 통계가 없으면 null.
 * @param {{ population: { unit: string, points: object[] } | null } | null} trends usePublicTrends 결과
 * @param {{ backcast: boolean }} opts 데모 표시만 true(앞 분기 합성)
 */
export function outlookBase(trends, { backcast: fill }) {
  const data = trends?.population;
  if (!data?.points?.length) return null;
  const points = [...data.points].sort((a, b) => keyOf(a) - keyOf(b));
  const obsPoints = [...(fill ? backcast(points, Math.max(0, OUTLOOK_OBSERVED - points.length)) : []), ...points].slice(-OUTLOOK_OBSERVED);
  const charts = OUTLOOK_CHARTS.map((def) => {
    const fc = populationForecast({ unit: data.unit, points }, def.forecast, null);
    return { id: def.id, obs: obsPoints.map(def.observed), base: fc.series[0].values.slice(fc.observed), fcLabels: fc.labels.slice(fc.observed) };
  });
  return { obsLabels: obsPoints.map(quarterText), charts };
}

/**
 * 그래프 하나의 값 — 고른 사업이 있으면 반영 후 선(반영 전 + 효과 추이)과 끝 값·증가분.
 * @param {object|null} base outlookBase 결과
 * @param {string} id "population" | "settle"
 * @param {object|null} item 고른 추천 행(forecast 포함), 없으면 반영 후 선 없음
 */
export function outlookChart(base, id, item) {
  const def = OUTLOOK_CHARTS.find((c) => c.id === id);
  const chart = base?.charts.find((c) => c.id === id);
  if (!chart) return { id, title: def.title, empty: true };
  const path = item?.forecast?.[def.path] ?? null;
  const reflect = path ? chart.base.map((v, k) => v + path[k + 1] / PERSONS_PER_MAN) : null;
  return {
    id,
    title: def.title,
    empty: false,
    labels: [...base.obsLabels, ...chart.fcLabels],
    obs: chart.obs,
    base: chart.base,
    reflect,
    end: reflect ? reflect[reflect.length - 1] : chart.base[chart.base.length - 1],
    increase: path ? path[FORECAST_QUARTERS] : null,
    increases: path ? path.slice(1) : null
  };
}
