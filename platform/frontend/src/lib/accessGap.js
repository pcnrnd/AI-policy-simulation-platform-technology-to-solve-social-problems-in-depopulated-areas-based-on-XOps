// 접근 거리 기반 부족 격자와 시설 조작 전후 비교 — 경계 격자(regionGrid.js) 칸마다 분석 유형 시설까지 최근접 거리를 잰다.
// 거리·전환 규칙은 시설물 공간정보 표출 프로그램(project/simulation_spatial/src/lib/spatial.js·scenario.js)과 같다.
// 처음 = 조작 0건(기존 시설), 지금 = 기존 시설에 추가·전환을 반영한 시설.

export const ANALYSIS_ALL = "전체 시설";
/** 부족 격자로 세는 최소 대상 인구(명). */
export const MIN_TARGET_POP = 20;
const CITY_KM = 3;
const COUNTY_KM = 5;
// 거리 비교 허용 오차(㎞) — 기준 거리와 같은 칸이 부동소수 오차로 밖으로 세지지 않게 한다.
const EPS_KM = 1e-9;

/** 두 좌표 사이 거리(㎞) — 위도 평균 코사인 보정 평면 근사(시·군 범위에서 쓰는 근사). */
export function distanceKm(a, b) {
  const lat = (((a.lat + b.lat) / 2) * Math.PI) / 180;
  const dx = (b.lng - a.lng) * 111.32 * Math.cos(lat);
  const dy = (b.lat - a.lat) * 110.57;
  return Math.hypot(dx, dy);
}

/** 기준 거리(㎞) — 시·구 3km, 군 5km. */
export const radiusKmOf = (region) => (/군$/.test(String(region?.name ?? "").trim()) ? COUNTY_KM : CITY_KM);

/**
 * 지금 시설 목록 — 전환은 원래 시설을 빼고 같은 좌표에 새 유형을 넣고, 추가 시설은 뒤에 붙인다.
 * @param {object[]} base 그 지역 기존 시설
 * @param {object[]} added 지도에서 추가한 시설
 * @param {{ id: string, from: string, to: string }[]} conversions 전환 조작
 */
export function scenarioFacilities(base, added, conversions) {
  const byFrom = new Map(conversions.map((c) => [c.from, c]));
  const kept = base.filter((f) => !byFrom.has(f.id));
  const converted = base
    .filter((f) => byFrom.has(f.id))
    .map((f) => ({ ...f, id: `conv-${byFrom.get(f.id).id}`, type: byFrom.get(f.id).to, converted: true, from: f.id }));
  return [...kept, ...converted, ...added];
}

/** 아직 전환하지 않은 기존 시설(전환 대상 목록). */
export const convertTargets = (base, conversions) => base.filter((f) => !conversions.some((c) => c.from === f.id));

const hasLocation = (f) => Number.isFinite(f?.lat) && Number.isFinite(f?.lng);

/**
 * 부족 판정 — 칸 대표점에서 분석 유형 시설까지 최근접 거리.
 * 거리 밖 = 기준 거리보다 멂(같으면 안). 거리 밖 인구는 모든 칸을 더하고, 부족 격자는 그 가운데 대상 인구 20명 이상만 센다.
 * 평균 거리는 대상 인구 가중 평균이며, 분석 유형 시설이 없으면 null(미산정).
 * @param {{ gridId: string, point: { lat: number, lng: number }, population: number }[]} cells
 */
export function accessSummary(cells, facilities, radiusKm, type) {
  const targets = facilities.filter((f) => hasLocation(f) && (type === ANALYSIS_ALL || f.type === type));
  const dists = cells.map((c) => (targets.length ? Math.min(...targets.map((f) => distanceKm(c.point, f))) : Infinity));
  let outsidePop = 0;
  let weighted = 0;
  let total = 0;
  const shortageIds = [];
  cells.forEach((c, k) => {
    total += c.population;
    if (Number.isFinite(dists[k])) weighted += c.population * dists[k];
    if (dists[k] > radiusKm + EPS_KM) {
      outsidePop += c.population;
      if (c.population >= MIN_TARGET_POP) shortageIds.push(c.gridId);
    }
  });
  return {
    outsidePop,
    shortageIds,
    shortageCells: shortageIds.length,
    meanKm: targets.length && total > 0 ? weighted / total : null
  };
}

const fmtPop = (v) => `${Math.round(v).toLocaleString("ko-KR")}명`;
const fmtCells = (v) => `${v}칸`;
const fmtKm = (v) => (v === null ? "미산정" : `${v.toFixed(1)}km`);

/** 처음과 지금 비교 행 — 이름·두 값·표시 함수. */
export function compareRows(before, after, radiusKm) {
  return [
    { key: "outside", label: `${radiusKm}km 밖 인구`, before: before.outsidePop, after: after.outsidePop, text: fmtPop },
    { key: "shortage", label: "부족 격자", before: before.shortageCells, after: after.shortageCells, text: fmtCells },
    { key: "mean", label: "평균 거리", before: before.meanKm, after: after.meanKm, text: fmtKm }
  ];
}
