// ③ 지방소멸위험지수·인구 규모 분포 — 표시 조건과 점·순위 계산.
// 점은 전국 시·군·구 목록(national_regions.json) 하나에서 나온다: 회색 = 시뮬레이션 지역을 뺀 전국 시·군·구, 파랑 = 시뮬레이션 지역.
const POINT_FIELDS = ["riskIndex", "population"];
const isSource = (basis) => POINT_FIELDS.every((field) => basis?.[field] === "source");

/**
 * 데모는 ① 요인분석 완료 뒤, 실데이터는 점 값(전국 목록과 시뮬레이션 지역의 지수·인구)이 모두 공표 통계(basis "source")일 때 그린다.
 * @param {{ demo: boolean, analysisDone: boolean, data: object, national: object }} args data는 지역 자료(regions), national은 전국 시·군·구 목록
 * @returns {boolean}
 */
export function showDistributionChart({ demo, analysisDone, data, national }) {
  if (demo) return Boolean(analysisDone);
  const regions = data?.regions ?? [];
  return regions.length > 0 && (national?.regions?.length ?? 0) > 0 && isSource(national?.basis) && regions.every((region) => isSource(region.basis));
}

// 시뮬레이션 지역 id → 행정구역 코드(시·군·구 5자리, national_regions.json의 code와 같음).
// mock_data.json regions에 넣지 않는 까닭: 백엔드가 그 지역 객체 전체를 데모 데이터셋 해시로 쓴다.
export const REGION_CODES = { namwon: "52190", shinan: "46910" };

/**
 * 같은 목록에서 회색 점·파란 점·전체 수·순위를 함께 낸다.
 * 시뮬레이션 지역은 행정구역 코드로 한 번만 센다(이름 표기가 달라도 같은 지역). 코드를 모를 때만 이름으로 맞춘다.
 * @param {object} national 전국 시·군·구 목록({ regions: [{ code, name, riskIndex, population }] })
 * @param {{ id?: string, code?: string, name: string, riskIndex: number, population: number }} current 시뮬레이션 지역
 */
export function distributionPoints(national, current) {
  const code = current.code ?? REGION_CODES[current.id];
  const others = (national?.regions ?? []).filter((region) => (code ? region.code !== code : region.name !== current.name));
  const all = [...others, current];
  return {
    others,
    current,
    total: all.length,
    riskRank: all.filter((region) => region.riskIndex < current.riskIndex).length + 1,
    populationRank: all.filter((region) => region.population > current.population).length + 1
  };
}

/** 로그 인구 축 눈금 — 10의 거듭제곱만 명수로(1만·10만·100만), 나머지는 비운다. */
export function populationTick(value) {
  const exp = Math.log10(value);
  if (Math.abs(exp - Math.round(exp)) > 1e-9) return "";
  const n = Math.round(value);
  if (n >= 100000000) return `${n / 100000000}억`;
  if (n >= 10000) return `${n / 10000}만`;
  return n.toLocaleString("ko-KR");
}
