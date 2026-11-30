// ③ 지방소멸위험지수·인구 규모 분포 산점도 표시 조건.
// 데모는 ① 요인분석 완료 뒤, 실데이터는 그래프의 점 값(지수·인구)이 모두 공표 통계(basis "source")일 때 그린다.
const POINT_FIELDS = ["riskIndex", "population"];
const isSource = (basis) => POINT_FIELDS.every((field) => basis?.[field] === "source");

/**
 * @param {{ demo: boolean, analysisDone: boolean, data: object }} args data는 지역 자료(benchmark_basis·regions)
 * @returns {boolean}
 */
export function showDistributionChart({ demo, analysisDone, data }) {
  if (demo) return Boolean(analysisDone);
  const regions = data?.regions ?? [];
  return regions.length > 0 && isSource(data?.benchmark_basis?.basis) && regions.every((region) => isSource(region.basis));
}
