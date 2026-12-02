// 데이터 분포 변화 시각화 — 같은 값 구간의 참조·실시간 유입 도수를 선 2개로 그린다(구간·값은 받은 그대로).
import { compactRangeLabel } from "./realSimulation.js";

const LINE = { fill: false, tension: 0, borderWidth: 2, pointRadius: 3, pointHoverRadius: 4 };

/**
 * @param {{ buckets: string[], reference: number[], current: number[], injected: boolean }} input
 *   buckets·reference·current는 백엔드 분포(실측 10구간) 또는 시연 대체값(7구간), 없으면 빈 배열
 */
export function driftLineData({ buckets, reference, current, injected }) {
  const now = injected ? "rgba(239, 68, 68, 1)" : "rgba(16, 185, 129, 1)";
  return {
    // 원 단위 구간 경계는 억·만으로 줄여 축 라벨이 겹치지 않게 한다(%·작은 수 구간은 그대로).
    labels: buckets.map(compactRangeLabel),
    datasets: [
      { ...LINE, label: "참조 분포", data: reference, borderColor: "rgba(59, 130, 246, 1)", backgroundColor: "rgba(59, 130, 246, 1)" },
      { ...LINE, label: "실시간 유입 데이터 분포", data: current, borderColor: now, backgroundColor: now }
    ]
  };
}
