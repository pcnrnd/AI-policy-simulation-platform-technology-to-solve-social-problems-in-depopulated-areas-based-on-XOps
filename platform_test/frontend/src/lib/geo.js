// 공간정보 단계구분도 헬퍼 — 인구밀도 단계 색과 범례.
// 격자 자체는 regionGrid.js(시·군·구 경계로 자른 격자)가 만든다.

// 인구밀도 단계 색상(낮음→높음). 단계구분도(choropleth) 표준 팔레트.
const DENSITY_BINS = [
  { max: 20, color: "#1e3a5f" },
  { max: 40, color: "#2563eb" },
  { max: 60, color: "#7c3aed" },
  { max: 80, color: "#db2777" },
  { max: Infinity, color: "#ef4444" }
];

export function densityColor(density) {
  return (DENSITY_BINS.find((b) => density <= b.max) ?? DENSITY_BINS[DENSITY_BINS.length - 1]).color;
}

export const DENSITY_LEGEND = [
  { label: "~20", color: "#1e3a5f" },
  { label: "20~40", color: "#2563eb" },
  { label: "40~60", color: "#7c3aed" },
  { label: "60~80", color: "#db2777" },
  { label: "80+", color: "#ef4444" }
];
