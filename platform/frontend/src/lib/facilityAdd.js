// 시뮬레이터 ③ 시설 추가 — 사용자가 지도에서 위치를 정한 '계획' 단계 시설을 ④ 추천 후보(facilityRows)에 더한다.
// 유형·규모별 계산은 facilityRecommendation.js·recoSynthetic.js의 기존 규칙을 그대로 쓴다(새 가정값 없음).
// 데모 표시에서만 계산한다 — 실데이터 표시는 같은 자리에서 입력을 잠그고 행동 안내 한 줄을 둔다.
import { CHART_ITEMS, stageText } from "./recoText.js";

/** 추가할 수 있는 시설 유형 — 전환 방안 규칙(facilityRecommendation.js OPTION_RULES)이 있는 8종. */
export const ADDABLE_TYPES = ["문화관광", "섬 관광", "폐교 활용", "교육", "스마트팜", "임대주택", "신재생", "정원수"];
export const SCALE_GRADES = ["소형", "중형", "대형"];
export const ADD_LOCK_TEXT = "시설을 추가하려면 설정에서 '데모 데이터 표시'를 켜세요.";
/** 위치 칸 문구 — 사용자가 지도에서 고른 자리(주소를 만들지 않는다). */
export const PICKED_LOCATION = "지도에서 선택한 위치";

// 시설 유형 색 — 지도 표식·범례·팝업이 함께 쓴다. 위험등급 표식·인구밀도 격자 색과 겹치지 않는 밝은 계열.
export const FACILITY_TYPE_COLORS = {
  문화관광: "#fb7185",
  "섬 관광": "#38bdf8",
  "폐교 활용": "#facc15",
  교육: "#818cf8",
  스마트팜: "#a3e635",
  임대주택: "#fb923c",
  신재생: "#2dd4bf",
  정원수: "#e879f9"
};
const OTHER_COLOR = "#94a3b8";
export const facilityColor = (type) => FACILITY_TYPE_COLORS[type] ?? OTHER_COLOR;

/** 유형별 처음 규모 — 시드 합성 규칙의 유형별 기본 등급. */
export const defaultGrade = (type, rules) => rules?.scale_grade_by_type?.[type] ?? "중형";

/** 실데이터 표시면 잠금 안내, 데모 표시면 null. */
export const addFacilityLock = (demo) => (demo ? null : ADD_LOCK_TEXT);

/**
 * 추가 시설 레코드 — 계획 단계, 이름 "<유형> 추가 N"(같은 지역·유형의 가장 큰 번호 + 1), 면적은 규모 등급 대표 면적.
 * @param {{ type: string, grade: string, lat: number, lng: number, regionId: string, existing: object[] }} input
 * @param {object} rules 시드 conversion.synthetic.rules
 */
export function addedFacility({ type, grade, lat, lng, regionId, existing }, rules) {
  const prefix = `${type} 추가 `;
  const used = existing.filter((f) => f.region_id === regionId && f.type === type)
    .map((f) => Number(f.name.slice(prefix.length))).filter(Number.isFinite);
  const n = Math.max(0, ...used) + 1;
  return {
    id: `added-${regionId}-${type}-${n}`,
    name: `${prefix}${n}`,
    type,
    region_id: regionId,
    stage: "계획",
    scale_area_m2: rules.capacity_grade_area_m2[grade],
    scale_grade: grade,
    address: PICKED_LOCATION,
    lat,
    lng,
    added: true,
    basis: { stage: "user", scale_area_m2: "user", address: "user", location: "user" }
  };
}

const isAdded = (item) => Boolean(item.facility?.added);

/** 고를 수 있는 사업 — 1~5순위와 추가 시설 전부. 지도 추천 표시·세부 비교 표가 쓴다. */
export const pickableItems = (items) => items.filter((it) => it.rank <= CHART_ITEMS || isAdded(it));

/** ④ 고른 사업 — 고를 수 있는 사업이면 그 행, 아니면 1순위. */
export const recoSelectedOf = (items, pick) => pickableItems(items).find((it) => it.id === pick) ?? items[0] ?? null;

const escapeHtml = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/** 추가 시설 팝업 — 이름·시설 유형·"계획 · 규모" 3줄(시설 층 표식과 순위 표식이 같은 마크업). */
export const addedPopupHtml = (f) => `
        <div style="font-family: 'Inter', sans-serif;">
          <h4 style="margin-bottom:6px; color:var(--text-primary);"><span aria-hidden="true" style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#ffffff;border:2px solid ${facilityColor(f.type)};margin-right:6px;"></span>${escapeHtml(f.name)}</h4>
          <p style="font-size:12px; margin: 2px 0;">시설 유형: <strong>${escapeHtml(f.type)}</strong></p>
          <p style="font-size:12px; margin: 2px 0;">${escapeHtml(stageText(f))}</p>
        </div>
      `;

/** 지도 순위 표식 테두리 색 — 추가 시설은 유형 색, 기존 시설은 null(기존 모양 그대로). */
export const recoMarkerBorder = (item) => (isAdded(item) ? facilityColor(item.type) : null);

/**
 * 지도 순위 표식을 눌렀을 때 — ④ 고른 사업을 바꾸고, 추가 시설이면 그 자리에 3줄 팝업도 연다
 * (순위 표식이 같은 자리의 시설 층 표식을 덮어 시설 층 팝업을 열 수 없으므로).
 * @param {object} item 추천 행
 * @param {{ onPick: (id: string) => void, openPopup: (latlng: [number, number], html: string) => void }} actions
 */
export function recoMarkerClick(item, { onPick, openPopup }) {
  onPick(item.id);
  if (isAdded(item)) openPopup([item.facility.lat, item.facility.lng], addedPopupHtml(item.facility));
}
