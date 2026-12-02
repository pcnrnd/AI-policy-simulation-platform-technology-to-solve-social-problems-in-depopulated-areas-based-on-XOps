import { useId } from "react";
import { convertHint } from "../lib/accessGap.js";
import { sliderValueText } from "../lib/realSimulation.js";
import TablePager, { usePager } from "./TablePager.jsx";

// 정책 시뮬레이터 STAGE ③ 우측 독 — 분석 대상 지자체 목록 + 시뮬레이션 변수.
// 두 모드가 같은 컨트롤을 쓴다. 실데이터 대응이 없는 예산·가중치는 표시는 유지하고 잠근다(lockText 로 안내).

/**
 * @param {{ regions: object[], currentRegion: object, onSelectRegion: Function, regionInfo: Function,
 *   searchText: string, onClearSearch: Function, hint: string,
 *   fixed: { budgetTotal: number, setBudgetTotal: Function, welfare: number, setWelfare: Function,
 *     industry: number, setIndustry: Function, housing: number, setHousing: Function, lockText: string|null },
 *   controls: object[], controlValues: object, onControlChange: Function, controlsLabel: string,
 *   controlsEmptyText: string|null, controlsLockTitle: string|undefined, onResetControls: Function, onRecommend: Function,
 *   recommendDisabled: boolean, notReadyText: string|null, stale: boolean, controlNote?: string|null }} props
 * regionInfo(region) → { chip: { label, style } | null, meta: string }
 * controlNote: 추천에 반영되지 않는 조절변수를 바꿨을 때의 행동 안내 — 재도출 안내와 같은 자리(재도출 안내가 우선).
 * facilityAdd: ③ 시설 추가 묶음(FacilityAdd 속성) — 조절변수 아래, 초기화·추천 도출 버튼 위.
 */
export default function SimulatorDock({
  regions,
  currentRegion,
  onSelectRegion,
  regionInfo,
  searchText,
  onClearSearch,
  districtControl,
  hint,
  fixed,
  controls,
  controlValues,
  onControlChange,
  controlsLabel,
  controlsEmptyText,
  controlsLockTitle,
  onResetControls,
  onRecommend,
  recommendDisabled,
  notReadyText,
  stale,
  controlNote = null,
  facilityAdd
}) {
  const locked = Boolean(fixed.lockText);
  const regionList = usePager(regions, undefined, searchText);
  return (
    <div className="sim-dock">
      <div className="sim-dock-section" data-slot="sim.dock.regions">
        <div className="sim-dock-title">
          <i className="fa-solid fa-list-ul"></i> 분석 대상 지자체
          <span className="sim-dock-count" role="status" aria-live="polite">
            검색 결과 {regions.length}건
          </span>
        </div>
        <div className="sim-region-list">
          {regionList.pageRows.map((r) => {
            const active = r.id === currentRegion.id;
            const info = regionInfo(r);
            return (
              <button
                type="button"
                key={r.id}
                className={"sim-region-item" + (active ? " active" : "")}
                onClick={() => onSelectRegion(r)}
                aria-pressed={active}
              >
                {/* 지자체 이름·선택은 조작 컨트롤이라 모드와 무관하게 남기고, 등급·메타만 모드별 데이터로 채운다. */}
                <div className="sim-region-head">
                  <strong>{r.name}</strong>
                  <span className="grade-chip" style={info.chip?.style}>
                    {info.chip?.label ?? "–"}
                  </span>
                </div>
                <div className="sim-region-meta">{info.meta}</div>
              </button>
            );
          })}
          {regions.length === 0 && (
            <div className="sim-region-empty">
              <p>“{searchText}” 검색 결과가 없습니다.</p>
              <button type="button" className="btn btn-secondary" onClick={onClearSearch}>
                검색 해제
              </button>
            </div>
          )}
        </div>
        {regions.length > 0 && <TablePager {...regionList.pager} />}
        {districtControl}
      </div>

      <div className="sim-dock-section">
        <div className="sim-dock-title">
          <i className="fa-solid fa-sliders"></i> {currentRegion.name} 시뮬레이션 변수
        </div>
        <p className="sim-dock-hint">{hint}</p>

        <div data-slot="sim.dock.vars">
          <div className="sim-var-group-label">
            <i className="fa-solid fa-lock" aria-hidden="true"></i> 제약요소 · 총 예산
          </div>
          {locked && <p className="sim-dock-hint">{fixed.lockText}</p>}
          <Slider label="총 예산" value={fixed.budgetTotal} onChange={fixed.setBudgetTotal} min={100} max={2000} step={50} unit="억" locked={locked} lockTitle={fixed.lockText} />

          <div className="sim-var-group-label">정책 강조 가중치</div>
          <Slider label="복지 예산" value={fixed.welfare} onChange={fixed.setWelfare} locked={locked} lockTitle={fixed.lockText} />
          <Slider label="산업 일자리" value={fixed.industry} onChange={fixed.setIndustry} locked={locked} lockTitle={fixed.lockText} />
          <Slider label="주거·주택" value={fixed.housing} onChange={fixed.setHousing} locked={locked} lockTitle={fixed.lockText} />
        </div>

        <div data-slot="sim.dock.controls">
          <div className="sim-var-group-label">
            <i className="fa-solid fa-arrows-up-down-left-right" aria-hidden="true"></i> {controlsLabel}
          </div>
          {controls.length === 0 && controlsEmptyText && <p className="sim-dock-hint">{controlsEmptyText}</p>}
          {controls.map((c) => (
            <Slider
              key={c.key}
              label={c.label}
              value={controlValues[c.key] ?? c.default}
              onChange={(v) => onControlChange(c.key, v)}
              min={c.min}
              max={c.max}
              step={c.step ?? 1}
              exactValue={c.exactValue}
              unit={c.unit}
              locked={c.locked}
            />
          ))}
        </div>

        <FacilityAdd {...facilityAdd} />

        <div data-slot="sim.dock.actions">
          <button
            type="button"
            className="btn btn-secondary"
            style={{ width: "100%", marginTop: 8 }}
            onClick={onResetControls}
            aria-disabled={controls.length === 0 || undefined}
            title={controls.length === 0 ? controlsLockTitle : undefined}
          >
            <i className="fa-solid fa-rotate-left" aria-hidden="true"></i> 조절변수 초기화
          </button>
          {/* 잠금은 aria-disabled + 사유 title 로 통일한다(포커스·낭독 유지, 클릭은 무시). */}
          <button
            className="btn btn-primary"
            style={{ width: "100%", marginTop: 8 }}
            onClick={() => { if (!recommendDisabled) onRecommend(); }}
            aria-disabled={recommendDisabled || undefined}
            title={recommendDisabled ? notReadyText ?? undefined : undefined}
          >
            <i className="fa-solid fa-lightbulb"></i> 정책 추천 도출
          </button>
          {notReadyText && (
            <p style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 8, textAlign: "center" }}>
              <i className="fa-solid fa-circle-info"></i> {notReadyText}
            </p>
          )}
          {(stale || controlNote) && (
            <p style={{ fontSize: 11, color: stale ? "var(--accent-orange)" : "var(--text-secondary)", marginTop: 8, textAlign: "center" }}>
              <i className={`fa-solid ${stale ? "fa-triangle-exclamation" : "fa-circle-info"}`}></i> {stale ? "변수가 변경되었습니다. 추천을 다시 도출하세요." : controlNote}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

// locked: 값은 보이되 조정하지 않는다(aria-disabled — 포커스·낭독은 유지, 변경은 무시).
function Slider({ label, value, onChange, min = 0, max = 100, step = 1, unit = "%", locked = false, lockTitle, exactValue = false }) {
  const inputId = useId();
  const rangeDescriptionId = `${inputId}-range-description`;
  const shown = sliderValueText(value, unit, step);
  // 조절 범위 — 한 칸이 1 미만이면 원문(소수 칸 그대로), 아니면 값과 같은 표기.
  const rangeText = (n) => step < 1 ? n.toLocaleString() : sliderValueText(n, unit, step);

  return (
    <div className="slider-container">
      <div className="slider-header">
        <label htmlFor={inputId}>{label}</label>
        <output className="slider-val" htmlFor={inputId} aria-hidden="true">
          {shown}
          {unit}
        </output>
      </div>
      <span id={rangeDescriptionId} className="sr-only">
        조절 범위: {rangeText(min)}
        {unit}부터 {rangeText(max)}
        {unit}까지, {exactValue ? "키보드 조절 " : ""}{rangeText(step)}
        {unit} 단위
      </span>
      <input
        id={inputId}
        type="range"
        min={min}
        max={max}
        step={exactValue ? "any" : step}
        value={Number.isFinite(value) ? value : min}
        aria-valuetext={`${shown}${unit}`}
        aria-describedby={rangeDescriptionId}
        aria-disabled={locked || undefined}
        title={locked ? lockTitle : undefined}
        onKeyDown={(event) => {
          if (!exactValue) return;
          const direction = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
          if (!direction && event.key !== "Home" && event.key !== "End") return;
          event.preventDefault();
          if (locked) return;
          const next = event.key === "Home" ? min : event.key === "End" ? max : value + direction * step;
          onChange(Math.max(min, Math.min(max, next)));
        }}
        // 실데이터 입력은 소수 단위가 있어 Number 로 읽는다(정수 슬라이더도 그대로 정수).
        onChange={(e) => { if (!locked) onChange(Number(e.target.value)); }}
      />
    </div>
  );
}

/**
 * 시설 추가 — 유형·규모 선택 → 지도에서 위치 선택 → 추가. 추가한 시설은 이름을 누르면 ④ 결과가 그 시설로 바뀐다.
 * lockText가 있으면(실데이터 표시) 같은 자리에서 선택 칸·단추를 잠그고 안내 한 줄을 둔다.
 * @param {{ lockText: string|null, types: string[], grades: string[], type: string, grade: string, onType: Function, onGrade: Function,
 *   picking: boolean, onTogglePick: Function, located: boolean, onAdd: Function,
 *   items: { id: string, name: string, rank: number|null }[], selectedId: string|null, onOpen: Function, onRemove: Function }} props
 */
function FacilityAdd({ lockText, types, grades, type, grade, onType, onGrade, picking, onTogglePick, located, onAdd, items, selectedId, onOpen, onRemove, compare }) {
  const locked = Boolean(lockText);
  const addTitle = locked ? lockText : !located ? "지도에서 위치를 선택하세요." : undefined;
  return (
    <div data-slot="sim.dock.facility-add">
      <div className="sim-var-group-label">
        <i className="fa-solid fa-map-pin" aria-hidden="true"></i> 시설 추가
      </div>
      {locked && <p className="sim-dock-hint">{lockText}</p>}
      <div className="sim-add-fields">
        <label className="sim-dock-hint">유형
          <select aria-label="추가할 시설 유형" value={type} aria-disabled={locked || undefined} title={locked ? lockText : undefined}
            onChange={(e) => { if (!locked) onType(e.target.value); }}>
            {types.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </label>
        <label className="sim-dock-hint">규모
          <select aria-label="추가할 시설 규모" value={grade} aria-disabled={locked || undefined} title={locked ? lockText : undefined}
            onChange={(e) => { if (!locked) onGrade(e.target.value); }}>
            {grades.map((g) => <option key={g} value={g}>{g}</option>)}
          </select>
        </label>
      </div>
      <div className="sim-add-actions">
        <button type="button" className="btn btn-secondary" aria-pressed={picking} aria-disabled={locked || undefined}
          title={locked ? lockText : undefined} onClick={() => { if (!locked) onTogglePick(); }}>
          <i className="fa-solid fa-crosshairs" aria-hidden="true"></i> 지도에서 위치 선택
        </button>
        <button type="button" className="btn btn-primary" aria-disabled={Boolean(addTitle) || undefined} title={addTitle}
          onClick={() => { if (!addTitle) onAdd(); }}>
          <i className="fa-solid fa-plus" aria-hidden="true"></i> 추가
        </button>
      </div>
      {!locked && !located && <p className="sim-dock-hint" role="status">지도에서 위치를 선택하세요.</p>}
      {items.length > 0 && (
        <ul className="sim-add-list">
          {items.map((it) => (
            <li key={it.id}>
              <button type="button" className="sim-add-name" aria-pressed={it.id === selectedId} onClick={() => onOpen(it.id)}>
                {it.name}{Number.isFinite(it.rank) ? <span className="sim-add-rank">{it.rank}순위</span> : null}
              </button>
              <button type="button" className="btn btn-secondary sim-add-remove" aria-label={`${it.name} 삭제`} onClick={() => onRemove(it.id)}>삭제</button>
            </li>
          ))}
        </ul>
      )}
      {compare && <FacilityCompare lockText={lockText} {...compare} />}
    </div>
  );
}

const barWidth = (value, row) => {
  const max = Math.max(row.before ?? 0, row.after ?? 0);
  return max > 0 && Number.isFinite(value) ? `${(value / max) * 100}%` : "0%";
};

/**
 * ③ 처음과 지금 — 분석 유형 시설까지의 접근 거리로 잰 부족 격자 지표를 조작 0건(처음, 회색)과 지금(청록)으로 비교한다.
 * 시설 추가는 위 묶음, 전환·되돌리기는 이 묶음에서 한다. 실데이터 표시는 같은 자리·같은 컨트롤을 잠그고 수치 대신 안내를 둔다.
 */
function FacilityCompare({ lockText, analysisTypes, analysisType, onAnalysisType, targets, convertFrom, onConvertFrom,
  convertTypes, convertTo, onConvertTo, onConvert, conversions, onRevert, rows }) {
  const locked = Boolean(lockText);
  const convertTitle = locked ? lockText : convertHint(targets, conversions);
  return (
    <div className="sim-facility-compare" data-slot="sim.dock.facility-compare">
      <div className="sim-var-group-label">
        <i className="fa-solid fa-scale-balanced" aria-hidden="true"></i> 처음과 지금
      </div>
      <div className="sim-add-fields">
        <label className="sim-dock-hint">분석 유형
          <select aria-label="접근 거리 분석 유형" value={analysisType} aria-disabled={locked || undefined} title={locked ? lockText : undefined}
            onChange={(e) => { if (!locked) onAnalysisType(e.target.value); }}>
            {analysisTypes.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </label>
        <label className="sim-dock-hint">전환할 시설
          <select aria-label="전환할 시설" value={convertFrom} aria-disabled={locked || undefined} title={locked ? lockText : undefined}
            onChange={(e) => { if (!locked) onConvertFrom(e.target.value); }}>
            {targets.map((f) => <option key={f.id} value={f.id}>{f.name}</option>)}
          </select>
        </label>
      </div>
      <div className="sim-add-fields">
        <label className="sim-dock-hint">새 유형
          <select aria-label="전환할 유형" value={convertTo} aria-disabled={locked || undefined} title={locked ? lockText : undefined}
            onChange={(e) => { if (!locked) onConvertTo(e.target.value); }}>
            {convertTypes.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </label>
        <button type="button" className="btn btn-secondary sim-compare-convert" aria-disabled={Boolean(convertTitle) || undefined} title={convertTitle}
          onClick={() => { if (!convertTitle) onConvert(); }}>
          <i className="fa-solid fa-right-left" aria-hidden="true"></i> 전환
        </button>
      </div>
      {conversions.length > 0 && (
        <ul className="sim-add-list">
          {conversions.map((c) => (
            <li key={c.id}>
              <span className="sim-add-name">{c.name}</span>
              <button type="button" className="btn btn-secondary sim-add-remove" aria-label={`${c.name} 되돌리기`} onClick={() => onRevert(c.id)}>되돌리기</button>
            </li>
          ))}
        </ul>
      )}
      <table className="sim-compare-table">
        <caption className="sr-only">조작 전 처음과 지금의 접근 거리 지표</caption>
        <thead>
          <tr>
            <th scope="col">지표</th>
            <th scope="col"><span className="sim-compare-key is-before" aria-hidden="true"></span>처음</th>
            <th scope="col"><span className="sim-compare-key is-now" aria-hidden="true"></span>지금</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key}>
              <th scope="row">{row.label}</th>
              {["before", "after"].map((side) => (
                <td key={side}>
                  {!locked && (
                    <>
                      <span className="sim-compare-track" aria-hidden="true">
                        <span className={`sim-compare-bar ${side === "before" ? "is-before" : "is-now"}`} style={{ width: barWidth(row[side], row) }}></span>
                      </span>
                      {row.text(row[side])}
                    </>
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {locked && <p className="sim-dock-hint" role="status">{lockText}</p>}
    </div>
  );
}
