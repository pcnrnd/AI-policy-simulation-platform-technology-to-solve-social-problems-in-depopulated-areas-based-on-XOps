import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import PendingData from "./PendingData.jsx";
import TablePager, { usePager } from "./TablePager.jsx";
import { densityColor, DENSITY_LEGEND } from "../lib/geo.js";
import { MIN_TARGET_POP } from "../lib/accessGap.js";
import { prefersReducedMotion } from "../lib/motion.js";
import { RISK_GRADES, riskGrade } from "../lib/riskGrade.js";
import { chosenOf, pctRange, shortName } from "../lib/recoText.js";
import { ADDABLE_TYPES, addedPopupHtml, facilityColor, recoMarkerBorder, recoMarkerClick } from "../lib/facilityAdd.js";

// 정책 시뮬레이터 STAGE ③ 공간정보 탐색 지도 — 플로팅 패널(검색·레이어·테마·범례)·출처·시설물/격자 상세.
// 두 모드 모두 같은 지도·컨트롤을 두고, 예시 오버레이는 데모 표시에서만 레이어에 올린다.

// 지도 베이스 테마 — 전부 VWorld(국토교통부 공간정보)로 통일해 모든 테마가 한글 지명 표기.
// 키가 있으면 공식 WMTS API(+회색 추가), 없으면 공개 타일 서버(xdworld)를 사용(데모용, 운영 시 인증키 권장).
// 공개 서버 동작 확인: Base·white·midnight(라이브 타일 테스트). gray는 키 필요, Satellite는 라벨 없어 제외.
const VWORLD_KEY = import.meta.env.VITE_VWORLD_KEY;
// 지도 시설물은 위치 자료가 있는 시설만(마커·목록 같은 기준).
const NO_ADDED = [];
const NO_GRIDS = {};
const NO_TYPES = {};
// 부족 격자 — 인구밀도 격자 색과 겹치지 않게 채움 없이 굵은 점선 테두리로만 그린다.
const GAP_STYLE = { color: "#111827", weight: 2, dashArray: "5 3", fill: false, interactive: false };
const hasLocation = (f) => Number.isFinite(f.lat) && Number.isFinite(f.lng);
const vworldUrl = (layer) =>
  VWORLD_KEY
    ? `https://api.vworld.kr/req/wmts/1.0.0/${VWORLD_KEY}/${layer}/{z}/{y}/{x}.png`
    : `https://xdworld.vworld.kr/2d/${layer}/service/{z}/{x}/{y}.png`;

const MAP_THEMES = [
  { id: "vw-midnight", label: "다크", url: vworldUrl("midnight"), maxZoom: 19 },
  { id: "vw-base", label: "일반", url: vworldUrl("Base"), maxZoom: 19 },
  // 회색(gray)은 공개 타일 서버 미제공 — 인증키(공식 API)일 때만 노출
  ...(VWORLD_KEY ? [{ id: "vw-gray", label: "회색", url: vworldUrl("gray"), maxZoom: 19 }] : [])
];
// 기본: 야간 — 다크 톤이라 대시보드와 정합, 지명이 한글로 표기됨.
const DEFAULT_THEME_ID = "vw-midnight";

// 소멸위험지수(낮을수록 위험) 등급 — 지역 현황 카드·리포트와 같은 공용 기준(한국고용정보원 2025 소멸위험분류).
export { RISK_GRADES, riskGrade };

// 추천 시설 표시 — 순위 번호, 크기 = 생활인구 효과, 진하기 = 순위(고른 곳 가장 진함).
// 이름표("시설 · 방안 · 사용률 a% → b~c%")는 순위 높은 것부터 위·아래·오른쪽·왼쪽 가운데 앞서 놓은 이름표·표시와 겹치지 않는 쪽에 둔다.
const LABEL_H = 22;
const labelWidth = (text) => [...text].reduce((sum, ch) => sum + (/[가-힣]/.test(ch) ? 12.5 : 7.5), 18); // 12px 글꼴 기준 대략 폭
// 자리 후보 — 위·아래·오른쪽·왼쪽, 그다음 위·아래의 오른쪽·왼쪽 치우침(표시 가장자리에 맞춤).
const LABEL_DIRS = ["top", "bottom", "right", "left", "top-r", "top-l", "bottom-r", "bottom-l"];
function labelBox(pt, size, w, dir) {
  const above = [pt.y - size / 2 - 4 - LABEL_H, pt.y - size / 2 - 4];
  const below = [pt.y + size / 2 + 4, pt.y + size / 2 + 4 + LABEL_H];
  const [v, h] = dir.split("-");
  if (dir === "right") return [pt.x + size / 2 + 6, pt.y - LABEL_H / 2, pt.x + size / 2 + 6 + w, pt.y + LABEL_H / 2];
  if (dir === "left") return [pt.x - size / 2 - 6 - w, pt.y - LABEL_H / 2, pt.x - size / 2 - 6, pt.y + LABEL_H / 2];
  const [y0, y1] = v === "top" ? above : below;
  const x0 = h === "r" ? pt.x - size / 2 : h === "l" ? pt.x + size / 2 - w : pt.x - w / 2;
  return [x0, y0, x0 + w, y1];
}
const overlaps = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
const escapeHtml = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// 왼쪽 위 플로팅 패널이 가리는 자리 — 범위 맞춤 여백과 이름표 자리 고르기에서 뺀다.
const panelBox = (map) => {
  const el = map.getContainer().parentElement?.querySelector(".map-float-tl");
  return el ? [0, 0, el.offsetLeft + el.offsetWidth + 8, el.offsetTop + el.offsetHeight + 8] : null;
};

function drawReco(map, layer, { items, selected, onPick }, regionName, showLabels) {
  layer.clearLayers();
  const located = items.filter((it) => hasLocation(it.facility) && chosenOf(it));
  if (!located.length) return;
  const size = map.getSize();
  const maxLiving = Math.max(...located.map((it) => it.forecast.living), 1);
  const marks = located.map((it) => { const q = map.latLngToContainerPoint([it.facility.lat, it.facility.lng]); return [q.x - 20, q.y - 20, q.x + 20, q.y + 20]; });
  const panel = panelBox(map);
  const inside = (bx) => bx[0] >= 4 && bx[1] >= 4 && bx[2] <= size.x - 4 && bx[3] <= size.y - 4 && !(panel && overlaps(panel, bx));
  const placed = [];
  [...located].sort((a, b) => (a.id === selected?.id ? -1 : b.id === selected?.id ? 1 : a.rank - b.rank)).forEach((it) => {
    const c = chosenOf(it);
    const cls = it.id === selected?.id ? "sel" : it.rank <= 3 ? "top" : "rest";
    const px = Math.round(24 + 22 * Math.sqrt(it.forecast.living / maxLiving));
    const text = `${shortName(it, regionName)} · ${c.planType} · 사용률 ${it.util}% → ${pctRange(c.utilAfter)}`;
    const pt = map.latLngToContainerPoint([it.facility.lat, it.facility.lng]);
    const w = labelWidth(text);
    const free = LABEL_DIRS.find((d) => {
      const bx = labelBox(pt, px, w, d);
      return inside(bx) && !placed.some((p) => overlaps(p, bx)) && !marks.some((m, k) => located[k].id !== it.id && overlaps(m, bx));
    });
    // 빈자리가 없으면 고른 시설만 위에 두고 나머지는 순위 번호만(이름은 표시 제목으로)
    const dir = free ?? (cls === "sel" ? LABEL_DIRS.find((d) => inside(labelBox(pt, px, w, d))) ?? "top" : null);
    if (dir) placed.push(labelBox(pt, px, w, dir));
    const tip = showLabels && dir ? `<div class="reco-tip ${dir}${cls === "sel" ? " sel" : ""}">${escapeHtml(text)}</div>` : "";
    // 추가 시설 순위 표식은 유형 색 테두리(같은 자리의 시설 층 표식을 덮으므로 누르면 그 3줄 팝업도 연다)
    const border = recoMarkerBorder(it);
    const ring = border ? `;border:3px solid ${border}` : "";
    const icon = L.divIcon({ className: "", html: `<div class="reco-mk-wrap">${tip}<div class="reco-mk ${cls}" style="width:${px}px;height:${px}px${ring}">${it.rank}</div></div>`, iconSize: [px, px], iconAnchor: [px / 2, px / 2] });
    L.marker([it.facility.lat, it.facility.lng], { icon, keyboard: true, title: `${it.rank}순위 ${shortName(it, regionName)}`, zIndexOffset: cls === "sel" ? 1000 : 100 - it.rank * 10 })
      .on("click", () => recoMarkerClick(it, { onPick, openPopup: (at, html) => L.popup().setLatLng(at).setContent(html).openOn(map) }))
      .addTo(layer);
  });
}

/**
 * @param {{ appData: object, currentRegion: object, setCurrentRegion: Function, allowSeed: boolean,
 *   searchText: string, onSearch: Function, overlayNote: string|null, resizeKey: string,
 *   reco?: { items: object[], selected: object|null, onPick: Function } }} props
 * overlayNote: 예시 오버레이가 없을 때 플로팅 패널 안내. resizeKey: 바뀌면 지도 크기를 다시 계산한다.
 * reco: ④ 추천 사업(1~5순위·추가 시설)과 고른 사업 — 시설 층에 추천 표시를 그리고, 누르면 ④가 함께 바뀐다.
 * added: ③ 시설 추가로 넣은 계획 시설(데모 표시만). picking이면 지도를 누르거나 Enter(지도 가운데)로 onPickLocation({ lat, lng }),
 * draftAt: 고른 위치의 임시 표식.
 * grids: 지역 ID → 시·군·구 경계로 자른 격자(regionGrid.js, 데모 표시만). 격자 층·상세 목록·부족 판정이 같은 결과를 쓴다.
 * gap: { cells, radiusKm } 지금 시설 기준 부족 격자와 기준 거리. convertedTypes: 전환한 기존 시설 ID → 새 유형(표식 색).
 */
export default function SimulatorMap({ appData, currentRegion, setCurrentRegion, allowSeed, searchText, onSearch, overlayNote, resizeKey, reco = null,
  added = NO_ADDED, picking = false, draftAt = null, onPickLocation, grids = NO_GRIDS, gap = null, convertedTypes = NO_TYPES }) {
  const [layerVis, setLayerVis] = useState({ markers: true, grid: true, gap: false, facilities: true, labels: true });
  // 지도 베이스 테마 (한글 지명을 제공하는 VWorld 타일)
  const [mapTheme, setMapTheme] = useState(DEFAULT_THEME_ID);

  const mapContainerRef = useRef(null);
  const mapRef = useRef(null);
  const tileLayerRef = useRef(null);
  const markerLayerRef = useRef(null);
  const gridLayerRef = useRef(null);
  const gapLayerRef = useRef(null);
  const facilityLayerRef = useRef(null);
  const recoLayerRef = useRef(null);
  const draftLayerRef = useRef(null);
  const recoViewRef = useRef({ regionId: null, sizeKey: "", ids: "", selectedId: null });

  // 지도 1회 초기화 — 줌 컨트롤은 우하단, 레이어 토글은 커스텀 플로팅 패널이 담당
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return undefined;

    // 기본 attribution 컨트롤 비활성 — 출처는 좌하단 ⓘ 접이식 패널(.map-attribution)이 담당 (OSM 공간 제약 표기 방식)
    const map = L.map(mapContainerRef.current, { zoomControl: false, attributionControl: false }).setView(
      [35.1, 126.9],
      8
    );
    L.control.zoom({ position: "bottomright" }).addTo(map);

    // 베이스 타일은 mapTheme 전환 effect가 생성·교체한다 (여기선 미생성)

    const markerLayer = L.layerGroup();
    const gridLayer = L.layerGroup();
    const gapLayer = L.layerGroup();
    const facilityLayer = L.layerGroup();
    const recoLayer = L.layerGroup();
    const draftLayer = L.layerGroup();

    markerLayer.addTo(map);
    gridLayer.addTo(map);
    gapLayer.addTo(map);
    facilityLayer.addTo(map);
    recoLayer.addTo(map);
    draftLayer.addTo(map);
    draftLayerRef.current = draftLayer;
    markerLayerRef.current = markerLayer;
    gridLayerRef.current = gridLayer;
    gapLayerRef.current = gapLayer;
    facilityLayerRef.current = facilityLayer;
    recoLayerRef.current = recoLayer;
    mapRef.current = map;

    setTimeout(() => map.invalidateSize(), 100);

    return () => {
      map.remove();
      mapRef.current = null;
      tileLayerRef.current = null;
      markerLayerRef.current = null;
      gridLayerRef.current = null;
      gapLayerRef.current = null;
      facilityLayerRef.current = null;
      recoLayerRef.current = null;
      draftLayerRef.current = null;
    };
    // 지도 인스턴스는 마운트 1회만 만든다 — 피처는 아래 적재 effect가 따로 채운다.
    // (지도를 다시 만들면 베이스 타일·레이어 토글 상태를 다시 맞춰야 해서 깨지기 쉽다.)
  }, []);

  // 오버레이 피처 적재 — 데모 OFF에서는 예시 마커·격자·시설물을 레이어에 **넣지 않는다**
  // (예전엔 CSS로 leaflet pane을 통째로 가렸다 — 그러면 왜 비었는지 읽히지 않고 팝업까지 죽는다).
  // 레이어 그룹과 지도 인스턴스는 그대로라 표시 레이어 토글·줌·테마는 계속 조작 가능하다.
  useEffect(() => {
    const markerLayer = markerLayerRef.current;
    const gridLayer = gridLayerRef.current;
    const facilityLayer = facilityLayerRef.current;
    if (!markerLayer || !gridLayer || !facilityLayer) return;

    markerLayer.clearLayers();
    gridLayer.clearLayers();
    facilityLayer.clearLayers();
    if (!allowSeed) return;

    // 시설물 공간정보 표시 — 정주여건·스마트팜 시설의 위치와 데이터를 표출 (레이어 적층). 색은 범례와 같은 시설 유형 색.
    (appData.facilities ?? []).filter(hasLocation).forEach((f) => {
      const fType = convertedTypes[f.id] ?? f.type;
      const fColor = facilityColor(fType);
      const fMarker = L.circleMarker([f.lat, f.lng], {
        radius: 6,
        fillColor: fColor,
        color: "#0b1220",
        weight: 1,
        opacity: 1,
        fillOpacity: 0.9
      });
      fMarker.bindPopup(`
        <div style="font-family: 'Inter', sans-serif;">
          <h4 style="margin-bottom:6px; color:var(--text-primary);"><span aria-hidden="true" style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${fColor};margin-right:6px;"></span>${f.name}</h4>
          <p style="font-size:12px; margin: 2px 0;">시설 유형: <strong>${fType}</strong></p>
          <p style="font-size:12px; margin: 2px 0;">${f.metric}</p>
          <p style="font-size:12px; margin: 2px 0;">운영 예산: ${Number.isFinite(f.operating_budget) ? `<strong>${f.operating_budget}억</strong>` : "예산 자료 등록"}</p>
        </div>
      `);
      fMarker.addTo(facilityLayer);
    });
    // 추가 시설 — 흰 바탕 + 유형 색 굵은 테두리(같은 팝업 마크업)
    added.filter(hasLocation).forEach((f) => {
      const fColor = facilityColor(f.type);
      L.circleMarker([f.lat, f.lng], { radius: 7, fillColor: "#ffffff", color: fColor, weight: 3, opacity: 1, fillOpacity: 1 })
        .bindPopup(addedPopupHtml(f))
        .addTo(facilityLayer);
    });

    appData.regions.forEach((region) => {
      const grade = riskGrade(region.riskIndex);
      const color = grade.markerColor;
      const marker = L.circleMarker([region.lat, region.lng], {
        radius: 10,
        fillColor: color,
        color: "#ffffff",
        weight: 1,
        opacity: 1,
        fillOpacity: 0.8
      });
      marker.bindPopup(`
        <div style="font-family: 'Inter', sans-serif;">
          <h4 style="margin-bottom:6px; color:var(--text-primary);"><span aria-hidden="true" style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${color};margin-right:6px;"></span>${region.name}</h4>
          <p style="font-size:12px; margin: 2px 0;">인구수: <strong>${region.population.toLocaleString()}명</strong></p>
          <p style="font-size:12px; margin: 2px 0;">위험지수: <strong>${region.riskIndex}</strong> (${grade.label})</p>
          <p style="font-size:11px; margin-top:6px; color: var(--text-muted);">우측 패널에서 정책 변수를 설정하세요.</p>
        </div>
      `);
      marker.on("click", () => setCurrentRegion(region));
      marker.addTo(markerLayer);
    });

    // 인구밀도 격자 — 고른 지역의 격자만 그린다(지도를 축소해도 다른 지역 격자는 없다).
    (grids[currentRegion?.id] ?? []).forEach((cell) => {
      const rect = L.polygon(cell.parts, {
        color: "#0b1220",
        weight: 0.5,
        fillColor: densityColor(cell.density),
        fillOpacity: 0.55
      });
      rect.bindPopup(
        `<div style="font-family:'Inter',sans-serif;font-size:12px;">` +
          `격자 ${cell.gridId}<br/>㎢당 인구밀도: <strong>${Math.round(cell.density)}</strong></div>`
      );
      rect.addTo(gridLayer);
    });

  }, [appData, setCurrentRegion, allowSeed, added, grids, convertedTypes, currentRegion?.id]);

  // 부족 격자 — 지금 시설 기준으로 기준 거리 밖이면서 대상 인구가 기준 이상인 격자(데모 표시만)
  useEffect(() => {
    const gapLayer = gapLayerRef.current;
    if (!gapLayer) return;
    gapLayer.clearLayers();
    if (!allowSeed || !gap) return;
    gap.cells.forEach((cell) => L.polygon(cell.parts, GAP_STYLE).addTo(gapLayer));
  }, [allowSeed, gap]);

  // 위치 선택 — 지도를 누르거나, 지도에 초점을 두고 Enter(지도 가운데). 선택하는 동안 십자 커서·팝업 닫기.
  const pickRef = useRef(onPickLocation);
  pickRef.current = onPickLocation;
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !picking) return undefined;
    const container = map.getContainer();
    const pick = (latlng) => { map.closePopup(); pickRef.current?.({ lat: latlng.lat, lng: latlng.lng }); };
    const onClick = (e) => pick(e.latlng);
    const onKey = (e) => { if (e.key === "Enter" && e.target === container) { e.preventDefault(); pick(map.getCenter()); } };
    map.closePopup();
    container.classList.add("is-picking");
    map.on("click", onClick);
    container.addEventListener("keydown", onKey);
    return () => {
      container.classList.remove("is-picking");
      map.off("click", onClick);
      container.removeEventListener("keydown", onKey);
    };
  }, [picking]);

  // 고른 위치의 임시 표식(추가 전)
  useEffect(() => {
    const layer = draftLayerRef.current;
    if (!layer) return;
    layer.clearLayers();
    if (draftAt) L.circleMarker([draftAt.lat, draftAt.lng], { radius: 8, color: "#ffffff", weight: 2, dashArray: "3 3", fillOpacity: 0, interactive: false }).addTo(layer);
  }, [draftAt]);

  // 베이스 테마 전환 — 기존 타일 제거 후 신규 타일 추가(오버레이는 별도 pane이라 위 유지)
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const def = MAP_THEMES.find((t) => t.id === mapTheme) ?? MAP_THEMES[0];
    if (tileLayerRef.current) map.removeLayer(tileLayerRef.current);
    // subdomains에 undefined를 넘기면 Leaflet 기본값('abc')을 덮어써 크래시 — 미정의 시 키 자체를 생략
    const tileOpts = { maxZoom: def.maxZoom };
    if (def.subdomains) tileOpts.subdomains = def.subdomains;
    const tile = L.tileLayer(def.url, tileOpts);
    tile.addTo(map);
    tile.bringToBack();
    tileLayerRef.current = tile;
  }, [mapTheme]);

  // 레이어 토글 반영
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const sync = (layer, visible) => {
      if (!layer) return;
      if (visible) map.addLayer(layer);
      else map.removeLayer(layer);
    };
    sync(markerLayerRef.current, layerVis.markers);
    sync(gridLayerRef.current, layerVis.grid);
    sync(gapLayerRef.current, layerVis.gap);
    sync(facilityLayerRef.current, layerVis.facilities);
    sync(recoLayerRef.current, layerVis.facilities);
  }, [layerVis]);

  // 선택 지자체로 지도 이동
  useEffect(() => {
    if (mapRef.current) {
      mapRef.current.panTo([currentRegion.lat, currentRegion.lng], {
        animate: !prefersReducedMotion()
      });
    }
  }, [currentRegion]);

  // STAGE③ 재펼침/잠금해제 시 지도 크기 재계산 (display:none·blur 해제 후 타일 깨짐 방지)
  const [sizeTick, setSizeTick] = useState(0);
  useEffect(() => {
    if (!mapRef.current) return undefined;
    const t = setTimeout(() => { mapRef.current?.invalidateSize(); setSizeTick((n) => n + 1); }, 200);
    return () => clearTimeout(t);
  }, [resizeKey]);
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return undefined;
    const onResize = () => setSizeTick((n) => n + 1);
    // 크기나 확대 단계가 바뀌면 이름표 자리를 다시 고른다(범위는 다시 맞추지 않음).
    map.on("resize zoomend", onResize);
    return () => map.off("resize zoomend", onResize);
  }, []);

  // 추천 표시 — 지역·추천 사업·지도 크기가 바뀌면 추천 시설에 범위를 맞추고, 다른 곳에서 고르면 그 시설로 옮긴 뒤
  // 화면 좌표로 이름표 자리를 고른다(이름표 자리를 이동 뒤 좌표로 고르려고 애니메이션 없이).
  const recoItems = reco?.items ?? [];
  const recoSelected = reco?.selected ?? null;
  useEffect(() => {
    const map = mapRef.current;
    const layer = recoLayerRef.current;
    if (!map || !layer) return;
    const located = recoItems.filter((it) => hasLocation(it.facility));
    if (!allowSeed || !located.length) { layer.clearLayers(); recoViewRef.current = { regionId: null, sizeKey: "", ids: "", selectedId: null }; return; }
    map.invalidateSize();
    const sz = map.getSize();
    const view = { regionId: currentRegion.id, sizeKey: `${sz.x}x${sz.y}`, ids: located.map((it) => it.id).join(","), selectedId: recoSelected?.id ?? null };
    const prev = recoViewRef.current;
    if (prev.regionId !== view.regionId || prev.sizeKey !== view.sizeKey || prev.ids !== view.ids) {
      const panel = panelBox(map);
      map.fitBounds(L.latLngBounds(located.map((it) => [it.facility.lat, it.facility.lng])),
        { paddingTopLeft: [(panel?.[2] ?? 0) + 60, 80], paddingBottomRight: [80, 80], maxZoom: 11, animate: false });
    } else if (prev.selectedId !== view.selectedId && recoSelected && hasLocation(recoSelected.facility)) {
      // 고른 시설을 플로팅 패널 오른쪽 빈 자리 가운데로
      const pt = map.latLngToContainerPoint([recoSelected.facility.lat, recoSelected.facility.lng]);
      const left = panelBox(map)?.[2] ?? 0;
      map.panBy([pt.x - (left + sz.x) / 2, pt.y - sz.y / 2], { animate: false });
    }
    recoViewRef.current = view;
    drawReco(map, layer, { items: located, selected: recoSelected, onPick: reco.onPick }, currentRegion.name, layerVis.labels);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- 고른 사업·추천 행·크기·이름표 표시가 바뀔 때만 다시 그린다
  }, [recoItems, recoSelected, allowSeed, currentRegion.id, layerVis.labels, sizeTick]);

  return (
    <div className="sim-map-wrap" data-slot="sim.map">
      <div
        id="map"
        ref={mapContainerRef}
        role="region"
        aria-label="VWorld 지자체 소멸위험·인구밀도·시설물 지도"
        aria-describedby="map-accessible-summary"
      ></div>
      <p id="map-accessible-summary" className="sr-only mock-data-output">
        {allowSeed
          ? `현재 선택 지역은 ${currentRegion.name}, 위험지수 ${currentRegion.riskIndex}, ${riskGrade(currentRegion.riskIndex).label}입니다.`
          : `현재 선택 지역은 ${currentRegion.name}입니다. ${overlayNote ?? ""}`}
        위험등급 마커 {layerVis.markers ? "표시" : "숨김"}, 인구밀도 격자 {layerVis.grid ? "표시" : "숨김"},
        시설물 {layerVis.facilities ? "표시" : "숨김"} 상태입니다. 지역은 오른쪽 지자체 목록에서 키보드로 선택할 수 있습니다.
        {picking ? " 시설 위치 선택 중입니다. 화살표로 지도를 옮긴 뒤 Enter를 누르면 지도 가운데가 선택됩니다." : ""}
      </p>
      {/* 플로팅: 검색 + 레이어 + 범례 */}
      <div className="map-float map-float-tl">
        <div className="map-float-search">
          <i className="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
          <input
            type="text"
            placeholder="지자체 검색"
            value={searchText}
            onChange={(e) => onSearch(e.target.value)}
            aria-label="지자체 검색"
          />
        </div>
        <div className="map-float-section-label">표시 레이어</div>
        {overlayNote && <p className="map-theme-note">{overlayNote}</p>}
        <label className="map-float-toggle">
          <input
            type="checkbox"
            checked={layerVis.markers}
            onChange={(e) => setLayerVis((v) => ({ ...v, markers: e.target.checked }))}
          />
          위험등급 마커
        </label>
        <label className="map-float-toggle">
          <input
            type="checkbox"
            checked={layerVis.grid}
            onChange={(e) => setLayerVis((v) => ({ ...v, grid: e.target.checked }))}
          />
          인구밀도 격자
        </label>
        <label className="map-float-toggle">
          <input
            type="checkbox"
            checked={layerVis.gap}
            onChange={(e) => setLayerVis((v) => ({ ...v, gap: e.target.checked }))}
          />
          부족 격자
        </label>
        <label className="map-float-toggle">
          <input
            type="checkbox"
            checked={layerVis.facilities}
            onChange={(e) => setLayerVis((v) => ({ ...v, facilities: e.target.checked }))}
          />
          시설·추천 순위
        </label>
        <label className="map-float-toggle">
          <input
            type="checkbox"
            checked={layerVis.labels}
            onChange={(e) => setLayerVis((v) => ({ ...v, labels: e.target.checked }))}
          />
          시설 이름·사용률
        </label>
        <div className="map-float-section-label">지도 테마</div>
        <div className="map-theme-switch">
          {MAP_THEMES.map((t) => (
            <button
              key={t.id}
              type="button"
              className={"map-theme-btn" + (mapTheme === t.id ? " active" : "")}
              aria-pressed={mapTheme === t.id}
              onClick={() => setMapTheme(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="map-float-section-label">소멸위험지수</div>
        <div className="map-float-legend" aria-label="소멸위험지수 등급 범례">
          {RISK_GRADES.map((grade) => (
            <span key={grade.label} className="legend-item">
              <span className="legend-swatch" style={{ backgroundColor: grade.markerColor }} aria-hidden="true"></span>
              {grade.label} ({grade.rangeLabel})
            </span>
          ))}
        </div>

        <div className="map-float-section-label">생활인구 효과</div>
        <div className="map-float-legend" aria-label="추천 시설 표시 크기 범례">
          <span className="legend-item"><span className="reco-legend-dot" style={{ width: 12, height: 12 }} aria-hidden="true"></span>작음</span>
          <span className="legend-item"><span className="reco-legend-dot" style={{ width: 22, height: 22 }} aria-hidden="true"></span>큼</span>
        </div>

        <div className="map-float-section-label">시설 유형</div>
        <div className="map-float-legend" aria-label="시설 유형 범례">
          {ADDABLE_TYPES.map((type) => (
            <span key={type} className="legend-item">
              <span className="legend-swatch is-round" style={{ backgroundColor: facilityColor(type) }} aria-hidden="true"></span>
              {type}
            </span>
          ))}
          <span className="legend-item">
            <span className="legend-swatch is-round is-added" aria-hidden="true"></span>
            추가 시설
          </span>
        </div>

        <div className="map-float-section-label">인구밀도(㎢당)</div>
        <div className="map-float-legend" aria-label="인구밀도 범례">
          {DENSITY_LEGEND.map((d) => (
            <span key={d.label} className="legend-item">
              <span className="legend-swatch" style={{ backgroundColor: d.color }} aria-hidden="true"></span>
              {d.label}
            </span>
          ))}
        </div>

        <div className="map-float-section-label">부족 격자</div>
        <div className="map-float-legend" aria-label="부족 격자 범례">
          <span className="legend-item">
            <span className="legend-swatch is-gap" aria-hidden="true"></span>
            {gap?.radiusKm ?? 3}km 밖 · {MIN_TARGET_POP}명 이상
          </span>
        </div>
      </div>

      {/* 지도 출처 — 접이식 표기(ⓘ hover/포커스 시 펼침). 활성 타일 소스별 표기 의무 준수 */}
      <div className="map-attribution" tabIndex={0} aria-label="지도 출처 정보">
        <i className="fa-solid fa-circle-info" aria-hidden="true"></i>
        <span className="map-attribution-text">
          ©{" "}
          <a href="https://www.vworld.kr" target="_blank" rel="noreferrer">
            VWorld
          </a>{" "}
          · 국토교통부 · 위치 ©{" "}
          <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">
            OpenStreetMap
          </a>{" "}
          contributors
        </span>
      </div>
    </div>
  );
}

/** 지도 시설물·선택 지역 격자 상세 — 데모 표시에서만 목록, 그 밖에는 같은 자리 안내. */
export function SimulatorMapDetails({ appData, currentRegion, allowSeed, note, grids = NO_GRIDS }) {
  const facilities = usePager(allowSeed ? (appData.facilities ?? []).filter(hasLocation) : []);
  const cells = usePager(allowSeed ? grids[currentRegion.id] ?? [] : [], undefined, currentRegion.id);
  return (
    <details className="map-data-details" data-slot="sim.map.details">
      <summary>지도 시설물·선택 지역 격자 정보</summary>
      <div className="map-data-grid">
        <section>
          <h4>시설물</h4>
          {allowSeed ? (
            <>
              <ul>
                {facilities.pageRows.map((facility) => (
                  <li key={`${facility.name}-${facility.lat}-${facility.lng}`}>
                    <strong>{facility.name}</strong> — {facility.type}, {facility.metric}{Number.isFinite(facility.operating_budget) ? `, 운영 예산 ${facility.operating_budget}억` : ""}
                  </li>
                ))}
              </ul>
              <TablePager {...facilities.pager} />
            </>
          ) : (
            <PendingData text={note} />
          )}
        </section>
        <section>
          <h4>{currentRegion.name} 인구밀도 격자</h4>
          {allowSeed ? (
            <>
              <ul>
                {cells.pageRows.map((cell) => (
                  <li key={cell.gridId}>격자 {cell.gridId} — ㎢당 {Math.round(cell.density)}명</li>
                ))}
              </ul>
              <TablePager {...cells.pager} />
            </>
          ) : (
            <PendingData text={note} />
          )}
        </section>
      </div>
    </details>
  );
}
