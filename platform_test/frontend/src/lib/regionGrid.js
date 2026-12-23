// 시·군·구 경계로 자른 정사각 격자 — 지도 격자 층·격자 상세 목록·접근 거리 부족 판정이 이 결과 하나를 같이 쓴다.
// 경계는 백엔드 행정구역경계(GeoJSON Polygon·MultiPolygon, [경도, 위도])이고, 칸마다 경계와 겹치는 땅 조각만 남긴다.
// 섬이 여럿인 지역은 다각형(섬)마다 따로 잘라 조각으로 모은다. 칸 중심이 아니라 실제 겹침으로 칸을 남긴다.

/** 긴 변을 나누는 칸 수. */
export const GRID_CELLS = 16;
const KM_PER_LAT = 110.57;
const KM_PER_LNG_EQ = 111.32;
// 격자 원점을 경계 외접 사각형보다 조금 바깥으로 둬 경계 꼭짓점이 칸 선 위에 놓이지 않게 한다.
const ORIGIN_NUDGE = 1e-7;
const MIN_PIECE_KM2 = 1e-6;

const kmPerLng = (lat) => KM_PER_LNG_EQ * Math.cos((lat * Math.PI) / 180);

const signedArea = (ring) =>
  ring.reduce((sum, [x1, y1], k) => {
    const [x2, y2] = ring[(k + 1) % ring.length];
    return sum + x1 * y2 - x2 * y1;
  }, 0) / 2;

/** 닫는 점(처음과 같은 마지막 점)을 뺀 열린 고리, 반시계 방향. */
function openCcw(ring) {
  const last = ring[ring.length - 1];
  const open = ring.length > 1 && last[0] === ring[0][0] && last[1] === ring[0][1] ? ring.slice(0, -1) : ring;
  return signedArea(open) < 0 ? [...open].reverse() : open;
}

/** 고리 면적(㎢) — 고리 가운데 위도에서 경도 1도 길이를 잡는 평면 근사(거리 계산과 같은 축척). */
export function ringAreaKm2(ring) {
  const open = openCcw(ring);
  if (open.length < 3) return 0;
  const lat = open.reduce((s, p) => s + p[1], 0) / open.length;
  return Math.abs(signedArea(open)) * kmPerLng(lat) * KM_PER_LAT;
}

function pointInRing([x, y], ring) {
  let inside = false;
  for (let a = 0, b = ring.length - 1; a < ring.length; b = a, a += 1) {
    const [xa, ya] = ring[a];
    const [xb, yb] = ring[b];
    if (ya > y !== yb > y && x < ((xb - xa) * (y - ya)) / (yb - ya) + xa) inside = !inside;
  }
  return inside;
}

/**
 * 사각 칸과 고리의 겹친 땅 조각들 — 칸을 지나는 고리 구간을 칸 둘레(반시계)로 이어 닫는다(Weiler–Atherton).
 * 오목한 해안이 칸을 가르면 조각이 여럿 나온다.
 * @param {number[][]} ring [경도, 위도] 고리(닫힘 여부·방향 무관)
 * @param {[[number, number], [number, number]]} bounds [[남, 서], [북, 동]]
 * @returns {number[][][]} 열린 반시계 고리 목록([경도, 위도])
 */
export function clipRing(ring, [[s, w], [n, e]]) {
  const pts = openCcw(ring);
  if (pts.length < 3) return [];
  const inside = ([x, y]) => x > w && x < e && y > s && y < n;
  // 칸 둘레 위치(0~4, 반시계: 아래 → 오른쪽 → 위 → 왼쪽)
  const perim = ([x, y]) => {
    if (Math.abs(y - s) < 1e-12) return (x - w) / (e - w);
    if (Math.abs(x - e) < 1e-12) return 1 + (y - s) / (n - s);
    if (Math.abs(y - n) < 1e-12) return 2 + (e - x) / (e - w);
    return 3 + (n - y) / (n - s);
  };
  const corners = [[w, s], [e, s], [e, n], [w, n]];

  // 고리의 칸 안 구간: [들어온 점, 안쪽 꼭짓점…, 나간 점]
  const start = pts.findIndex((p) => !inside(p));
  if (start < 0) return [pts];
  const order = [...pts.slice(start), ...pts.slice(0, start)];
  const paths = [];
  let path = null;
  for (let k = 0; k < order.length; k += 1) {
    const p = order[k];
    const q = order[(k + 1) % order.length];
    const hit = segmentInBox(p, q, w, s, e, n);
    if (!hit) continue;
    const [t0, t1] = hit;
    const lerp = (t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
    if (!inside(p)) path = [lerp(t0)];
    if (inside(q)) path.push(q);
    else {
      path.push(lerp(t1));
      paths.push(path);
      path = null;
    }
  }
  if (!paths.length) return pointInRing([(w + e) / 2, (s + n) / 2], pts) ? [corners] : [];

  const entries = paths.map((pa) => perim(pa[0]));
  const used = new Set();
  const out = [];
  for (let first = 0; first < paths.length; first += 1) {
    if (used.has(first)) continue;
    const piece = [];
    let cur = first;
    while (!used.has(cur)) {
      used.add(cur);
      piece.push(...paths[cur]);
      const exit = perim(paths[cur][paths[cur].length - 1]);
      // 나간 점에서 둘레를 반시계로 돌아 가장 먼저 만나는 들어온 점까지, 지나는 모서리를 더한다.
      const ahead = (t) => (((t - exit) % 4) + 4) % 4;
      const next = entries.reduce((best, t, idx) => (ahead(t) < ahead(entries[best]) ? idx : best), 0);
      [0, 1, 2, 3]
        .filter((c) => ahead(c) > 0 && ahead(c) < ahead(entries[next]))
        .sort((a, b) => ahead(a) - ahead(b))
        .forEach((c) => piece.push(corners[c]));
      cur = next;
    }
    if (piece.length >= 3 && Math.abs(signedArea(piece)) > 0) out.push(piece);
  }
  return out;
}

/** 선분 p→q 가운데 칸 안에 드는 매개변수 구간 [t0, t1](없으면 null) — Liang–Barsky. */
function segmentInBox([x0, y0], [x1, y1], w, s, e, n) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  let t0 = 0;
  let t1 = 1;
  for (const [p, q] of [[-dx, x0 - w], [dx, e - x0], [-dy, y0 - s], [dy, n - y0]]) {
    if (p === 0) {
      if (q < 0) return null;
      continue;
    }
    const r = q / p;
    if (p < 0) t0 = Math.max(t0, r);
    else t1 = Math.min(t1, r);
    if (t0 > t1) return null;
  }
  return t0 < t1 ? [t0, t1] : null;
}

/**
 * 합성 인구밀도(㎢당, 시연 자료 표시 전용) — 지역 인구·위험지수로 기준값을 잡고 격자 가운데에서 멀수록 줄인다.
 * 식: max(5, round(base × (1.1 − 0.36 × dn + ((i × cols + j) mod 3) × 0.05))),
 *     base = 인구 / 1000 × (1 − 위험지수) × 2.2, dn = (|i − ci| + |j − cj|) / (ci + cj), ci = (rows − 1) / 2, cj = (cols − 1) / 2.
 * 난수·시드 값 없이 칸 위치만으로 정해진다. 3×3이면 이전 중심점 격자 식과 같은 값이다.
 */
export function gridDensity(region, i, j, rows, cols) {
  const base = (region.population / 1000) * (1 - region.riskIndex) * 2.2;
  const ci = (rows - 1) / 2;
  const cj = (cols - 1) / 2;
  const dn = ci + cj > 0 ? (Math.abs(i - ci) + Math.abs(j - cj)) / (ci + cj) : 0;
  return Math.max(5, Math.round(base * (1.1 - 0.36 * dn + ((i * cols + j) % 3) * 0.05)));
}

const polygonsOf = (geometry) =>
  geometry?.type === "Polygon" ? [geometry.coordinates] : geometry?.type === "MultiPolygon" ? geometry.coordinates : [];

function geometryBox(polygons) {
  const xs = [];
  const ys = [];
  polygons.forEach((rings) => rings[0].forEach(([x, y]) => { xs.push(x); ys.push(y); }));
  return { w: Math.min(...xs), e: Math.max(...xs), s: Math.min(...ys), n: Math.max(...ys) };
}

/** 조각 안의 대표점 — 무게중심이 땅 안이면 그 점, 아니면 조각 안 표본점 가운데 무게중심에 가장 가까운 점. */
function interiorPoint(rings) {
  const [outer, ...holes] = rings;
  const isLand = (pt) => pointInRing(pt, outer) && !holes.some((h) => pointInRing(pt, h));
  const a = signedArea(outer);
  const c = outer.reduce((acc, [x1, y1], k) => {
    const [x2, y2] = outer[(k + 1) % outer.length];
    const f = x1 * y2 - x2 * y1;
    return [acc[0] + (x1 + x2) * f, acc[1] + (y1 + y2) * f];
  }, [0, 0]).map((v) => v / (6 * a));
  if (isLand(c)) return c;
  const xs = outer.map((p) => p[0]);
  const ys = outer.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const STEPS = 12;
  let best = null;
  for (let u = 0; u < STEPS; u += 1) {
    for (let v = 0; v < STEPS; v += 1) {
      const pt = [x0 + ((u + 0.5) * (x1 - x0)) / STEPS, y0 + ((v + 0.5) * (y1 - y0)) / STEPS];
      const d = (pt[0] - c[0]) ** 2 + (pt[1] - c[1]) ** 2;
      if (isLand(pt) && (!best || d < best.d)) best = { pt, d };
    }
  }
  return best ? best.pt : outer[0];
}

/**
 * 지역 인구 맞춤 — 칸 인구 합이 지역 인구와 같도록 모든 칸의 밀도·인구에 같은 비율(지역 인구 ÷ 칸 인구 합)을 곱한다.
 * 칸별 분포 비율은 그대로이고 반올림은 표시할 때만 한다. 지역 인구나 칸 인구 합이 없으면 그대로 돌려준다.
 */
export function scaleToPopulation(cells, population) {
  const total = cells.reduce((sum, c) => sum + c.population, 0);
  if (!(population > 0) || !(total > 0)) return cells;
  const k = population / total;
  return cells.map((c) => ({ ...c, density: c.density * k, population: c.population * k }));
}

/**
 * 경계 격자 — 외접 사각형을 긴 변 `cells`칸의 정사각(㎞) 칸으로 나누고, 칸마다 경계와 겹친 땅 조각을 담는다.
 * 칸 인구 = 합성 밀도 × 조각 면적을 지역 인구(시연 자료 regions.population)에 맞춘 값(scaleToPopulation).
 * @param {{ id: string, population: number, riskIndex: number }} region
 * @param {{ type: string, coordinates: any }} geometry GeoJSON Polygon·MultiPolygon([경도, 위도])
 * @returns {{ gridId: string, row: number, col: number, bounds: number[][], parts: number[][][][], areaKm2: number,
 *   point: { lat: number, lng: number }, density: number, population: number }[]} parts는 지도용 [위도, 경도] 고리([바깥, 구멍…])
 */
export function boundaryGrid(region, geometry, cells = GRID_CELLS) {
  const polygons = polygonsOf(geometry).filter((rings) => rings?.[0]?.length >= 3);
  if (!polygons.length) return [];
  const box = geometryBox(polygons);
  const midLat = (box.s + box.n) / 2;
  const widthKm = (box.e - box.w) * kmPerLng(midLat);
  const heightKm = (box.n - box.s) * KM_PER_LAT;
  const cellKm = Math.max(widthKm, heightKm) / cells;
  const dLng = cellKm / kmPerLng(midLat);
  const dLat = cellKm / KM_PER_LAT;
  const w0 = box.w - ORIGIN_NUDGE;
  const s0 = box.s - ORIGIN_NUDGE;
  const cols = Math.max(1, Math.ceil((box.e + ORIGIN_NUDGE - w0) / dLng));
  const rows = Math.max(1, Math.ceil((box.n + ORIGIN_NUDGE - s0) / dLat));
  const out = [];
  for (let i = 0; i < rows; i += 1) {
    for (let j = 0; j < cols; j += 1) {
      const bounds = [[s0 + i * dLat, w0 + j * dLng], [s0 + (i + 1) * dLat, w0 + (j + 1) * dLng]];
      const pieces = [];
      polygons.forEach(([outer, ...holes]) => {
        const holePieces = holes.flatMap((h) => clipRing(h, bounds));
        clipRing(outer, bounds).forEach((piece) => {
          const own = holePieces.filter((h) => pointInRing(interiorPoint([h]), piece));
          const area = ringAreaKm2(piece) - own.reduce((sum, h) => sum + ringAreaKm2(h), 0);
          if (area > MIN_PIECE_KM2) pieces.push({ rings: [piece, ...own], area });
        });
      });
      if (!pieces.length) continue;
      const areaKm2 = pieces.reduce((sum, p) => sum + p.area, 0);
      const largest = pieces.reduce((a, b) => (b.area > a.area ? b : a));
      const [lng, lat] = interiorPoint(largest.rings);
      const density = gridDensity(region, i, j, rows, cols);
      out.push({
        gridId: `${region.id.toUpperCase()}-G${i}-${j}`,
        row: i,
        col: j,
        bounds,
        parts: pieces.map((p) => p.rings.map((ring) => ring.map(([x, y]) => [y, x]))),
        areaKm2,
        point: { lat, lng },
        density,
        population: density * areaKm2
      });
    }
  }
  return scaleToPopulation(out, region.population);
}
