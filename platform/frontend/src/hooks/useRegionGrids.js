import { useEffect, useMemo, useState } from "react";
import { getBoundary, getRealdataToken } from "../components/realdata/realdataClient.jsx";
import { boundaryGrid } from "../lib/regionGrid.js";

// 지역 경계는 바뀌지 않으므로 지역마다 한 번만 받는다(실패하면 비워 다음에 다시 받는다).
const boundaryCache = new Map();

function loadBoundary(regionId) {
  if (!boundaryCache.has(regionId)) {
    const pending = getRealdataToken()
      .then((token) => getBoundary(token, regionId))
      .then((res) => {
        if (res?.status !== "ok" || !res.data?.geometry) throw new Error(res?.message ?? "행정구역 경계가 없습니다.");
        return res.data.geometry;
      })
      .catch((err) => {
        boundaryCache.delete(regionId);
        throw err;
      });
    boundaryCache.set(regionId, pending);
  }
  return boundaryCache.get(regionId);
}

/**
 * 시뮬레이터 지역별 경계 격자 — 지도 격자 층·격자 상세 목록·부족 판정이 이 결과 하나를 같이 쓴다.
 * 데모 표시에서만 경계를 받아 격자를 만든다(실데이터 표시는 빈 결과, 지도·목록은 같은 자리 그대로).
 * @returns {Record<string, ReturnType<typeof boundaryGrid>>} 지역 ID → 격자
 */
export function useRegionGrids(regions, enabled) {
  const [geometries, setGeometries] = useState({});
  const ids = regions.map((r) => r.id).join(",");
  useEffect(() => {
    if (!enabled) return undefined;
    let live = true;
    regions.forEach((region) => {
      loadBoundary(region.id)
        .then((geometry) => {
          if (live) setGeometries((prev) => (prev[region.id] === geometry ? prev : { ...prev, [region.id]: geometry }));
        })
        .catch((err) => console.error(`행정구역 경계 조회 실패: ${region.id}`, err));
    });
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- 지역 목록은 ID 묶음이 바뀔 때만 다시 받는다
  }, [ids, enabled]);
  return useMemo(
    () => (enabled
      ? Object.fromEntries(regions.filter((r) => geometries[r.id]).map((r) => [r.id, boundaryGrid(r, geometries[r.id])]))
      : {}),
    [regions, geometries, enabled]
  );
}
