"""시뮬레이터 지도용 시·군·구 경계 조회 — `geo_admin_boundary`(통계청 2013 행정구역경계) 전용 읽기 함수.

`pg_reader`의 허용 테이블(ext_*)과 분리해 이 한 질의만 둔다. SQL은 고정이고 지역 코드만 바인딩한다.
화면의 지역 ID(namwon·shinan)는 이 표의 2013년 코드와 달라 고정 대응표로 잇는다.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from src.realdata.pg_reader import RealdataUnavailable, _connect

logger = logging.getLogger(__name__)

# 화면 지역 ID → geo_admin_boundary.adm_code(2013 통계청). dts에서 adm_name 남원시·신안군 확인(2026-12-02).
BOUNDARY_CODES = {"namwon": "35050", "shinan": "36480"}
# 약 50m. 남원 1개·신안 24개 다각형 수와 면적이 원도형과 같게 남는 값(dts 대조).
SIMPLIFY_DEGREES = 0.0005
BOUNDARY_SQL = (
    "SELECT adm_name, ST_AsGeoJSON(ST_SimplifyPreserveTopology(geom_boundary, %s), 5) "
    "FROM geo_admin_boundary WHERE adm_code = %s"
)


def fetch_boundary(region_id: str) -> dict[str, Any]:
    """지역 경계를 GeoJSON 도형으로 돌려준다. 미등록 지역·행 없음·DB 오류는 RealdataUnavailable."""
    code = BOUNDARY_CODES.get(region_id)
    if code is None:
        raise RealdataUnavailable(f"경계를 등록하지 않은 지역입니다: {region_id!r}")
    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute(BOUNDARY_SQL, [SIMPLIFY_DEGREES, code])
                row = cur.fetchone()
    except RealdataUnavailable:
        raise
    except Exception as exc:  # 드라이버·연결·질의 오류를 봉투 error로 바꾼다
        logger.exception("경계 조회 실패: region=%s", region_id)
        raise RealdataUnavailable("행정구역 경계를 조회하지 못했습니다.") from exc
    if not row or not row[1]:
        raise RealdataUnavailable(f"행정구역 경계가 없습니다: {code}")
    return {"region_id": region_id, "adm_code": code, "adm_name": row[0], "geometry": json.loads(row[1])}
