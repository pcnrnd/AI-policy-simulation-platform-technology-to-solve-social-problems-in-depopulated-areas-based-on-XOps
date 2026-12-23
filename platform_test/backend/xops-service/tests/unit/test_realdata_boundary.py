"""시·군·구 경계 조회 — 지역 대응표·고정 SQL·봉투(ok/error)·인증을 가짜 연결로 검증한다.

실 PG는 물지 않는다(기존 관행). dts 실측은 배포 확인에서 따로 한다.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.v3 import realdata as realdata_module
from src.realdata import boundary
from src.realdata.pg_reader import RealdataUnavailable

_URL = "/api/v3/realdata/boundary/{}"
_SQUARE = {"type": "MultiPolygon", "coordinates": [[[[127.2, 35.3], [127.6, 35.3], [127.6, 35.5], [127.2, 35.3]]]]}


class _Cursor:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self.row = row
        self.executed: list[tuple[str, list[Any]]] = []

    def __enter__(self) -> "_Cursor":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def execute(self, sql: str, params: list[Any]) -> None:
        self.executed.append((sql, list(params)))

    def fetchone(self) -> tuple[Any, ...] | None:
        return self.row


class _Conn:
    def __init__(self, cursor: _Cursor) -> None:
        self._cursor = cursor

    def __enter__(self) -> "_Conn":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def cursor(self) -> _Cursor:
        return self._cursor


def _patch_conn(monkeypatch: pytest.MonkeyPatch, row: tuple[Any, ...] | None) -> _Cursor:
    cursor = _Cursor(row)
    monkeypatch.setattr(boundary, "_connect", lambda: _Conn(cursor))
    return cursor


@pytest.mark.parametrize(("region", "code", "name"), [("namwon", "35050", "남원시"), ("shinan", "36480", "신안군")])
def test_fetch_boundary_uses_fixed_code_and_returns_geojson(
    monkeypatch: pytest.MonkeyPatch, region: str, code: str, name: str
) -> None:
    cursor = _patch_conn(monkeypatch, (name, json.dumps(_SQUARE)))

    data = boundary.fetch_boundary(region)

    assert data == {"region_id": region, "adm_code": code, "adm_name": name, "geometry": _SQUARE}
    sql, params = cursor.executed[0]
    assert sql == boundary.BOUNDARY_SQL  # 고정 SQL, 값만 바인딩
    assert "geo_admin_boundary" in sql and "ST_AsGeoJSON" in sql
    assert params == [boundary.SIMPLIFY_DEGREES, code]


def test_fetch_boundary_rejects_unknown_region_without_query(monkeypatch: pytest.MonkeyPatch) -> None:
    cursor = _patch_conn(monkeypatch, None)
    with pytest.raises(RealdataUnavailable):
        boundary.fetch_boundary("seoul")
    assert cursor.executed == []


def test_fetch_boundary_errors_when_row_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_conn(monkeypatch, None)
    with pytest.raises(RealdataUnavailable):
        boundary.fetch_boundary("namwon")


def test_fetch_boundary_wraps_db_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> Any:
        raise OSError("connection refused")

    monkeypatch.setattr(boundary, "_connect", broken)
    with pytest.raises(RealdataUnavailable):
        boundary.fetch_boundary("shinan")


def test_boundary_route_requires_auth(client: TestClient) -> None:
    assert client.get(_URL.format("namwon")).status_code == 401


@pytest.mark.parametrize("region", ["namwon", "shinan"])
def test_boundary_route_ok(
    client: TestClient, auth_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch, region: str
) -> None:
    monkeypatch.setattr(
        realdata_module,
        "fetch_boundary",
        lambda region_id: {"region_id": region_id, "adm_code": "x", "adm_name": "y", "geometry": _SQUARE},
    )
    body = client.get(_URL.format(region), headers=auth_headers).json()

    assert body["status"] == "ok"
    assert body["data"]["region_id"] == region
    assert body["data"]["geometry"]["coordinates"]


@pytest.mark.parametrize("region", ["seoul", "namwon"])
def test_boundary_route_error_envelope(
    client: TestClient, auth_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch, region: str
) -> None:
    # 미등록 지역은 대응표에서, 등록 지역의 DB 오류는 연결에서 실패한다 — 둘 다 status=error.
    def broken() -> Any:
        raise OSError("db down")

    monkeypatch.setattr(boundary, "_connect", broken)
    response = client.get(_URL.format(region), headers=auth_headers)
    body = response.json()

    assert response.status_code == 200
    assert body["status"] == "error"
    assert body["data"] is None


# 화면은 경계를 시연 자료(데모 표시)에서만 받으며, 그때 요청 머리에 X-Data-Mode: mock이 붙는다.
# 데이터 모드 미들웨어가 mock의 /realdata/ 경로를 404로 막아 신안·남원 경계가 화면에 오지 않았다(v1.10 촬영).
@pytest.mark.parametrize("region", ["namwon", "shinan"])
@pytest.mark.parametrize("mode", ["mock", "real"])
def test_boundary_route_answers_in_both_data_modes(
    client: TestClient, auth_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch, region: str, mode: str
) -> None:
    monkeypatch.setattr(
        realdata_module,
        "fetch_boundary",
        lambda region_id: {"region_id": region_id, "adm_code": "x", "adm_name": "y", "geometry": _SQUARE},
    )
    response = client.get(_URL.format(region), headers={**auth_headers, "X-Data-Mode": mode})

    assert response.status_code == 200
    assert response.json()["data"]["geometry"]["coordinates"]


def test_mock_mode_still_blocks_other_realdata_paths(client: TestClient, auth_headers: dict[str, str]) -> None:
    # 경계만 두 모드 공용이고, 실측 값이 있는 나머지 /realdata/ 경로는 데모 표시에서 계속 막힌다.
    response = client.get("/api/v3/realdata/models", headers={**auth_headers, "X-Data-Mode": "mock"})
    assert response.status_code == 404
    response = client.get("/api/v3/realdata/boundary-extra/namwon", headers={**auth_headers, "X-Data-Mode": "mock"})
    assert response.status_code == 404
