import { createContext, useContext, useState, useCallback, useRef, useEffect } from "react";
import mockData from "../assets/mock_data.json";
import { PIPELINE_STEPS } from "../constants/pipeline.js";
import { RETRAIN_PIPELINES, MODEL_STORE } from "../constants/models.js";
import { apiGet, apiSend } from "../lib/api.js";
import { MOCK_DATA_STORAGE_KEY, readMockDataVisible } from "../lib/demoVisibility.js";
import { consumeSessionExpired } from "../lib/sessionGate.js";
import { retainRealAlerts, retainModeIndependentAlerts, notificationFromAlert, unreadNotifications, runDemoDriftCheck } from "../lib/demoAlerts.js";
import { setDataMode, dataModeEpoch, modeSwitchLog } from "../lib/dataMode.js";
import { alertText } from "../lib/alertText.js";
import { getRealdataToken } from "../components/realdata/realdataClient.jsx";

const AppStateContext = createContext(null);

const STEP_DELAY_MS = 2500;
const ALERT_AUTO_DISMISS_MS = 5000;

// 오케스트레이션 실행은 접수(202) 후 백그라운드에서 돈다 — 실데이터 학습 job과 같은 방식으로 폴링한다.
const RUN_POLL_MS = 700;
const RUN_POLL_LIMIT = 90;
const RUN_TERMINAL_STATES = new Set(["succeeded", "rejected", "rolled_back", "debounced", "failed"]);

async function awaitRunResult(runId) {
  for (let attempt = 0; attempt < RUN_POLL_LIMIT; attempt += 1) {
    const run = await apiGet(`/api/v3/orchestration/runs/${encodeURIComponent(runId)}`);
    if (RUN_TERMINAL_STATES.has(run?.state)) return run;
    await new Promise((resolve) => setTimeout(resolve, RUN_POLL_MS));
  }
  throw new Error("실행 결과를 확인하지 못했습니다.");
}

const LOG_LEVEL_CLASS = {
  INFO: "log-info",
  WARN: "log-warn",
  ERROR: "log-err",
  SUCCESS: "log-success"
};

// 호출부에 남아 있는 위치 인자와 메시지 접두사를 함께 지원한다.
// 접두사가 있으면 이를 우선해 `ERROR: ...`, false, true 같은 기존 호출도
// 오류로 정확히 분류하고, 화면에서는 레벨을 한 번만 표시하도록 본문에서 제거한다.
function normalizeConsoleMessage(message, isSystem = false, isWarning = false) {
  let normalizedMessage = String(message ?? "").trim();
  const prefixMatch = normalizedMessage.match(/^(INFO|WARN(?:ING)?|ERROR|SUCCESS|ALERT)\s*:\s*/i);
  const explicitLevel = prefixMatch?.[1]?.toUpperCase();
  const level =
    explicitLevel === "WARNING" || explicitLevel === "ALERT"
      ? "WARN"
      : explicitLevel || (isSystem ? "ERROR" : isWarning ? "WARN" : "INFO");

  if (prefixMatch) normalizedMessage = normalizedMessage.slice(prefixMatch[0].length).trimStart();

  return {
    message: normalizedMessage,
    level,
    type: LOG_LEVEL_CLASS[level]
  };
}

const formatYmd = (date) =>
  `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;

// Model Store 승급 규칙 — 신규 버전을 운영으로 맨 앞에 등록하고 직전 운영 버전은 '이전'으로 강등한다
// (백엔드가 확인한 api 행은 확인된 승급일 때만 강등 — 아래 참조).
// 원본 배열은 건드리지 않고 새 배열을 반환한다. accuracy를 넘기지 않으면 직전 운영 지표에서 파생한다.
// source는 백엔드가 이 (모델, 버전)을 실제로 보고했을 때만 호출부가 "api"로 넘긴다(아니면 미표기=mock).
// accuracySource는 그 응답이 지표까지 함께 준 경우에만 api다 — 학습데이터·하이퍼파라미터·등록일은
// 응답에 없는 프런트 합성값이라 항상 mock으로 남는다(셀 단위 표기, layout.css 예외의 예외 참조).
function promoteVersion(store, modelId, version, accuracy, registeredAt, source) {
  const prevServing = store.find((m) => m.modelId === modelId && m.status === "운영");
  const acc = accuracy ?? Number(((prevServing?.accuracy ?? 0.88) + 0.033).toFixed(3));
  // 확인되지 않은(mock) 승급은 api 행을 강등하지 않는다 — 백엔드는 active_version이 없으면 운영
  // 버전을 바꾸지 않으므로(registry._promote 조기 반환), 추론된 '이전'을 api 행에 쓰면 OFF에서
  // 백엔드가 확인하지 않은 강등이 실데이터처럼 보이고 운영 행이 사라진다.
  const demoted = store
    .map((m) =>
      m.modelId === modelId && m.status === "운영" && (source === "api" || m.source !== "api")
        ? { ...m, status: "이전" }
        : m
    )
    .filter((m) => !(m.modelId === modelId && m.version === version));
  return [
    {
      modelId,
      version,
      dataVersion: "ds-v13",
      params: "auto-tuned (재학습 파이프라인)",
      accuracy: acc,
      status: "운영",
      registeredAt: registeredAt ?? formatYmd(new Date()),
      source,
      // 행이 mock이면 셀도 api로 올리지 않는다 — 가려진 행 안에 셀 하나만 남는 상태를 막는다.
      accuracySource: source === "api" && accuracy != null ? "api" : undefined
    },
    ...demoted
  ];
}

export function AppStateProvider({ children }) {
  const [ready] = useState(true);
  const [appData] = useState(mockData);

  // 목업 데이터 노출 스위치 — 기본 OFF(범위 문서), 끄면 화면에서 숨기기만 하고 mock_data.json 원본은 그대로 둔다.
  const [mockDataVisible, setMockDataVisible] = useState(() => readMockDataVisible());

  const [activeTab, setActiveTab] = useState("tab-overview");
  const [tabFocusRequest, setTabFocusRequest] = useState(0);
  const [currentRegion, setCurrentRegion] = useState(mockData.regions[0]);

  const [welfareWeight, setWelfareWeight] = useState(50);
  const [industryWeight, setIndustryWeight] = useState(50);
  const [housingWeight, setHousingWeight] = useState(50);
  const [budgetTotal, setBudgetTotal] = useState(600); // 총 예산(억) — 시뮬레이션 제약요소

  const [driftInjected, setDriftInjected] = useState(false);
  const [driftChecking, setDriftChecking] = useState(false);
  const [pipelineRunning, setPipelineRunning] = useState(false);
  // 모니터 화면의 실제 최근 지표 수집 판정("ok" | "fail" | "unknown") — 헤더 상태 칩이
  // 모니터 화면과 같은 API 응답 기준으로 성공/실패/미수집을 표시하도록 전역에 공유한다.
  const [monitorCollectStatus, setMonitorCollectStatus] = useState("unknown");
  const [pipelineScheduled, setPipelineScheduled] = useState(false);
  const [pipelineStep, setPipelineStep] = useState(0);
  // 현재(또는 마지막) 파이프라인 실행 식별 정보 — 실행 ID·파이프라인·대상 모델·실험·트리거
  const [pipelineRun, setPipelineRun] = useState(null);
  // 파이프라인별 마지막 실행 결과 (pipelineId → { runId, finishedAt, result })
  const [pipelineHistory, setPipelineHistory] = useState({});
  // Model Store — 모델·실험 버전 이력 (승급 완료 시 신규 운영 버전 추가)
  const [modelStore, setModelStore] = useState(MODEL_STORE);
  // 백엔드 모델 레지스트리 요약 — { [model_id]: { version, nextVersion, metricsSource } }.
  // 다음 후보 버전은 백엔드가 현행 운영 버전에서 파생한다(registry.next_version). 프런트 상수
  // (RETRAIN_PIPELINES[].candidateVersion)는 승급 한 번이면 운영 버전과 같아져 재학습 실행 조건이
  // 영구히 거짓이 된다 — 조건은 백엔드가 아는 후보를 본다.
  const [modelCandidates, setModelCandidates] = useState({});
  // 백엔드 오케스트레이션 이벤트 결과(PipelineRun) — 애니메이션 완료 시 실제 승급/롤백 반영
  const [pipelineResult, setPipelineResult] = useState(null);
  // 카탈로그 롤업(소스 수·아카이브 행수) — Overview 지표 카드·도넛이 쓴다.
  // null 이면(요청 실패) 화면이 mock_data.json 값으로 폴백한다.
  const [overviewSummary, setOverviewSummary] = useState(null);

  // 승급 지표는 모델별로 보관한다. 다른 모델 실행이 인구예측 대시보드 값을 덮지 않게 한다.
  const [metricOverrides, setMetricOverrides] = useState({});
  const f1Override = metricOverrides["population-forecast"]?.f1 ?? null;

  // 데모 시뮬레이터 지역별 ①→④ 결과 — 이번 세션 동안만 보존해 탭·지역 왕복 시 다시 계산하지 않고 되살린다.
  // { [regionId]: { version, attempted, result?, recommendation?, recoSig?, inputs?: { controlValues, budgetTotal, *Weight } } }
  // — 활성 버전이 다르면 쓰지 않는다.
  const [simulatorRuns, setSimulatorRuns] = useState({});
  const updateSimulatorRun = useCallback((regionId, patch) => {
    setSimulatorRuns((runs) => ({ ...runs, [regionId]: { ...runs[regionId], ...patch } }));
  }, []);
  // ③ 시설 추가로 넣은 계획 시설 — 이번 세션 동안 지역 구분 없이 한 목록(region_id로 지역을 가린다). 탭을 오가도 남는다.
  const [addedFacilities, setAddedFacilities] = useState([]);
  // ④ [보고서로 보내기]로 넘긴 고른 사업 — 지역별 최근 한 건(시행계획 중점과제·기금 투자계획 사업). 리포팅이 읽는다.
  const [reportHandoffs, setReportHandoffs] = useState({});
  const sendToReport = useCallback((handoff) => {
    setReportHandoffs((all) => ({ ...all, [handoff.regionId]: handoff }));
  }, []);

  const [consoleLogs, setConsoleLogs] = useState([]);
  const [alerts, setAlerts] = useState([]);
  // 헤더 벨 알림 이력 — 팝업과 달리 사라지지 않고 최근 N건 보존
  const [notifications, setNotifications] = useState([]);
  const unreadCount = unreadNotifications(notifications);
  const demoVisibleRef = useRef(mockDataVisible);
  demoVisibleRef.current = mockDataVisible;

  const pipelineTimerRef = useRef(null);
  const pipelineRequestRef = useRef(0);
  const driftStartTimerRef = useRef(null);
  const driftCheckEpochRef = useRef(null);

  const navigateToTab = useCallback((tabId) => {
    setActiveTab(tabId);
    setTabFocusRequest((request) => request + 1);
  }, []);

  const toggleMockDataVisible = useCallback(() => {
    const next = !demoVisibleRef.current;
    setDataMode(next ? "mock" : "real");
    pipelineRequestRef.current += 1;
    if (driftStartTimerRef.current) clearTimeout(driftStartTimerRef.current);
    if (pipelineTimerRef.current) clearTimeout(pipelineTimerRef.current);
    driftStartTimerRef.current = null;
    pipelineTimerRef.current = null;
    setPipelineRunning(false);
    setPipelineScheduled(false);
    setPipelineStep(0);
    setPipelineRun(null);
    setPipelineResult(null);
    setPipelineHistory({});
    setMetricOverrides({});
    setModelCandidates({});
    setModelStore(next ? MODEL_STORE : []);
    setOverviewSummary(null);
    setMonitorCollectStatus("unknown");
    setDriftInjected(false);
    setDriftChecking(false);
    driftCheckEpochRef.current = null;
    setAlerts(retainModeIndependentAlerts);
    setNotifications(retainModeIndependentAlerts);
    // 이전 모드 로그는 비우고, 전환 사실 한 줄만 남긴다(헤더 배지는 live 영역으로 낭독).
    setConsoleLogs([]);
    addConsoleLog(modeSwitchLog(next));
    demoVisibleRef.current = next;
    setMockDataVisible(next);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(MOCK_DATA_STORAGE_KEY, String(mockDataVisible));
    } catch {
      // 저장공간 초과·프라이빗 모드 등 — 이번 세션 동안은 메모리 상태로 계속 동작
    }
  }, [mockDataVisible]);

  useEffect(() => {
    if (mockDataVisible) return;
    setDriftInjected(false);
    setAlerts(retainRealAlerts);
    setNotifications(retainRealAlerts);
    if (driftStartTimerRef.current) {
      clearTimeout(driftStartTimerRef.current);
      driftStartTimerRef.current = null;
      setPipelineScheduled(false);
    }
  }, [mockDataVisible]);

  const addConsoleLog = useCallback((message, isSystem = false, isWarning = false) => {
    const now = new Date();
    const time = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`;
    const normalizedLog = normalizeConsoleMessage(message, isSystem, isWarning);
    setConsoleLogs((prev) => [...prev, { time, ...normalizedLog }]);
  }, []);

  // 새로고침 시 modelStore는 상수(MODEL_STORE)로 리셋되므로, 백엔드가 보관 중인 현재 운영 버전에 맞춘다.
  // 동기화에 실패하면 상수 이력을 그대로 유지한다(화면은 계속 동작).
  // 표기 규약: source="api"는 "이 (모델, 버전) 행을 백엔드 응답에서 받았다"는 뜻일 뿐 실측/합성 데이터
  // 구분이 아니다 — 백엔드 /monitoring/*는 mock_data.json 시드를 반환할 수 있다. 표기는 셀 단위로 좁힌다:
  // 응답이 주는 것은 model_id·version·metrics뿐이라(mlops/orchestration/registry.py) 학습데이터·
  // 하이퍼파라미터·등록일은 프런트 합성값으로 남고, Accuracy는 metrics.accuracy를 받았을 때만 api다.
  // 응답에 없는 상수 이력 행은 표기하지 않아 OFF에서 가려진다.
  // 승급 직후에도 다시 부른다 — 한 번만 읽으면 modelCandidates.nextVersion 이 승급 전 값으로 남아
  // 운영 버전과 같아지고, startPipeline 의 "후보 없음" 가드가 영구히 참이 되어 재실행이 잠긴다.
  // 데모 표시 OFF면 시드 지표 모델(metrics_source="seed")을 빼고 받는다 — 목록 계약은 카탈로그와 같다.
  const syncModels = useCallback(() => {
    const requestEpoch = dataModeEpoch();
    return apiGet(`/api/v3/orchestration/models?include_seed=${mockDataVisible}`)
      .then((models) => {
        if (requestEpoch !== dataModeEpoch()) return;
        if (!Array.isArray(models)) return;
        setModelCandidates(
          Object.fromEntries(
            models
              .filter((m) => typeof m?.model_id === "string" && typeof m?.version === "string")
              .map((m) => [
                m.model_id,
                {
                  version: m.version,
                  nextVersion: typeof m.next_version === "string" ? m.next_version : null,
                  metricsSource: m.metrics_source ?? null
                }
              ])
          )
        );
        setModelStore((prev) =>
          models.reduce((store, m) => {
            if (typeof m?.model_id !== "string" || typeof m?.version !== "string") return store;
            const isReported = (row) => row.modelId === m.model_id && row.version === m.version;
            // Accuracy 열이므로 metrics.accuracy만 받는다 — f1 등 다른 지표를 이 칸에 넣으면 열 의미가 어긋난다.
            const acc = Number.isFinite(m?.metrics?.accuracy) ? m.metrics.accuracy : null;
            if (!store.some((row) => isReported(row) && row.status === "운영")) {
              return promoteVersion(store, m.model_id, m.version, acc, null, "api");
            }
            // 이미 운영으로 올라 있는 행도 백엔드가 확인해 준 것이므로 응답 유래로 표기하고,
            // 지표를 함께 받았으면 파생 Accuracy를 응답값으로 덮어 표와 응답이 어긋나지 않게 한다.
            return store.map((row) =>
              isReported(row)
                ? { ...row, source: "api", ...(acc === null ? {} : { accuracy: acc, accuracySource: "api" }) }
                : row
            );
          }, prev)
        );
      })
      .catch((err) => {
        // 사용자가 조치할 수 없는 내부 동기화 실패다 — 화면 로그 대신 개발자 콘솔로만 남긴다.
        console.warn("[orchestration] model sync failed", err);
      });
  }, [mockDataVisible]);

  useEffect(() => {
    syncModels();
  }, [syncModels]);

  // 카탈로그 롤업 동기화 — 실패하면 null 로 남긴다(Overview 가 mock_data.json 으로 폴백).
  // 데모 표시 OFF면 시드 소스·시드 지표 모델을 뺀 롤업을 받는다(소스 건수가 시드 7종을 포함하던 결함).
  useEffect(() => {
    let alive = true;
    apiGet(`/api/v3/overview/summary?include_seed=${mockDataVisible}`)
      .then((summary) => {
        if (!alive) return;
        setOverviewSummary(summary);
      })
      .catch((err) => {
        if (!alive) return;
        // 위와 같다 — 요약을 못 받으면 화면은 빈 자리로 두고 사유는 개발자 콘솔에만 남긴다.
        console.warn("[overview] summary sync failed", err);
      });
    return () => {
      alive = false;
    };
  }, [mockDataVisible]);

  const dismissAlert = useCallback((id) => {
    setAlerts((prev) => prev.filter((a) => a.id !== id));
  }, []);

  const MAX_NOTIFICATIONS = 8;
  const pushNotification = useCallback((n) => {
    if (n.source === "demo" && !demoVisibleRef.current) return;
    const now = new Date();
    const time = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`;
    setNotifications((prev) =>
      [{ id: Date.now() + Math.random(), time, severity: "info", unread: true, ...n }, ...prev].slice(0, MAX_NOTIFICATIONS)
    );
  }, []);

  const markNotificationsRead = useCallback(() => setNotifications((prev) => prev.map((n) => ({ ...n, unread: false }))), []);

  const showAlert = useCallback(
    (alert) => {
      if (alert.source === "demo" && !demoVisibleRef.current) return;
      const id = Date.now() + Math.random();
      const entry = { id, ...alert };
      setAlerts((prev) => [...prev, entry]);
      setTimeout(() => dismissAlert(id), ALERT_AUTO_DISMISS_MS);
      // 팝업으로 띄운 경보는 벨 알림 이력에도 적재
      pushNotification(notificationFromAlert(alert));
    },
    [dismissAlert, pushNotification]
  );

  // 세션 만료로 로그인을 거쳐 돌아왔으면 한 번 안내한다. 표식은 소비형이라 StrictMode 이중 실행에도 1회만 뜬다.
  useEffect(() => {
    if (consumeSessionExpired(window.sessionStorage)) {
      showAlert({
        title: "다시 로그인했습니다",
        message: "세션이 만료되어 로그인 화면을 거쳤습니다. 이어서 작업하세요.",
        source: "session",
        system: true
      });
    }
  }, [showAlert]); // showAlert 는 안정 참조라 마운트 때 1회 실행된다.

  const resetPipeline = useCallback(() => {
    // 이전 실행의 늦은 API 응답이 새 실행/초기화 상태를 덮어쓰지 못하게 무효화한다.
    pipelineRequestRef.current += 1;
    if (driftStartTimerRef.current) {
      clearTimeout(driftStartTimerRef.current);
      driftStartTimerRef.current = null;
    }
    if (pipelineTimerRef.current) {
      clearTimeout(pipelineTimerRef.current);
      pipelineTimerRef.current = null;
    }
    setPipelineRunning(false);
    setPipelineScheduled(false);
    setPipelineStep(0);
    setPipelineRun(null); // 실행 상태 카드를 유휴(대기 중)로 복귀
    setPipelineResult(null);
  }, []);

  // trigger: 실행 사유 문자열(예: "드리프트 자동 감지 (PSI 0.384)"). 미지정 시 수동 실행으로 기록.
  // pipelineDef: RETRAIN_PIPELINES 항목. 미지정 시 기본(인구이동 예측) 파이프라인.
  const startPipeline = useCallback(
    async (trigger, pipelineDef) => {
      const pl = pipelineDef ?? RETRAIN_PIPELINES[0];
      const triggerLabel = typeof trigger === "string" ? trigger : "수동 실행";
      const notificationSource = triggerLabel.includes("드리프트 자동 감지") ? "demo" : "real";
      if (pipelineRunning) {
        addConsoleLog("WARN: 이미 실행 중인 재학습 파이프라인이 있어 새 실행을 시작하지 않았습니다.");
        return;
      }
      if (driftStartTimerRef.current && !triggerLabel.includes("드리프트 자동 감지")) {
        addConsoleLog("WARN: 드리프트 대응 재학습이 예약되어 있어 수동 실행을 시작하지 않았습니다.");
        return;
      }
      const backendTrigger = triggerLabel.includes("드리프트") ? "drift" : "manual";
      const currentServing = modelStore.find((model) => model.modelId === pl.model && model.status === "운영");
      // 후보 버전은 백엔드 레지스트리가 아는 값을 쓴다. 응답 전(초기 렌더)에만 상수로 폴백한다.
      const candidateVersion = modelCandidates[pl.model]?.nextVersion ?? pl.candidateVersion;
      if (currentServing?.version === candidateVersion) {
        const message = `${pl.name}은 현재 운영 버전(${currentServing.version})보다 새로운 후보가 등록되지 않아 실행할 수 없습니다.`;
        addConsoleLog(`WARN: ${message}`);
        pushNotification({ severity: "warn", title: "재학습 후보 없음", message, source: notificationSource });
        return;
      }
      resetPipeline();
      const now = new Date();
      const ymd = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}`;
      const run = {
        runId: `RUN-${ymd}-${now.getTime().toString(36).slice(-4).toUpperCase()}`,
        pipelineId: pl.id,
        pipelineName: pl.name,
        model: pl.model,
        baseVersion: currentServing?.version ?? pl.baseVersion,
        candidateVersion,
        experiment: pl.experiment,
        trigger: triggerLabel,
        source: notificationSource,
        startedAt: `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`
      };
      const requestId = pipelineRequestRef.current;
      setPipelineRun(run);
      setPipelineRunning(true);
      addConsoleLog(
        `INFO: 재학습 파이프라인 ${pl.id}(${pl.name}) 실행 시작. (${run.runId} · 트리거: ${triggerLabel})`
      );
      addConsoleLog(
        `INFO: 대상 모델 ${run.model} ${run.baseVersion} → 후보 ${run.candidateVersion} · 실험 ${run.experiment}`
      );

      // 백엔드 오케스트레이션 이벤트 발생 — 실제 승급/롤백 결정을 수신 (애니메이션은 UX)
      try {
        // 재학습 이벤트는 data:write 토큰이 필요하다 — 실데이터 패널과 같은 발급 캐시를 쓴다.
        const token = await getRealdataToken();
        const accepted = await apiSend("POST", "/api/v3/orchestration/events", {
          token,
          body: { model_id: pl.model, trigger: backendTrigger, candidate_latency_ms: 120 }
        });
        if (requestId !== pipelineRequestRef.current) return;
        // 접수(202)만 받은 상태다 — 승급/롤백 판정은 실행이 끝난 뒤 다시 읽는다.
        const backend = await awaitRunResult(accepted.run_id);
        if (requestId !== pipelineRequestRef.current) return;
        setPipelineResult(backend);
        addConsoleLog(
          `INFO: 오케스트레이터 이벤트 접수 — ${backend.run_id} · 평가: ${backend.evaluation?.reason ?? backend.state}`
        );
        if (backend.state !== "succeeded") {
          const stageCount = backend.state === "debounced" ? 0 : Math.min(5, backend.stages?.length ?? 4);
          setPipelineStep(stageCount);
          setPipelineRunning(false);
          const finishedAt = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`;
          const resultLabel = backend.state === "rejected"
            ? "승급 반려"
            : backend.state === "debounced"
              ? "실행 조정"
              : backend.state === "rolled_back"
                ? "자동 롤백"
                : `미승급(${backend.state})`;
          setPipelineHistory((prev) => ({
            ...prev,
            [run.pipelineId]: { runId: run.runId, finishedAt, result: resultLabel }
          }));
          const message = backend.state === "rejected"
            ? "후보 모델이 승급 기준 미달로 반려되었습니다."
            : backend.state === "rolled_back"
              ? `카나리 헬스체크 실패로 자동 롤백했습니다. 직전 버전(${backend.active_version ?? run.baseVersion})을 유지합니다.`
              : "최근 재학습과 간격이 짧아 실행이 조정되었습니다.";
          addConsoleLog(`${backend.state === "rolled_back" ? "WARN" : "INFO"}: ${message}`);
          pushNotification({
            source: notificationSource,
            severity: backend.state === "rolled_back" ? "warn" : "info",
            title: backend.state === "rolled_back" ? "자동 롤백 수행" : "재학습 결과",
            message
          });
          return;
        }
      } catch (err) {
        if (requestId !== pipelineRequestRef.current) return;
        // 원문은 활동 로그에만, 알림·결과에는 사용자 문구만 둔다.
        const reason = alertText(err, "백엔드 응답을 받지 못했습니다.");
        addConsoleLog(`ERROR: 오케스트레이션 이벤트 실패 — ${err?.message ?? reason}`);
        setPipelineResult({ state: "failed", reason });
        setPipelineStep(1);
        setPipelineRunning(false);
        const failedAt = new Date();
        const finishedAt = `${String(failedAt.getHours()).padStart(2, "0")}:${String(failedAt.getMinutes()).padStart(2, "0")}:${String(failedAt.getSeconds()).padStart(2, "0")}`;
        setPipelineHistory((prev) => ({
          ...prev,
          [run.pipelineId]: { runId: run.runId, finishedAt, result: "실패" }
        }));
        pushNotification({
          source: notificationSource,
          severity: "warn",
          title: "재학습 실행 실패",
          message: `${run.pipelineName} — ${reason}`
        });
        return;
      }
      if (requestId !== pipelineRequestRef.current) return;
      setPipelineStep(1);
    },
    [pipelineRunning, modelStore, modelCandidates, resetPipeline, addConsoleLog, pushNotification]
  );

  useEffect(() => {
    if (!pipelineRunning) return undefined;
    if (pipelineStep === 0) return undefined;

    if (pipelineStep > PIPELINE_STEPS.length) {
      setPipelineRunning(false);
      const result = pipelineResult; // 백엔드 PipelineRun
      const state = result?.state ?? "failed";

      if (state !== "succeeded") {
        // 실패/롤백/반려/debounce — 승급 없음. 상태별 안내만 기록.
        const msg =
          state === "failed"
            ? `ERROR: 오케스트레이션 실행 실패 — ${result?.reason ?? "결과를 확인할 수 없습니다."}`
            : state === "rolled_back"
            ? `WARN: 헬스체크 실패 → 자동 롤백. 직전 버전(${result.active_version}) 유지 — ${result.deploy?.reason ?? ""}`
            : state === "rejected"
              ? "INFO: 후보 모델이 승급 기준 미달로 반려되었습니다."
              : state === "debounced"
                ? "INFO: 최근 재학습과 간격이 짧아 이벤트가 조정(debounce)되었습니다."
                : `ERROR: 알 수 없는 오케스트레이션 상태(${state}) — 승급을 중단했습니다.`;
        addConsoleLog(msg);
        pushNotification({
          source: pipelineRun?.source,
          severity: state === "failed" || state === "rolled_back" ? "warn" : "info",
          title:
            state === "failed"
              ? "재학습 실행 실패"
              : state === "rolled_back"
                ? "자동 롤백 수행"
                : "재학습 결과",
          message: msg.replace(/^\w+: /, "")
        });
        if (pipelineRun) {
          const now = new Date();
          const finishedAt = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`;
          const resultLabel =
            state === "failed"
              ? "실패"
              : state === "rolled_back"
                ? "자동 롤백"
                : state === "rejected"
                  ? "승급 반려"
                  : state === "debounced"
                    ? "실행 조정"
                    : `미승급(${state})`;
          setPipelineHistory((prev) => ({
            ...prev,
            [pipelineRun.pipelineId]: { runId: pipelineRun.runId, finishedAt, result: resultLabel }
          }));
        }
        return undefined;
      }

      // 승급 성공 — 백엔드 후보 지표를 실제 반영 (하드코딩 제거)
      const cm = result?.candidate_metrics ?? {};
      const newAcc = cm.accuracy ?? null;
      const newF1 = cm.f1 ?? null;
      if (pipelineRun?.model && (newAcc !== null || newF1 !== null)) {
        setMetricOverrides((prev) => ({
          ...prev,
          [pipelineRun.model]: {
            ...prev[pipelineRun.model],
            ...(newAcc !== null ? { accuracy: newAcc } : {}),
            ...(newF1 !== null ? { f1: newF1 } : {})
          }
        }));
      }
      if (pipelineRun?.model === "population-forecast") setDriftInjected(false);
      addConsoleLog(
        `SUCCESS: 승급·배포 완료 — ${pipelineRun?.model ?? "모델"} ${result?.active_version ?? pipelineRun?.candidateVersion} (primary ${result?.evaluation?.primary_metric ?? "-"})`
      );
      pushNotification({
        source: pipelineRun?.source,
        severity: "success",
        title: "모델 승급·배포 완료",
        message: `${pipelineRun?.pipelineName ?? "재학습"} — 신규 모델(Accuracy ${newAcc ?? "-"})이 SOTA로 승급되어 배포되었습니다.`
      });
      if (pipelineRun) {
        const now = new Date();
        const finishedAt = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`;
        setPipelineHistory((prev) => ({
          ...prev,
          [pipelineRun.pipelineId]: { runId: pipelineRun.runId, finishedAt, result: "SOTA 승급" }
        }));
        // Model Store 갱신 — 신규 버전을 운영으로 등록, 직전 운영 버전은 '이전'으로 강등.
        // 백엔드가 승급 버전을 문자열로 확인해 준 경우에만 응답 유래로 표기한다. 누락되면 기존 동작
        // (프런트 후보 버전으로 모사 승급)은 유지하되 표기하지 않아 OFF에서 가려진다.
        const activeVersion =
          typeof result?.active_version === "string" && result.active_version !== ""
            ? result.active_version
            : null;
        setModelStore((prev) =>
          promoteVersion(
            prev,
            pipelineRun.model,
            activeVersion ?? pipelineRun.candidateVersion,
            newAcc,
            formatYmd(now),
            activeVersion === null ? undefined : "api"
          )
        );
        // 승급으로 운영 버전이 올라갔으니 다음 후보(next_version)도 다시 받아 온다 — 이 값이
        // 멈춰 있으면 같은 파이프라인의 두 번째 실행이 "후보 없음"으로 막힌다.
        syncModels();
      }
      return undefined;
    }

    const step = PIPELINE_STEPS[pipelineStep - 1];
    // 카나리 배포 단계에는 실행 중인 파이프라인의 Docker 이미지 태그를 동봉 (2차년도 컨테이너 배포)
    const dockerSuffix =
      pipelineStep === 5 && pipelineRun
        ? ` [Docker 이미지: ${pipelineRun.model}:${pipelineRun.candidateVersion} 컨테이너 배포]`
        : "";
    // 단계 로그 문구에는 시드 수치(PSI 0.384 · Accuracy 0.892→0.925 · 소스 6종)가 박혀 있다.
    // 데모 표시 OFF에서는 단계 이름만 남기고 그 수치를 남기지 않는다 — 실행 자체는 백엔드 응답이 판정한다.
    addConsoleLog(
      mockDataVisible ? step.log + dockerSuffix : `INFO: ${step.desc} 단계 진행`,
      false,
      mockDataVisible ? step.warn || false : false
    );

    pipelineTimerRef.current = setTimeout(() => {
      setPipelineStep((s) => s + 1);
    }, STEP_DELAY_MS);

    return () => {
      if (pipelineTimerRef.current) clearTimeout(pipelineTimerRef.current);
    };
  }, [
    pipelineStep,
    pipelineRunning,
    addConsoleLog,
    pushNotification,
    pipelineRun,
    pipelineResult,
    syncModels,
    mockDataVisible
  ]);

  const injectDrift = useCallback(async () => {
    const epoch = dataModeEpoch();
    const isCurrent = () => demoVisibleRef.current && epoch === dataModeEpoch();
    await runDemoDriftCheck({
      requestEpochRef: driftCheckEpochRef, epoch, onChecking: setDriftChecking,
      isCurrent,
      loadDrift: async () => {
        const token = await getRealdataToken();
        if (!isCurrent()) return null;
        return apiGet("/api/v3/monitoring/drift", { token, params: {
          drifted: true, include_seed: true, auto_retrain: false
        } });
      },
      onDetected: (result, alert) => {
        setDriftInjected(true);
        addConsoleLog(`WARN: 데모 분포 드리프트 감지 — PSI ${result.psi} / 임계 ${result.psi_threshold} · KL ${result.kl} / 임계 ${result.kl_threshold}`);
        addConsoleLog("INFO: 오케스트레이터에서 등록한 모델과 파이프라인을 선택해 수동 실행하세요.");
        showAlert(alert);
      },
      onError: (error) => addConsoleLog(`ERROR: 데모 분포 판정 실패 — ${error.message}`)
    });
  }, [addConsoleLog, showAlert]);

  /**
   * 데모 이상 시나리오를 화면 상태에서만 해제한다(설정 스위치 OFF).
   * - 판정 중에는 무시한다(진행 중 요청은 injectDrift의 epoch 가드가 관리).
   * - 알림 이력·파이프라인 이력·서버 저장 상태는 삭제하지 않는다.
   */
  const clearDrift = useCallback(() => {
    if (!demoVisibleRef.current || driftCheckEpochRef.current !== null) return;
    setDriftInjected(false);
    addConsoleLog("INFO: 데모 이상 시나리오 해제 — 지표 표시를 정상 분포로 되돌렸습니다.");
  }, [addConsoleLog]);

  // 지자체를 선택하고 지정 탭으로 이동(예: 현황 테이블 → 정책 시뮬레이터).
  const focusRegion = useCallback((region, tabId = "tab-simulator") => {
    setCurrentRegion(region);
    navigateToTab(tabId);
  }, [navigateToTab]);

  const value = {
    ready,
    appData,
    mockDataVisible,
    toggleMockDataVisible,
    activeTab,
    setActiveTab,
    navigateToTab,
    tabFocusRequest,
    currentRegion,
    setCurrentRegion,
    focusRegion,
    welfareWeight,
    setWelfareWeight,
    industryWeight,
    setIndustryWeight,
    housingWeight,
    setHousingWeight,
    budgetTotal,
    setBudgetTotal,
    simulatorRuns,
    updateSimulatorRun,
    addedFacilities,
    setAddedFacilities,
    reportHandoffs,
    sendToReport,
    driftInjected,
    driftChecking,
    pipelineRunning,
    monitorCollectStatus,
    setMonitorCollectStatus,
    pipelineScheduled,
    pipelineStep,
    pipelineRun,
    pipelineResult,
    pipelineHistory,
    modelStore,
    modelCandidates,
    overviewSummary,
    f1Override,
    metricOverrides,
    consoleLogs,
    addConsoleLog,
    alerts,
    showAlert,
    dismissAlert,
    notifications,
    unreadCount,
    pushNotification,
    markNotificationsRead,
    startPipeline,
    resetPipeline,
    injectDrift,
    clearDrift
  };

  return <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>;
}

export function useAppState() {
  const ctx = useContext(AppStateContext);
  if (!ctx) throw new Error("useAppState must be used within AppStateProvider");
  return ctx;
}
