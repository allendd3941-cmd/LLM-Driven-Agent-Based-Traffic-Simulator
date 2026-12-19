/* ================================================================
   app.js — 主控制器 / WebSocket 連線管理
   分派 WS 訊息給 TrafficMap / TrafficCharts / TrafficUI；
   並驅動全域忙碌動畫、執行心跳、系統日誌。
   ================================================================ */
(() => {
  let ws = null;
  let reconnectTimer = null;
  let busyTimer = null;
  let reinitPending = false;   // 已送出重設/切場景/重生人物、還沒收到 init（見 REINIT）
  let reinitSince = 0;
  const BUSY_TIMEOUT_MS = 90000;
  // 重建的上限：城市尺度在途那步＋整城重新初始化可能十幾分鐘；期間 90 秒逾時不解除（只當後端異常時的安全閥）
  const REINIT_TIMEOUT_MS = 20 * 60000;

  // 觸發「重新初始化 / 開始跑」的重操作 → 顯示忙碌動畫直到後端回應。
  const HEAVY = new Set([
    "start", "step", "reset", "apply_config", "set_scenario",
    "regenerate_profiles", "set_agents", "set_ambient", "set_max_steps", "set_step_minutes",
  ]);
  // 會重新初始化引擎的操作：執行中送出時，在途那步的 state_update 仍會先到 → 不可因此結束忙碌
  // （否則重建期間徽章顯示執行中、重設鈕又可按，再按一次＝再排一次數分鐘的重新初始化）；等 init 才結束。
  const REINIT = new Set(["reset", "set_scenario", "regenerate_profiles"]);
  const ACTION_LABEL = {
    start: T("開始模擬"), step: T("單步"), reset: T("重設"), apply_config: T("套用設定"),
    set_scenario: T("切換場景"), regenerate_profiles: T("重新生成人物"), set_agents: T("設定事件車數"),
    set_ambient: T("設定背景車"), set_max_steps: T("設定週期數"), set_step_minutes: T("設定每週期分鐘"),
  };

  function wsUrl() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    return `${proto}://${location.host}/ws` + DemoAuth.wsQuery();   // DEMO_TOKEN：無 token 時為空字串
  }

  function beginBusy(action) {
    TrafficUI.setBusyBar(true);
    TrafficUI.setRunState("busy");
    clearTimeout(busyTimer);
    busyTimer = setTimeout(onBusyTimeout, BUSY_TIMEOUT_MS);
  }

  function onBusyTimeout() {
    // 重建中（等在途那步算完 / 重新初始化）：不解除忙碌（解除＝重設鈕又可按，再排一次數分鐘的重建）
    if (reinitPending && Date.now() - reinitSince < REINIT_TIMEOUT_MS) {
      busyTimer = setTimeout(onBusyTimeout, BUSY_TIMEOUT_MS);
      return;
    }
    endBusy();
    TrafficUI.log("warn", "Operation timed out (no response in 90 s); cleared busy state.");
  }

  function endBusy() {
    TrafficUI.setBusyBar(false);
    TrafficUI.clearBtnBusy();
    clearTimeout(busyTimer);
    busyTimer = null;
    reinitPending = false;
  }

  function send(action, value) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      if (HEAVY.has(action)) {
        beginBusy(action);
        if (REINIT.has(action)) { reinitPending = true; reinitSince = Date.now(); TrafficUI.lockEgressButton(); }
        TrafficUI.log("info", "Command sent: " + (ACTION_LABEL[action] || action));
      }
      ws.send(JSON.stringify({ type: "control", action, value }));
    } else {
      TrafficUI.log("error", "Not connected; command not sent: " + (ACTION_LABEL[action] || action));
    }
  }

  // 依 status 文字判斷日誌等級與執行心跳。
  function handleStatus(message) {
    const m = String(message || "");
    let level = "info";
    if (/fail|error/i.test(m)) level = "error";
    else if (/cannot|unable|timeout/i.test(m)) level = "warn";
    else if (/complete|applied|switched|\bset\b/i.test(m)) level = "success";
    TrafficUI.log(level, m);

    // 後端錯誤（"Error: ..."）：清忙碌、徽章回待命。重建中（重設/切場景/重生人物）時，別的指令失敗
    // （如點車查路徑）不可結束忙碌，只有重建本身失敗（或引擎不可用＝重建不會發生）才結束。等待在途那步算完 → 處理中
    if (/^error\b/i.test(m)) {
      if (!reinitPending || /^error: (reset|set_scenario|regenerate_profiles) failed|engine is not available/i.test(m)) {
        TrafficUI.setRunState("idle"); endBusy();
      }
    }
    else if (/waiting for the current step/i.test(m)) { TrafficUI.setRunState("busy"); }
    else if (/re-initializing/i.test(m)) {   // 後端停好 run loop、開始重建（重設/切場景）
      beginBusy();
      if (!reinitPending) { reinitPending = true; reinitSince = Date.now(); }
      TrafficUI.lockEgressButton();
    }
    else if (/^initializing/i.test(m)) { if (busyTimer) beginBusy(); }   // 重建進度：重新計時 90 秒逾時
    // 重建中：在途那步算完的「暫停／完成」只是 run loop 收尾，重建還沒開始 → 維持忙碌直到 init
    else if (/paused/i.test(m)) { if (!reinitPending) { TrafficUI.setRunState("paused"); endBusy(); } }
    else if (/^simulation complete/i.test(m)) { if (!reinitPending) { TrafficUI.setRunState("done"); endBusy(); } }
    else if (/^simulation reset/i.test(m)) { TrafficUI.setRunState("idle"); endBusy(); }
    else if (/reset first/i.test(m)) { endBusy(); }   // 「需先重設」的拒絕：狀態不變（執行中／已完成照舊）
    else if (/started|running/i.test(m)) { TrafficUI.setRunState("running", 0); }
    else if (/cannot|unable|unknown scenario/i.test(m)) { endBusy(); }
  }

  function connect() {
    ws = new WebSocket(wsUrl());

    ws.onopen = () => {
      TrafficUI.setConnected(true);
      TrafficUI.log("success", T("WebSocket 已連線。"));
      clearTimeout(reconnectTimer);
    };

    ws.onclose = (evt) => {
      TrafficUI.setConnected(false);
      endBusy();
      TrafficUI.setRunState("idle");     // 後端已暫停並釋放引擎：不可停在「執行中」
      TrafficUI.lockEgressButton();      // 重連後要重新初始化，等 init / state_update 再開放
      // ---- DEMO_TOKEN 存取控制（demo-auth.js）：token 缺少/錯誤 → 不自動重連（重連也只會再被拒）----
      if (evt.code === DemoAuth.AUTH_CLOSE_CODE) {
        const m = "Access denied: this demo requires the access link with ?token=… (printed by start_demo.sh). Open that link to connect.";
        TrafficUI.toast(m, "warn");
        TrafficUI.log("error", m);
        return;
      }
      // ---- /DEMO_TOKEN ----
      // 4001 = 模擬器已在別的分頁/視窗開啟（後端只保留一個作用中連線）：不自動重連，避免兩個分頁互踢
      if (evt.code === 4001) {
        TrafficUI.log("warn", "Opened in another tab/window; this tab is disconnected. Reload this page to take control back.");
        return;
      }
      // 4002 = 後端初始化失敗：不自動重連（每次重連都會重做數 GB 的初始化、且會再失敗），修正後重新整理頁面
      if (evt.code === 4002) {
        TrafficUI.setRunState("idle");
        TrafficUI.log("error", "Server initialization failed (see the error above); not reconnecting. Fix the server and reload this page.");
        return;
      }
      TrafficUI.log("warn", T("連線中斷，2 秒後自動重連…"));
      reconnectTimer = setTimeout(connect, 2000);
    };

    ws.onerror = () => ws.close();

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      switch (msg.type) {
        case "init":
          TrafficMap.setInit(msg);
          TrafficUI.applyInitConfig(msg.config);
          TrafficUI.setScenarios(msg.scenario);
          TrafficUI.setProfiles(msg.agent_profiles || {});
          TrafficUI.resetDecisions();   // 重設清掉決策歷史，不吃上次模擬
          TrafficCharts.reset();
          endBusy();
          TrafficUI.setRunState("idle");
          TrafficUI.log("success", T("初始化完成，可開始模擬。"));
          break;
        case "state_update":
          TrafficMap.updateRoads(msg.roads);
          TrafficMap.updateAgents(msg.agents);
          TrafficMap.updateSignalPhase((msg.elapsed_minutes || 0) * 60);
          TrafficUI.updateStats(msg);
          TrafficUI.updateDecisions(msg.decisions, msg.decision_health, msg.cycle, msg.rag_provenance);
          TrafficCharts.update(msg);
          if (reinitPending) {
            TrafficUI.setRunState("busy");   // 重設/切場景前在途那步的結果：維持忙碌直到 init
            TrafficUI.lockEgressButton();    // 舊快照的 egress_declarable 不算數（重建後是新的一輪）
          } else {
            endBusy();
            // 依快照的實際狀態（宣告散場/拖動地圖等的即時快照不是在跑，不可顯示「執行中」）
            TrafficUI.setRunState(msg.running ? "running" : msg.finished ? "done" : msg.cycle ? "paused" : "idle",
                                  msg.cycle);
          }
          TrafficUI.log("step",
            `Step ${msg.cycle} · arrived ${(msg.status_distribution && msg.status_distribution.arrived) || 0}`
            + ` · moving ${(msg.status_distribution && msg.status_distribution.moving) || 0}`
            + ` · avg congestion ${Number(msg.metrics.average_congestion_proxy).toFixed(2)}`);
          break;
        case "analysis":
          TrafficCharts.renderAnalysis(msg);
          TrafficUI.activateTab("analysis");
          TrafficUI.expandDock();
          TrafficUI.log("success", T("交通分析已產生（分析分頁）。"));
          break;
        case "chat":
          TrafficUI.appendChat("bot", msg.text);
          TrafficUI.log("info", T("對話回覆已接收。"));
          break;
        case "status":
          TrafficUI.toast(msg.message);
          handleStatus(msg.message);
          break;
        case "detector_snap":
          if (msg.ok) {
            TrafficMap.addStagedDetector(msg.lat, msg.lng, msg.label);
            TrafficUI.onDetectorPlaced(msg.label);
          } else {
            const d = msg.dist ? ` (nearest road ~${Math.round(msg.dist)} m away)` : "";
            TrafficUI.toast("Too far from any road; move closer or zoom in and try again." + d);
            TrafficUI.log("warn", "Detector placement failed: no road nearby to snap to." + d);
          }
          break;
        case "download":
          triggerDownload(msg.url, msg.name);
          TrafficUI.log("success", "Download ready: " + (msg.label || msg.name));
          break;
        case "llm_models":
          // 切模型的結果（含各模型在線狀態）：重繪下拉；被拒時下拉回到目前模型
          TrafficUI.setLlmInit(msg.llm);
          break;
        case "agent_path":
          if (typeof TrafficMap !== "undefined" && TrafficMap.drawAgentPath) {
            TrafficMap.drawAgentPath(msg.ingress, msg.egress);
          }
          break;
      }
    };
  }

  // 觸發瀏覽器下載（GIS shapefile zip 等）
  function triggerDownload(url, name) {
    const a = document.createElement("a");
    a.href = url;
    a.download = name || "";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // 啟動
  window.addEventListener("DOMContentLoaded", () => {
    TrafficMap.init((agent) => TrafficUI.inspectAgent(agent));
    TrafficMap.setViewReporter((v) => send("set_view", v));
    TrafficMap.setDetectorReporter((lat, lng) => send("snap_detector", { lat, lng }));
    TrafficCharts.init();
    TrafficUI.bind(send);
    TrafficUI.log("info", "Frontend ready; connecting…");
    connect();
  });
})();
