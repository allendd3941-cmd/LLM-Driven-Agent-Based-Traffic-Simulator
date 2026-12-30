/* Main controller: owns the WebSocket, dispatches its messages to TrafficMap, TrafficCharts and TrafficUI,
   and drives the busy bar, run state and system log. */
(() => {
  let ws = null;
  let reconnectTimer = null;
  let busyTimer = null;
  let reinitPending = false;  // a REINIT action was sent and its init has not arrived
  let reinitSince = 0;
  const BUSY_TIMEOUT_MS = 90000;
  // The step in progress plus a city-scale re-initialization can take over ten minutes, so the 90 s
  // timeout does not apply meanwhile. This limit is only a safety net for a failed backend.
  const REINIT_TIMEOUT_MS = 20 * 60000;

  // Slow actions: show the busy bar until the backend responds.
  const HEAVY = new Set([
    "start", "step", "reset", "apply_config", "set_scenario",
    "regenerate_profiles", "set_agents", "set_ambient", "set_max_steps", "set_step_minutes",
  ]);
  // Actions that re-initialize the engine. The state_update of the step in progress still arrives first and
  // must not end the busy state: Reset would become clickable and queue another re-initialization that takes
  // minutes. Wait for init instead.
  const REINIT = new Set(["reset", "set_scenario", "regenerate_profiles"]);
  const ACTION_LABEL = {
    start: T("開始模擬"), step: T("單步"), reset: T("重設"), apply_config: T("套用設定"),
    set_scenario: T("切換場景"), regenerate_profiles: T("重新生成人物"), set_agents: T("設定事件車數"),
    set_ambient: T("設定背景車"), set_max_steps: T("設定週期數"), set_step_minutes: T("設定每週期分鐘"),
  };

  function wsUrl() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    return `${proto}://${location.host}/ws` + DemoAuth.wsQuery();
  }

  function beginBusy(action) {
    TrafficUI.setBusyBar(true);
    TrafficUI.setRunState("busy");
    clearTimeout(busyTimer);
    busyTimer = setTimeout(onBusyTimeout, BUSY_TIMEOUT_MS);
  }

  function onBusyTimeout() {
    // Stay busy while re-initializing (see REINIT).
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

  // Derive the log level and run state from the backend's status text.
  function handleStatus(message) {
    const m = String(message || "");
    let level = "info";
    if (/fail|error/i.test(m)) level = "error";
    else if (/cannot|unable|timeout/i.test(m)) level = "warn";
    else if (/complete|applied|switched|\bset\b/i.test(m)) level = "success";
    TrafficUI.log(level, m);

    // An error ends the busy state. While re-initializing, only a failure of the re-initialization itself
    // (or an unavailable engine) does; other commands, such as a path query, may fail meanwhile.
    if (/^error\b/i.test(m)) {
      if (!reinitPending || /^error: (reset|set_scenario|regenerate_profiles) failed|engine is not available/i.test(m)) {
        TrafficUI.setRunState("idle"); endBusy();
      }
    }
    else if (/waiting for the current step/i.test(m)) { TrafficUI.setRunState("busy"); }
    else if (/re-initializing/i.test(m)) {  // the run loop has stopped; the rebuild starts
      beginBusy();
      if (!reinitPending) { reinitPending = true; reinitSince = Date.now(); }
      TrafficUI.lockEgressButton();
    }
    else if (/^initializing/i.test(m)) { if (busyTimer) beginBusy(); }  // progress: restart the 90 s timeout
    // While re-initializing, "paused" and "complete" only mean that the run loop stopped; stay busy.
    else if (/paused/i.test(m)) { if (!reinitPending) { TrafficUI.setRunState("paused"); endBusy(); } }
    else if (/^simulation complete/i.test(m)) { if (!reinitPending) { TrafficUI.setRunState("done"); endBusy(); } }
    else if (/^simulation reset/i.test(m)) { TrafficUI.setRunState("idle"); endBusy(); }
    else if (/reset first/i.test(m)) { endBusy(); }  // command refused: the run state is unchanged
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
      TrafficUI.setRunState("idle");  // the backend has paused and released the engine
      TrafficUI.lockEgressButton();  // a reconnect re-initializes; state_update unlocks it
      // 4003: missing or wrong demo token. Reconnecting would only be refused again.
      if (evt.code === DemoAuth.AUTH_CLOSE_CODE) {
        const m = "Access denied: this demo requires the access link with ?token=… (printed by start_demo.sh). Open that link to connect.";
        TrafficUI.toast(m, "warn");
        TrafficUI.log("error", m);
        return;
      }
      // 4001: opened in another tab. The backend keeps one active connection, so reconnecting would make
      // the two tabs evict each other.
      if (evt.code === 4001) {
        TrafficUI.log("warn", "Opened in another tab/window; this tab is disconnected. Reload this page to take control back.");
        return;
      }
      // 4002: server initialization failed. Reconnecting would repeat the multi-GB load and fail again.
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
          TrafficUI.resetDecisions();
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
            TrafficUI.setRunState("busy");  // result of the step in progress: stay busy until init
            TrafficUI.lockEgressButton();  // egress_declarable of the outgoing run is stale
          } else {
            endBusy();
            // Use the snapshot's own state: declaring egress or panning the map also sends one when idle.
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
          // Reply to set_llm with each model's availability; a refused switch restores the current model.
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

  function triggerDownload(url, name) {
    const a = document.createElement("a");
    a.href = url;
    a.download = name || "";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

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
