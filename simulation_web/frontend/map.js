/* Leaflet map: districts, roads colored by congestion, vehicles, signals, detectors and basemaps. */
const TrafficMap = (() => {
  // Leaflet popups and tooltips render HTML; escape external strings (scenario and road names).
  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  let map = null;
  let townLayer = null;
  let roadLayer = null;
  let roadById = {};         // road_id -> basemap polyline
  let flowOverlay = {};      // road_id -> polyline of a minor road missing from roadLayer
  let agentMarkers = {};     // agent_id -> circle marker
  let agentPathLayer = null;  // traveled path of the selected agent
  let stadiumMarker = null;
  let arrivalCircle = null;
  let onAgentSelect = null;
  let ambientOn = true;
  let lastAgents = [];       // last snapshot, redrawn on zoom and layer toggles
  let lastRoads = [];
  let agentRenderer = null;
  let onViewChange = null;   // callback that reports zoom and bounds to the backend
  let _viewTimer = null;

  // Detectors: the camera icon is dropped on a road, the backend snaps it, and the point stays staged until
  // the settings are applied.
  let detectorLayer = null;
  let stagedDetectors = [];       // [{lat, lng, ext_id?, ext_name?}], sent with apply_config
  let detMarkers = [];
  let onDetectorRequest = null;   // (lat, lng) callback that sends snap_detector
  let placing = false;            // a drag is in progress

  // Color encodes the agent state; the vehicle type is encoded by dot size.
  const STATE_COLOR = {
    moving: "#3FB6FF",
    waiting: "#FFB020",  // at a red light
    arrived: "#2FD17A",
    error: "#6B7890",    // no route found
  };
  const AMBIENT_COLOR = "#586275";

  // Signals, drawn on their own canvas
  let signalRenderer = null;
  let signalLayer = null;
  let signalBars = [];
  let signalCfg = null;
  let signalsOn = true;
  let lastElapsedS = 0;

  const SIGNAL_MIN_ZOOM = 14;
  const SIGNAL_BAR_M = 16;
  const SIG_GREEN = "#19d36b";
  const SIG_RED = "#e5403a";

  const BASE_ROAD = { color: "#3a4658", weight: 1.2, opacity: 0.55 };

  // CARTO tiles need an API key, supplied by runtime-config.js; without one the server returns watermarked
  // tiles, so only the key-free OSM and Esri basemaps are listed.
  const CARTO_KEY = (window.RUNTIME_CONFIG && window.RUNTIME_CONFIG.cartoKey) || "";
  function buildBaseLayers() {
    const carto = "&copy; OpenStreetMap &copy; CARTO";
    const osm = "&copy; OpenStreetMap contributors";
    const esri = "Tiles &copy; Esri";
    const layers = {};
    if (CARTO_KEY) {
      const k = `?key=${encodeURIComponent(CARTO_KEY)}`;
      layers[T("暗色（CARTO Dark）")] = L.tileLayer(`https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png${k}`, { attribution: carto, maxZoom: 19 });
      layers[T("淺色（CARTO Positron）")] = L.tileLayer(`https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png${k}`, { attribution: carto, maxZoom: 19 });
      layers[T("街道（CARTO Voyager）")] = L.tileLayer(`https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png${k}`, { attribution: carto, maxZoom: 19 });
    }
    layers[T("OSM 標準")] = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: osm, maxZoom: 19 });
    layers[T("衛星影像（Esri）")] = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", { attribution: esri, maxZoom: 19 });
    return layers;
  }

  // Map tint panel: brightness, contrast and saturation as a CSS filter on the tile pane.
  function addAppearanceControl() {
    const Ctrl = L.Control.extend({
      options: { position: "topright" },
      onAdd() {
        const div = L.DomUtil.create("div", "map-appearance");
        div.innerHTML =
          `<button class="ma-toggle" id="ma-toggle" title="${T("地圖色調")}" aria-label="${T("地圖色調")}"><i class="ti ti-adjustments" aria-hidden="true"></i></button>`
          + `<div class="ma-body" id="ma-body">`
          + `<div class="ma-title"><i class="ti ti-adjustments" aria-hidden="true"></i> ${T("地圖色調")}</div>`
          + `<label>${T("亮度")} <span id="ma-b-v">100%</span></label><input id="ma-bright" type="range" min="40" max="160" value="100">`
          + `<label>${T("對比")} <span id="ma-c-v">100%</span></label><input id="ma-contrast" type="range" min="40" max="160" value="100">`
          + `<label>${T("飽和")} <span id="ma-s-v">100%</span></label><input id="ma-sat" type="range" min="0" max="200" value="100">`
          + `<button class="ma-reset" id="ma-reset">${T("還原")}</button>`
          + `</div>`;
        L.DomEvent.disableClickPropagation(div);
        L.DomEvent.disableScrollPropagation(div);
        setTimeout(() => bindAppearance(div), 0);
        return div;
      },
    });
    map.addControl(new Ctrl());
  }

  function bindAppearance(div) {
    const toggle = div.querySelector("#ma-toggle");
    const body = div.querySelector("#ma-body");
    body.style.display = "none";
    toggle.onclick = () => { body.style.display = body.style.display === "none" ? "block" : "none"; };
    const b = div.querySelector("#ma-bright");
    const c = div.querySelector("#ma-contrast");
    const s = div.querySelector("#ma-sat");
    const apply = () => {
      const pane = map.getPane("tilePane");
      if (pane) pane.style.filter = `brightness(${b.value}%) contrast(${c.value}%) saturate(${s.value}%)`;
      div.querySelector("#ma-b-v").textContent = b.value + "%";
      div.querySelector("#ma-c-v").textContent = c.value + "%";
      div.querySelector("#ma-s-v").textContent = s.value + "%";
    };
    b.oninput = c.oninput = s.oninput = apply;
    div.querySelector("#ma-reset").onclick = () => { b.value = 100; c.value = 100; s.value = 100; apply(); };
  }

  function init(onSelect) {
    onAgentSelect = onSelect;
    // Fractional zoom levels and a high wheelPxPerZoomLevel make wheel zooming continuous.
    map = L.map("map", {
      zoomControl: true, preferCanvas: true,
      zoomSnap: 0, zoomDelta: 0.5, wheelDebounceTime: 20, wheelPxPerZoomLevel: 140,
    }).setView([23.06, 120.23], 12);
    const baseLayers = buildBaseLayers();
    // baseLayers is keyed by translated names, so look the default up through T() as well.
    baseLayers[T(CARTO_KEY ? "淺色（CARTO Positron）" : "OSM 標準")].addTo(map);
    L.control.layers(baseLayers, null, { position: "topright" }).addTo(map);
    addAppearanceControl();
    L.control.scale({ metric: true, imperial: false, position: "topleft" }).addTo(map);

    // Status bar: cursor coordinates and zoom level
    map.on("mousemove", (e) => {
      const el = document.getElementById("sb-coord");
      if (el) el.textContent = `${e.latlng.lat.toFixed(4)}°N ${e.latlng.lng.toFixed(4)}°E`;
    });
    const reportZoom = () => {
      const z = document.getElementById("sb-zoom");
      if (z) z.textContent = `Zoom ${map.getZoom().toFixed(0)}`;
    };
    map.on("zoomend", reportZoom);
    reportZoom();

    signalRenderer = L.canvas({ padding: 0.5 });
    // A pane above Leaflet's overlay pane (z-index 400) keeps vehicles on top of the roads.
    map.createPane("agentPane");
    map.getPane("agentPane").style.zIndex = 450;
    agentRenderer = L.canvas({ pane: "agentPane", padding: 0.5 });
    detectorLayer = L.layerGroup().addTo(map);
    map.on("zoomend", rescaleDetectors);
    map.on("zoomend", refreshSignalVisibility);
    map.on("zoomend moveend", scheduleReportView);
    map.on("zoomend", () => { if (lastRoads.length) updateRoads(lastRoads); });
    map.on("zoomend", () => { if (lastAgents.length) updateAgents(lastAgents); });

    // Leaflet leaves untiled areas when its container changes size (late font reflow, window resize,
    // collapsed dock, dragged gutter), so recompute the map size on every resize.
    let _roRaf = null;
    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        if (_roRaf) return;
        _roRaf = requestAnimationFrame(() => { _roRaf = null; map.invalidateSize(); });
      }).observe(map.getContainer());
    } else {
      window.addEventListener("resize", () => map.invalidateSize());
    }
    setTimeout(() => map.invalidateSize(), 200);
    window.addEventListener("load", () => map.invalidateSize()); // fonts are loaded by now
  }

  // Called by simulation.js after the dock or a gutter changes the layout.
  function resize() { if (map) map.invalidateSize(); }

  function roadWeight() {
    const z = map ? map.getZoom() : 13;
    return z < 12 ? 1.5 : z < 14 ? 2.2 : 3;
  }
  // Extra dot radius (px) when zoomed in
  function zoomBump() {
    const z = map ? map.getZoom() : 13;
    return z >= 15 ? 2 : z >= 13 ? 1 : 0;
  }

  function reportView() {
    if (!onViewChange || !map) return;
    const b = map.getBounds();
    onViewChange({
      zoom: map.getZoom(),
      bounds: { s: b.getSouth(), w: b.getWest(), n: b.getNorth(), e: b.getEast() },
    });
  }
  function scheduleReportView() {
    clearTimeout(_viewTimer);
    _viewTimer = setTimeout(reportView, 250);
  }
  function setViewReporter(cb) { onViewChange = cb; reportView(); }

  // Traffic detectors
  function setDetectorReporter(cb) { onDetectorRequest = cb; }

  function detIconSize() {
    const z = map ? map.getZoom() : 13;
    return z >= 15 ? 36 : z >= 13 ? 28 : z >= 11 ? 22 : 18;
  }

  function detIcon(registered) {
    const s = detIconSize();
    return L.divIcon({
      className: "det-divicon",
      html: `<div class="det-pin ${registered ? "reg" : "staged"}" style="font-size:${s}px">`
        + `<i class="ti ti-device-cctv" aria-hidden="true"></i></div>`,
      iconSize: [s, s], iconAnchor: [s / 2, s / 2],
    });
  }

  function makeDetMarker(lat, lng, label, registered) {
    const m = L.marker([lat, lng], { icon: detIcon(registered), keyboard: false })
      .addTo(detectorLayer);
    m.bindTooltip("📍 " + esc(label || T("監測器")), { direction: "top", offset: [0, -6] });
    m._det = { lat, lng, label, registered };
    detMarkers.push(m);
    return m;
  }

  function rescaleDetectors() {
    detMarkers.forEach((m) => m.setIcon(detIcon(m._det.registered)));
  }

  // Stage a point already snapped by the backend; it is drawn amber until applied.
  function addStagedDetector(lat, lng, label) {
    stagedDetectors.push({ lat, lng });
    makeDetMarker(lat, lng, label, false);
  }

  function getDetectors() {
    // Send the camera UUID (ext_id) and name back: the validation CSV only contains detectors that have a
    // UUID, so dropping it here would empty the export. Manually placed points have none.
    return stagedDetectors.map((d) => {
      const o = { lat: d.lat, lng: d.lng };
      if (d.ext_id != null) o.ext_id = d.ext_id;
      if (d.ext_name != null) o.ext_name = d.ext_name;
      return o;
    });
  }
  function detectorCount() { return stagedDetectors.length; }

  function clearDetectors() {
    stagedDetectors = [];
    detMarkers = [];
    if (detectorLayer) detectorLayer.clearLayers();
  }

  // Redraw the detectors registered by the backend (purple) and make them the staged list.
  function renderRegisteredDetectors(list) {
    if (!detectorLayer) return;
    detectorLayer.clearLayers();
    detMarkers = [];
    stagedDetectors = (list || []).map((d) => ({ lat: d.lat, lng: d.lng, ext_id: d.ext_id, ext_name: d.ext_name }));
    (list || []).forEach((d) => makeDetMarker(d.lat, d.lng, d.label, true));
  }

  // Highlight all roads during a drag to show where a detector can be dropped.
  function highlightRoadsForPlacement(on) {
    if (on) {
      const hl = { color: "#5BE0FF", weight: Math.max(3, roadWeight() + 1.5), opacity: 1 };
      Object.values(roadById).forEach((l) => l.setStyle(hl));
      Object.values(flowOverlay).forEach((l) => l.setStyle(hl));
    } else if (lastRoads.length) {
      updateRoads(lastRoads);  // restores the congestion colors
    } else {
      Object.values(roadById).forEach((l) => l.setStyle(BASE_ROAD));
    }
  }

  function endPlacing() {
    if (!placing) return;
    placing = false;
    highlightRoadsForPlacement(false);
    const c = map && map.getContainer();
    if (c) c.classList.remove("placing-detector");
  }

  // Make the camera icon in the left panel draggable onto the map.
  function setupDetectorDrag(pegmanEl) {
    if (!pegmanEl || !map) return;
    const cont = map.getContainer();
    pegmanEl.addEventListener("dragstart", (e) => {
      placing = true;
      try { e.dataTransfer.setData("text/plain", "detector"); e.dataTransfer.effectAllowed = "copy"; } catch (_) {}
      highlightRoadsForPlacement(true);
      cont.classList.add("placing-detector");
    });
    pegmanEl.addEventListener("dragend", endPlacing);
    cont.addEventListener("dragover", (e) => {
      if (!placing) return;
      e.preventDefault();
      try { e.dataTransfer.dropEffect = "copy"; } catch (_) {}
    });
    cont.addEventListener("drop", (e) => {
      if (!placing) return;
      e.preventDefault();
      const ll = map.mouseEventToLatLng(e);
      if (onDetectorRequest) onDetectorRequest(ll.lat, ll.lng);
      endPlacing();
    });
  }

  function setInit(data) {
    if (townLayer) map.removeLayer(townLayer);
    if (roadLayer) map.removeLayer(roadLayer);
    if (signalLayer) { map.removeLayer(signalLayer); signalLayer = null; }
    Object.values(agentMarkers).forEach((m) => map.removeLayer(m));
    Object.values(flowOverlay).forEach((l) => map.removeLayer(l));
    clearAgentPath();
    agentMarkers = {};
    flowOverlay = {};
    roadById = {};
    signalBars = [];

    townLayer = L.geoJSON(data.towns_geojson, {
      style: { color: "#4a5a72", weight: 1, fillColor: "#16202e", fillOpacity: 0.25 },
    }).addTo(map);

    roadLayer = L.geoJSON(data.roads_geojson, {
      style: BASE_ROAD,
      onEachFeature: (feature, layer) => {
        const id = feature.properties && feature.properties.road_id;
        if (id) roadById[id] = layer;
      },
    }).addTo(map);

    if (stadiumMarker) map.removeLayer(stadiumMarker);
    const destName = (data.scenario && data.scenario.name) || "目的地";
    stadiumMarker = L.circleMarker([data.stadium.lat, data.stadium.lng], {
      radius: 9, color: "#fff", weight: 2, fillColor: "#ff3b3b", fillOpacity: 1,
    }).addTo(map).bindPopup(`${esc(destName)}（目的地）`);

    // Arrival circle: event vehicle destinations are spread over the nodes within this radius.
    if (arrivalCircle) { map.removeLayer(arrivalCircle); arrivalCircle = null; }
    const arrR = Number(data.arrival_radius_m) || 0;
    if (arrR > 0) {
      arrivalCircle = L.circle([data.stadium.lat, data.stadium.lng], {
        radius: arrR, color: "#888", weight: 1, opacity: 0.5,
        fillColor: "#888", fillOpacity: 0.15, interactive: false,
      }).bindTooltip(`${T("抵達圈")} (radius ${Math.round(arrR)} m)`, { direction: "top" });
      const t = document.getElementById("toggle-arrival-circle");
      if (!t || t.checked) arrivalCircle.addTo(map);
    }

    setSignals(data.signals);
    renderRegisteredDetectors(data.detectors);

    try { map.invalidateSize(); map.fitBounds(townLayer.getBounds().pad(0.05)); } catch (e) {}
  }

  // Signals: each two-phase intersection is drawn as two crossed bars, one per phase axis.
  function setSignals(cfg) {
    if (!cfg || !cfg.signals || !cfg.signals.length) { signalCfg = null; return; }
    signalCfg = { cycle_s: cfg.cycle_s, yellow_s: cfg.yellow_s };
    signalLayer = L.layerGroup();
    signalBars = [];
    cfg.signals.forEach((s) => {
      if (!s.two) return;
      const e0 = barEndpoints(s.lat, s.lng, s.ax, SIGNAL_BAR_M);
      const e1 = barEndpoints(s.lat, s.lng, s.ax + 90, SIGNAL_BAR_M);
      const opt = { renderer: signalRenderer, weight: 3, opacity: 0.95, lineCap: "round" };
      const g0 = L.polyline(e0, { ...opt, color: SIG_RED });
      const g1 = L.polyline(e1, { ...opt, color: SIG_RED });
      signalLayer.addLayer(g0); signalLayer.addLayer(g1);
      signalBars.push({ g0, g1, off: s.off });
    });
    updateSignalPhase(lastElapsedS);
    refreshSignalVisibility();
  }

  function barEndpoints(lat, lng, axisDeg, Lm) {
    const th = (axisDeg * Math.PI) / 180;
    const dym = Lm * Math.sin(th), dxm = Lm * Math.cos(th);
    const dlat = dym / 111320;
    const dlng = dxm / (111320 * Math.cos((lat * Math.PI) / 180));
    return [[lat - dlat, lng - dlng], [lat + dlat, lng + dlng]];
  }

  function updateSignalPhase(elapsedS) {
    lastElapsedS = elapsedS;
    if (!signalCfg || !signalLayer) return;
    const cycle = signalCfg.cycle_s, yellow = signalCfg.yellow_s, half = cycle / 2;
    signalBars.forEach((b) => {
      const tc = (((elapsedS + b.off) % cycle) + cycle) % cycle;
      const g0green = tc >= 0 && tc < half - yellow;
      const g1green = tc >= half && tc < cycle - yellow;
      b.g0.setStyle({ color: g0green ? SIG_GREEN : SIG_RED });
      b.g1.setStyle({ color: g1green ? SIG_GREEN : SIG_RED });
    });
  }

  function refreshSignalVisibility() {
    if (!signalLayer) return;
    const show = signalsOn && map.getZoom() >= SIGNAL_MIN_ZOOM;
    const on = map.hasLayer(signalLayer);
    if (show && !on) map.addLayer(signalLayer);
    else if (!show && on) map.removeLayer(signalLayer);
  }

  function toggleSignals(on) {
    signalsOn = on;
    refreshSignalVisibility();
  }

  function toggleArrivalCircle(on) {
    if (!arrivalCircle) return;
    if (on) arrivalCircle.addTo(map);
    else map.removeLayer(arrivalCircle);
  }

  function agentState(a) {
    if (a.route_status === "arrived") return "arrived";
    if (a.route_status === "error") return "error";
    if (a.waiting_at_signal) return "waiting";
    return "moving";
  }

  // Lay out agents that share a position in a grid so that they do not overlap; display coordinates only.
  // The backend already queues vehicles waiting at a node along the road; this handles the remaining ones.
  function spreadPositions(agents) {
    const groups = {};
    agents.forEach((a) => {
      const key = a.lat.toFixed(5) + "," + a.lng.toFixed(5);
      (groups[key] = groups[key] || []).push(a);
    });
    const SP = 0.00008; // grid spacing in degrees, about 9 m
    const pos = {};
    Object.values(groups).forEach((list) => {
      if (list.length === 1) {
        pos[list[0].agent_id] = [list[0].lat, list[0].lng];
        return;
      }
      list.sort((p, q) => String(p.agent_id).localeCompare(String(q.agent_id))); // stable order
      const perRow = Math.max(1, Math.ceil(Math.sqrt(list.length)));
      list.forEach((a, i) => {
        const r = Math.floor(i / perRow), c = i % perRow;
        pos[a.agent_id] = [a.lat - SP * r, a.lng + SP * c];
      });
    });
    return pos;
  }

  function updateAgents(agents) {
    lastAgents = agents;
    const eventAgents = agents.filter((a) => a.role !== "ambient");
    const ambientAgents = agents.filter((a) => a.role === "ambient");
    const seen = new Set();
    const pos = spreadPositions(ambientOn ? agents : eventAgents);
    eventAgents.forEach((a) => {
      seen.add(a.agent_id);
      upsertAgentDot(a, pos[a.agent_id] || [a.lat, a.lng], agentState(a));
    });
    if (ambientOn) {
      ambientAgents.forEach((a) => {
        seen.add(a.agent_id);
        upsertAmbientDot(a, pos[a.agent_id] || [a.lat, a.lng]);
      });
    }
    Object.keys(agentMarkers).forEach((id) => {
      if (!seen.has(id)) { map.removeLayer(agentMarkers[id]); delete agentMarkers[id]; }
    });
  }

  function toggleAmbient(on) {
    ambientOn = on;
    if (lastAgents.length) updateAgents(lastAgents);
  }

  function upsertAgentDot(a, ll, state) {
    const radius = (a.vehicle_type === "motorcycle" ? 4 : 6) + zoomBump();
    let m = agentMarkers[a.agent_id];
    if (!m) {
      m = L.circleMarker(ll, {
        renderer: agentRenderer, radius, color: "#0b0f16", weight: 1.5,
        fillColor: STATE_COLOR[state], fillOpacity: 0.95,
      }).addTo(map);
      m.on("click", () => onAgentSelect && onAgentSelect(m._agentData));
      agentMarkers[a.agent_id] = m;
    } else {
      m.setLatLng(ll);
      m.setStyle({ fillColor: STATE_COLOR[state], radius });
    }
    m._agentData = a;
  }

  // Background vehicles: small gray dots that cannot be selected.
  function upsertAmbientDot(a, ll) {
    const radius = 3 + zoomBump();
    let m = agentMarkers[a.agent_id];
    if (!m) {
      m = L.circleMarker(ll, {
        renderer: agentRenderer, radius, stroke: false,
        fillColor: AMBIENT_COLOR, fillOpacity: 0.7, interactive: false,
      }).addTo(map);
      agentMarkers[a.agent_id] = m;
    } else {
      m.setLatLng(ll);
      m.setStyle({ radius });
    }
  }

  function updateRoads(roads) {
    lastRoads = roads;
    Object.values(roadById).forEach((l) => l.setStyle(BASE_ROAD));
    const w = roadWeight();
    const seen = new Set();
    roads.forEach((r) => {
      const layer = roadById[r.road_id];
      if (layer) {
        layer.setStyle({ color: r.color, weight: w, opacity: 0.85 });
      } else if (r.coords && r.coords.length > 1) {
        seen.add(r.road_id);
        const latlngs = r.coords.map((c) => [c[1], c[0]]);
        let ov = flowOverlay[r.road_id];
        if (!ov) {
          ov = L.polyline(latlngs, { color: r.color, weight: w, opacity: 0.85 }).addTo(map);
          flowOverlay[r.road_id] = ov;
        } else {
          ov.setLatLngs(latlngs);
          ov.setStyle({ color: r.color, weight: w, opacity: 0.85 });
        }
      }
    });
    Object.keys(flowOverlay).forEach((id) => {
      if (!seen.has(id)) { map.removeLayer(flowOverlay[id]); delete flowOverlay[id]; }
    });
  }

  // Path of the selected agent: ingress as a solid blue line, egress as a dashed pink one.
  function clearAgentPath() {
    if (agentPathLayer) { map.removeLayer(agentPathLayer); agentPathLayer = null; }
  }

  function drawAgentPath(ingress, egress) {
    clearAgentPath();
    if (!map) return;
    const grp = L.layerGroup();
    if (ingress && ingress.length > 1) {
      L.polyline(ingress, { color: "#3FB6FF", weight: 4, opacity: 0.9 }).addTo(grp);
    }
    if (egress && egress.length > 1) {
      L.polyline(egress, { color: "#FF7AC6", weight: 4, opacity: 0.9, dashArray: "6 5" }).addTo(grp);
    }
    const start = (ingress && ingress[0]) || (egress && egress[0]);
    if (start) {
      L.circleMarker(start, { radius: 5, color: "#fff", weight: 1.5, fillColor: "#2FD17A", fillOpacity: 1 })
        .bindTooltip(T("出發地"), { direction: "top" }).addTo(grp);
    }
    const endArr = (egress && egress.length) ? egress : ingress;
    const end = endArr && endArr[endArr.length - 1];
    if (end) {
      L.circleMarker(end, { radius: 5, color: "#fff", weight: 1.5, fillColor: "#ff3b3b", fillOpacity: 1 })
        .bindTooltip(egress && egress.length ? T("返家終點") : T("目前位置／目的地"), { direction: "top" }).addTo(grp);
    }
    grp.addTo(map);
    agentPathLayer = grp;
  }

  return { init, setInit, updateAgents, updateRoads, updateSignalPhase, toggleSignals, toggleAmbient,
           toggleArrivalCircle,
           setViewReporter, resize, setDetectorReporter, setupDetectorDrag, addStagedDetector,
           getDetectors, detectorCount, clearDetectors, drawAgentPath, clearAgentPath };
})();
