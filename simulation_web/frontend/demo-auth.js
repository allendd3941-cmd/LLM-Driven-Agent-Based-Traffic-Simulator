/* ================================================================
   demo-auth.js — 選用的 demo 存取 token（後端設 DEMO_TOKEN 時才有作用）
   開啟 http://<host>:<port>/?token=XXX → token 存進 sessionStorage（本分頁重新整理仍有效），
   並從網址列移除（投影時不外露）。之後 WS 連線帶 ?token=、修改型 API 帶 X-Demo-Token header。
   網址沒帶 token → 一切照舊（後端未設 DEMO_TOKEN 時本檔不影響任何行為）。
   ================================================================ */
const DemoAuth = (() => {
  const KEY = "demoToken";
  const AUTH_CLOSE_CODE = 4003;   // 與後端 access.py 一致：token 錯誤，不自動重連
  let token = "";
  try {
    const u = new URL(location.href);
    const t = u.searchParams.get("token");
    if (t) {
      token = t;
      // 存得進 sessionStorage 才從網址列移除；存不進（隱私模式等）就保留在網址，重新整理才不會遺失
      try {
        sessionStorage.setItem(KEY, t);
        u.searchParams.delete("token");
        history.replaceState(history.state, "", u.pathname + u.search + u.hash);
      } catch (_) { /* 保留網址上的 token */ }
    } else {
      try { token = sessionStorage.getItem(KEY) || ""; } catch (_) { token = ""; }
    }
  } catch (_) { token = ""; }

  return {
    AUTH_CLOSE_CODE,
    // 附加到 WS URL 的 query（無 token → 空字串）
    wsQuery: () => (token ? "?token=" + encodeURIComponent(token) : ""),
    // 合併進 fetch headers（無 token → 原樣回傳）
    headers: (h) => (token ? Object.assign({}, h, { "X-Demo-Token": token }) : h),
  };
})();
