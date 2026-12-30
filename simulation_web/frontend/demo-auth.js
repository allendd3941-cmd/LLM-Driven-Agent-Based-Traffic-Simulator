/* Optional demo access token, needed only when the backend sets DEMO_TOKEN.
   A token given as /?token=XXX is kept in sessionStorage (survives a reload of this tab) and removed from
   the address bar so that it is not visible on a projector. It is then sent as ?token= on the WebSocket
   and as the X-Demo-Token header on mutating API calls. */
const DemoAuth = (() => {
  const KEY = "demoToken";
  const AUTH_CLOSE_CODE = 4003;  // same value as access.py: bad token, do not reconnect
  let token = "";
  try {
    const u = new URL(location.href);
    const t = u.searchParams.get("token");
    if (t) {
      token = t;
      // Remove it from the URL only once stored; if storage is blocked, a reload still needs it there.
      try {
        sessionStorage.setItem(KEY, t);
        u.searchParams.delete("token");
        history.replaceState(history.state, "", u.pathname + u.search + u.hash);
      } catch (_) { /* keep the token in the URL */ }
    } else {
      try { token = sessionStorage.getItem(KEY) || ""; } catch (_) { token = ""; }
    }
  } catch (_) { token = ""; }

  return {
    AUTH_CLOSE_CODE,
    // Query string for the WebSocket URL; empty without a token.
    wsQuery: () => (token ? "?token=" + encodeURIComponent(token) : ""),
    // Add the token to fetch headers; returns them unchanged without a token.
    headers: (h) => (token ? Object.assign({}, h, { "X-Demo-Token": token }) : h),
  };
})();
