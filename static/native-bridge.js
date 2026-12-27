/* BR Fantasy native-shell bridge.
 *
 * Loaded ONLY on pages served to the Capacitor app shell: app.py adds this
 * script tag when the request User-Agent carries the shell's BRFantasyApp
 * marker (see capacitor.config.ts appendUserAgent). Regular web browsers
 * never receive it, and it also self-disables when no Capacitor bridge is
 * present, so it is inert if it ever lands on a normal page.
 *
 * Jobs:
 *  1. Intercept Google/Yahoo sign-in taps and run OAuth in the system
 *     browser (Google blocks OAuth in webviews). The server callback
 *     redirects to brfantasy://auth/callback?code=..., the App plugin's
 *     appUrlOpen listener catches it, and the webview loads
 *     /auth/native/exchange?code=... to receive its own session cookie.
 *  2. Render a Sign in with Apple button next to the Google sign-in button
 *     (Apple Guideline 4.8) and complete that flow via the native plugin +
 *     POST /auth/apple/native.
 */
(function () {
  "use strict";

  var cap = window.Capacitor;
  if (!cap || !cap.Plugins || !cap.Plugins.App) return;
  var Plugins = cap.Plugins;

  window.BRNative = { isShell: true };

  var SITE = window.location.origin;

  function withNativeParam(href) {
    var url = new URL(href, SITE);
    url.searchParams.set("native", "1");
    return url.toString();
  }

  function openSystemBrowser(href) {
    var url = withNativeParam(href);
    if (Plugins.Browser && Plugins.Browser.open) {
      Plugins.Browser.open({ url: url });
    } else {
      window.location.href = url;
    }
  }

  // ── OAuth deep-link return ──────────────────────────────────────────────
  Plugins.App.addListener("appUrlOpen", function (event) {
    var url;
    try {
      url = new URL(event.url);
    } catch (e) {
      return;
    }
    if (url.protocol !== "brfantasy:" || url.host !== "auth") return;
    var code = url.searchParams.get("code");
    if (!code) return;
    if (Plugins.Browser && Plugins.Browser.close) {
      Plugins.Browser.close().catch(function () {});
    }
    window.location.href =
      SITE + "/auth/native/exchange?code=" + encodeURIComponent(code);
  });

  // ── Intercept OAuth navigation ──────────────────────────────────────────
  document.addEventListener(
    "click",
    function (event) {
      var a = event.target && event.target.closest
        ? event.target.closest('a[href^="/auth/google"], a[href^="/auth/yahoo"]')
        : null;
      if (!a) return;
      event.preventDefault();
      openSystemBrowser(a.getAttribute("href"));
    },
    true
  );

  // The app also starts OAuth from JS (window.location.href = "/auth/...").
  // Route those through the system browser too.
  var _assign = window.location.assign.bind(window.location);
  function maybeIntercept(url) {
    if (typeof url !== "string") return false;
    if (url.indexOf("/auth/google") === 0 || url.indexOf("/auth/yahoo") === 0) {
      openSystemBrowser(url);
      return true;
    }
    return false;
  }
  window.location.assign = function (url) {
    if (!maybeIntercept(url)) _assign(url);
  };

  // ── Sign in with Apple ──────────────────────────────────────────────────
  var APPLE_BTN_CSS =
    ".br-apple-btn{display:flex;align-items:center;justify-content:center;gap:8px;" +
    "width:100%;margin-top:10px;padding:10px 16px;border:0;border-radius:8px;" +
    "background:#000;color:#fff;font:600 15px/1.2 system-ui,-apple-system,sans-serif;" +
    "cursor:pointer;text-decoration:none}" +
    ".br-apple-btn:active{opacity:.85}";

  function appleSignIn() {
    var plugin = Plugins.SignInWithApple;
    if (!plugin || !plugin.authorize) return;
    plugin
      .authorize({
        clientId: "com.brfantasy.app",
        redirectURI: SITE + "/auth/apple/native",
        scopes: "email name",
        state: "br-native",
      })
      .then(function (result) {
        var res = (result && result.response) || {};
        return fetch(SITE + "/auth/apple/native", {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            identity_token: res.identityToken || "",
            first_name: res.givenName || "",
            last_name: res.familyName || "",
          }),
        });
      })
      .then(function (resp) {
        return resp.json();
      })
      .then(function (data) {
        if (data && data.ok) {
          window.location.href = data.redirect || "/";
        }
      })
      .catch(function () {
        /* User cancelled or Apple unavailable: leave the page as-is. */
      });
  }

  function addAppleButtons() {
    if (!document.getElementById("br-apple-btn-style")) {
      var style = document.createElement("style");
      style.id = "br-apple-btn-style";
      style.textContent = APPLE_BTN_CSS;
      document.head.appendChild(style);
    }
    var anchors = document.querySelectorAll(
      'a.google-continue-btn[href^="/auth/google"]'
    );
    anchors.forEach(function (anchor) {
      if (anchor.dataset.brAppleAdded) return;
      anchor.dataset.brAppleAdded = "1";
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "br-apple-btn";
      btn.textContent = "Sign in with Apple";
      btn.addEventListener("click", function (event) {
        event.preventDefault();
        appleSignIn();
      });
      anchor.insertAdjacentElement("afterend", btn);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", addAppleButtons);
  } else {
    addAppleButtons();
  }
})();
