# Native Auth Handoff - Design Note

How sign-in works between this Capacitor shell and the BR Fantasy server.
The server endpoints named here are the full list the shell depends on;
they are being built by the server team in parallel. Do not invent
additional endpoints.

## Why a handoff exists at all

OAuth providers (Google, Yahoo) block or degrade sign-in inside embedded
WebViews. So OAuth runs in the system browser, and a one-time code hands
the resulting session back into the app WebView, where the session cookie
must live for the app to stay signed in.

The shell is identified to the server by the user agent marker
`BRFantasyApp/1.0` (see `appendUserAgent` in `capacitor.config.ts`). The
server uses it to render app-only UI and to offer the native flow.

## Google / Yahoo flow (system browser + deep link)

1. The user taps sign in inside the app. When the page (in the shell)
   requests native auth, the shell intercepts navigation to
   `/auth/google` (and likewise `/auth/yahoo`).
2. The shell opens that auth URL in the system browser using
   `@capacitor/browser` (`Browser.open`). The OAuth consent flow runs
   there, outside the WebView.
3. The server's OAuth callback finishes and redirects the browser to the
   custom scheme:

   ```
   brfantasy://auth/callback?code=<one-time code>
   ```

   The scheme is registered in iOS `Info.plist` (`CFBundleURLTypes`) and
   in the Android `AndroidManifest.xml` intent-filter.
4. The OS delivers the URL to the app. The shell catches it with
   `@capacitor/app`'s `appUrlOpen` event, closes the system browser
   (`Browser.close`), and extracts `code`.
5. The shell navigates the WebView to:

   ```
   https://www.brfantasyfootball.com/auth/native/exchange?code=<code>
   ```

   That page verifies the one-time code server-side and sets the session
   cookie in the WebView, landing the user signed in inside the app.

Universal Links / App Links for
`https://www.brfantasyfootball.com/auth/native/...` (iOS
associated-domains entitlement, Android `autoVerify` intent-filter) are
the verified-link path into the same `/auth/native/` surface, so links
under that prefix open the app instead of a browser tab when installed.

Shell-side listener sketch (reference only, Phase 1 wires config, not
this code):

```ts
import { App } from '@capacitor/app';
import { Browser } from '@capacitor/browser';

App.addListener('appUrlOpen', async ({ url }) => {
  const parsed = new URL(url);
  if (parsed.protocol === 'brfantasy:' && parsed.pathname === '/callback') {
    const code = parsed.searchParams.get('code');
    await Browser.close();
    if (code) {
      window.location.href =
        'https://www.brfantasyfootball.com/auth/native/exchange?code=' +
        encodeURIComponent(code);
    }
  }
});
```

Note: the exact host/path parsing of `brfantasy://auth/callback` (host
`auth`, path `/callback`) must be verified against a real build in
Phase 1 testing; the sketch above is illustrative.

## Sign in with Apple flow (native plugin, no browser)

1. The server renders the Sign in with Apple button only for the app
   shell (user agent marker present). The web/PWA never shows it.
2. Tapping it triggers the native plugin
   `@capacitor-community/apple-sign-in`, which presents the system
   Apple ID sheet. No browser is involved.
3. The plugin returns an identity token. The shell POSTs that token to:

   ```
   POST /auth/apple/native
   ```

4. The server verifies the identity token with Apple server-side and, on
   success, sets the session cookie directly. The WebView is already the
   app's own, so no code exchange or deep link is needed for this flow.

## Rules the shell must keep

- One-time codes only in the deep link; never put a session cookie, a
  session id, or an OAuth access/refresh token in a `brfantasy://` URL.
- The exchange step happens over HTTPS inside the WebView so the session
  cookie is set on `www.brfantasyfootball.com` in the WebView's cookie
  store.
- If `appUrlOpen` delivers a callback with no `code`, close the browser
  and return the user to the site's normal sign-in page; surface the
  failure there, not in native UI.
