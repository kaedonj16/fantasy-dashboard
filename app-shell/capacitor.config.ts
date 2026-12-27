import type { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  // Placeholder bundle id / package name pending Apple Developer enrollment
  // and final bundle id confirmation. See README.md "Enrollment gate".
  appId: 'com.brfantasy.app',
  appName: 'BR Fantasy',
  // Capacitor requires a local webDir even though the shell loads the live
  // site. www/index.html is only an offline/fallback stub.
  webDir: 'www',
  // Appended to the WebView user agent. The server checks for the
  // "BRFantasyApp/1.0" marker to render app-only UI (for example the
  // Sign in with Apple button) and to offer native auth.
  appendUserAgent: 'BRFantasyApp/1.0',
  server: {
    // Remote-URL shell: the WebView loads the live site, not a bundled
    // copy of the web app.
    url: 'https://www.brfantasyfootball.com',
    androidScheme: 'https',
    allowNavigation: ['www.brfantasyfootball.com', 'brfantasyfootball.com'],
  },
};

export default config;
