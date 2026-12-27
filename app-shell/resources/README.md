# App icon and splash sources

## Icon source (TODO: copy pending)

The icon source for the native builds is the existing PWA icon in the main
repo, not a new asset:

- `../../static/app-icon-512.png` (512x512) - primary icon source
- `../../static/app-icon-512-maskable.png` (512x512, maskable) - adaptive
  icon source for Android

Status: the binary copy into this folder (`resources/icon.png` and
`resources/icon-maskable.png`) was NOT done during the initial scaffold
because the scaffolding environment could not run shell commands inside
the repo worktree. Copy them with:

```sh
cp ../../static/app-icon-512.png resources/icon.png
cp ../../static/app-icon-512-maskable.png resources/icon-maskable.png
```

Then generate all platform icon sizes from `resources/icon.png` during the
first real native build (for example with `@capacitor/assets`:
`npx capacitor-assets generate`).

## Splash screens (referenced, not duplicated)

Splash images already exist in the main repo under `../../static/splash/`
(for example `splash-1290x2796.png` and `splash-1290x2796-dark.png`, plus
the other device sizes in that folder). They are referenced here rather
than duplicated as binaries in `app-shell/`. Pick the largest light/dark
pair from that folder as the splash source when generating native assets.
