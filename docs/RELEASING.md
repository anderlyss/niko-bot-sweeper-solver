# Releasing

Internal steps for maintainers. End users can ignore this file.

## 1. Verify the package job

Wait for the latest **Package Windows** run on `main` to finish green. It builds the one-dir
PyInstaller artifact, runs `NikoSweeper.exe --version` and `--smoke`, and uploads
`NikoSweeper-windows-x64.zip`.

## 2. Clean Windows smoke

Download the latest artifact and test it on a clean Windows machine:

- launch `NikoSweeper.exe`;
- confirm the window/taskbar icon and the main screens render;
- import a small working recording if available, or open the Solver with a screenshot;
- save a session entry, reopen the app, and confirm it persists;
- check that runtime data is under `%LOCALAPPDATA%\NikoSweeper` unless overridden.

No installer or code signing is included; SmartScreen may warn.

## 3. Tag

Only after the clean Windows smoke:

```bash
git tag -a vX.Y.Z -m "Niko Sweeper Solver vX.Y.Z"
git push origin vX.Y.Z
```

The tag triggers the Windows workflow. It rebuilds the artifact and attaches
`NikoSweeper-windows-x64.zip` to the GitHub Release, using `CHANGELOG.md` as the release body.

## 4. Post-release

Confirm the release contains the ZIP and the expected notes. Keep the tag immutable; fix forward
with a new patch release if needed.
