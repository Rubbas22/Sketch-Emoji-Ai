# 16 KB page-size compatibility (required verification)

The project avoids a previous problem: `APK is not compatible with 16 KB devices; LOAD segments not aligned at 16 KB boundaries`.

Configuration:
- Android Gradle Plugin **8.8.2** (higher than Google's 8.5.1 minimum).
- Gradle **8.10.2**, Java **17**.
- LiteRT **1.4.2** via `com.google.ai.edge.litert:litert:1.4.2`.
- `packaging.jniLibs.useLegacyPackaging = false` for uncompressed alignment.
- No custom C/C++ native libraries, no Android native code built by this project.
- ABI filters: arm64-v8a and x86_64; no 32-bit device support.
- There is **no** `android:pageSizeCompat` warning-suppression workaround.

**A modern AGP version is not sufficient by itself**: you must check the prebuilt `.so` files that LiteRT contributes. Source code in Java does not make native dependencies 16 KB compatible automatically.

## Build the Android application

From the project directory in Windows Terminal (PowerShell):

```powershell
.\gradlew.bat assembleDebug
```

APK output: `app\build\outputs\apk\debug\app-debug.apk`.

## Check APK ZIP alignment

Install SDK Build Tools 35.0.0 or newer in Android Studio. In PowerShell:

```powershell
$sdk = "$env:LOCALAPPDATA\Android\Sdk"
& "$sdk\build-tools\35.0.0\zipalign.exe" -v -c -P 16 4 ".\app\build\outputs\apk\debug\app-debug.apk"
```

**Expected:** `Verification successful`. If not, the result is **FAIL** and the APK must be fixed.

## Check ELF LOAD segment alignment (not covered by ZIP alignment)

Use **Android Studio → Build → Analyze APK**; inspect the `lib` directory for warnings. For any native `.so` files, use NDK `llvm-objdump.exe -p`:

```powershell
& "$sdk\ndk\28.0.12433566\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-objdump.exe" -p ".\extracted\lib\arm64-v8a\libSomeNativeLibrary.so" | Select-String "LOAD"
```

Actual filename/path depends on what Gradle packaged; unzip the APK to inspect. Every `LOAD` segment must have alignment **at least** `2**14` (16 KB). Install a supported NDK under SDK Manager first if needed.

## Runtime test

Create an Android 15+ **16 KB page size** emulator image in Android Studio, or use a compatible physical 16 KB device. Start the emulator and confirm:

```powershell
adb shell getconf PAGE_SIZE
```

Expected: `16384`. Then install, launch, load example, and recognize drawings. A 4 KB emulator does not prove 16 KB compatibility.

This generated project cannot be declared 16 KB verified until **all checks** succeed on its final built APK.

Source: https://developer.android.com/guide/practices/page-sizes
