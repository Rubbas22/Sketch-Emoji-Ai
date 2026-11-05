# Emoji Sketch AI — Fixed Release (v1.1) — Java + XML + TensorFlow Lite

A complete **Android Studio Java source project** for a mini-assignment. Draw a face on the screen or load one of four built-in sketches, then identify the drawing as **Happy / Sad / Surprised / Neutral** using a **real, trained neural network** running entirely offline with TensorFlow Lite (Google LiteRT).

The `.tflite` model is **already bundled**. You do not have to download a model, sign up for an API, or run Python to use the Android app.

> **Build & 16 KB test status:** The model graph was inspected and reference sketches were evaluated offline with its trained weights. The Android application has **not** been compiled/tested on an emulator or phone in the authoring environment (Android SDK / Gradle dependencies not available here). Android UI, JNI ELF LOAD alignment, and runtime compatibility require the on-device checks below. Do **not** describe the app as phone-tested until those pass.


## Fixed version (v1.1): buttons and recognition troubleshooting

This ZIP supersedes the previous Emoji Sketch AI project. Android package name is unchanged,
so **uninstall the old app if Android Studio is still launching the previous version**,
then install this release (versionCode 2) from the new project folder.

Changes:
- Undo, Clear, Example, Recognize, and **Retry TensorFlow Lite** buttons have click handlers with visible feedback.
- Canvas touch handling keeps parent scrolling from interrupting finger sketches.
- A sketch is centered/scaled to 32×32 for more reliable predictions.
- TFLite is preflight-tested at startup. The interface explicitly displays **AI engine: TensorFlow Lite** when active.
- If TFLite cannot load, the button still works through a **Java neural fallback with the exact trained weights**. The UI displays **Java neural fallback (TFLite failed)** and a retry button. This fallback is **not** a successful TensorFlow Lite integration for your assignment. Solve the TFLite error before documenting successful TFLite results.
- Included deterministic `emoji_weights.bin` is used only for that fallback; `emoji_sketch.tflite` is still the primary model.

### Quick test

1. Open this **Fixed** project in Android Studio and build/run it.
2. Confirm the purple status says **AI engine: TensorFlow Lite ✓**. If it says **Java neural fallback**, save the Logcat entry under `EmojiSketchAI` and send it for debugging.
3. Tap **Example**. The drawing should immediately appear. Tap **Recognize Emoji**. A prediction should appear and the screen should scroll to it.
4. Tap **Clear** (canvas becomes blank), draw a complete face (circle + eyes + mouth), and recognize again.
5. Tap **Undo** after drawing. Test the **Retry TensorFlow Lite** button if it appears.

**Limitations:** This environment does not have the Android SDK, so neither the Android APK nor its bundled LiteRT native `.so` libraries could be compiled/verified here. Passing the desktop tests of the Java neural inference and XML syntax is **not proof of a working Android APK**. Complete both functional tests and the 16 KB ELF/ZIP alignment checks before your assignment submission.

## Features

- Finger-controlled sketch canvas, smooth brush, Undo, Clear.
- Four built-in sketches that cycle when you press **Example**.
- **Recognize Emoji** button; top prediction, emoji, confidence bar, and all four probabilities.
- Genuine trained model: float32 Dense(128) → Dense(48) → Dense(4), with ReLU and Softmax.
- Runs entirely on the device: no Internet, photo, camera, or storage permission.
- Java + XML layout. No Kotlin code.
- Designed with current 16 KB-compatible APK packaging; final compatibility requires verification.

## Prerequisites for Windows 11

1. Android Studio with JDK 17 (`Gradle JDK` set to Embedded JDK).
2. Android SDK **35** and Build Tools **35.0.0** (SDK Manager).
3. Internet access for the **first Gradle sync** to download Android Gradle Plugin, Gradle and official LiteRT dependency.
4. An Android phone supporting the target ABI **arm64-v8a**, or an **x86_64 emulator**, Android 7.0+ (`minSdk 24`).
5. For 16 KB verification: Android SDK `zipalign` and optional NDK 28+ `llvm-objdump`, plus a 16 KB emulator/device.

## Open and run (Windows 11)

1. Extract the ZIP, preserving the entire `EmojiSketchAI_Java` directory.
2. Open **Android Studio → File → Open** and select the `EmojiSketchAI_Java` folder (the folder containing `settings.gradle`).
3. Approve Gradle sync. If asked, install SDK 35 and set Gradle JDK to 17.
4. Plug in an Android phone with USB debugging enabled, or select an x86_64 emulator in Device Manager.
5. Click **Run ▶**. For command-line builds, use `gradlew.bat assembleDebug` in the project folder.
6. Draw a happy/sad/surprised/neutral cartoon face, or press **Example**, then **Recognize Emoji**. Read the result and all four confidence scores.
7. **Example** cycles in this order: Happy → Sad → Surprised → Neutral.

The supplied Gradle bootstrap `.jar` is a small transparent source-included bootstrap (`tools/GradleWrapperMain.java`), **not the standard Gradle wrapper**. It downloads the official Gradle 8.10.2 distribution via HTTPS and invokes it. Android Studio uses it in the usual wrapper location. After the first online build you can replace it with Gradle's own wrapper by running `gradlew.bat wrapper --gradle-version 8.10.2` and committing the generated official wrapper files.

## Project structure

```
EmojiSketchAI_Java/
  app/
    build.gradle
    src/main/
      AndroidManifest.xml
      assets/
        emoji_sketch.tflite        # INCLUDED real trained model
        examples/                 # Four ready-to-try sample sketches
      java/com/example/emojisketchai/
        MainActivity.java         # UI event handling, thread management
        EmojiDrawingView.java     # Freehand drawing + 32x32 rendering
        EmojiClassifier.java      # Interpreter and preprocessing
      res/layout/activity_main.xml
      res/drawable/*.xml
      res/values/*.xml
  build.gradle, settings.gradle, gradle.properties
  gradlew, gradlew.bat, gradle/wrapper/*
  tools/
    train_and_export.py           # Synthetic dataset + supervised PyTorch training + TFLite serialization
    learned_weights.npz          # Saved trained model weights
    convert_via_tensorflow.py     # Alternative official TensorFlow converter route
    inspect_and_test_model.py    # Model schema & reference-sample check
    check_16kb_windows.ps1       # ZIP + ELF alignment checker for Windows 11
    training_metrics.json        # Synthetic validation results
  docs/
    ARCHITECTURE.md
    TEST_PLAN.md
    16KB_PAGE_SIZE.md
    MODEL_CARD.md
```

## How the AI works

For each sketch, Android renders a **32×32 white bitmap** with dark strokes, converts RGB pixels to grayscale (`0.299 R + 0.587 G + 0.114 B`), then inverts values: black=1.0, white=0.0. It passes 1,024 float32 values as an input shaped `[1,1024]`. The TFLite `Interpreter.run()` executes 3 trained fully connected layers with ReLU/Softmax and returns 4 probabilities shaped `[1,4]`. Java sorts the probabilities to show the likely emoji.

This is genuine supervised AI trained from **7,200 synthetic examples** of hand-drawn cartoon faces, not predetermined if/else output labels. Data augmentation includes line width, position, rotation and occasional missing outlines. The model has limited training diversity; inaccurate predictions on actual handwriting are possible. Confidence percentages are not calibrated measures of reliability.

Validation on a held-out random split of the **same synthetic generator**: see `tools/training_metrics.json`. This is not proof of generalization to independent hand drawings or other styles.

## How the .tflite model was generated

This environment had PyTorch but not TensorFlow or the Android SDK. The included `train_and_export.py` trains the actual neural network with PyTorch and encodes the learned float32 tensors into a **TFLite FlatBuffer v3** model using the documented schema (3 `FULLY_CONNECTED` operators with fused ReLU, one `SOFTMAX`). `inspect_and_test_model.py` checks the graph and runs NumPy forward passes against the same tensors. No model is downloaded or fetched dynamically.

**To demonstrate the standard TensorFlow conversion step required by the assignment**, install TensorFlow in a compatible Python environment and run:

```powershell
pip install tensorflow numpy
python tools/convert_via_tensorflow.py
```

This loads the included learned weights into an equivalent TensorFlow/Keras `Sequential` model, calls `tf.lite.TFLiteConverter.from_keras_model(...)`, saves `app/src/main/assets/emoji_sketch.tflite`, and tests the input/output tensor shape. You can then rebuild the app. That conversion requires TensorFlow and **has not been executed here**.

## 16 KB alignment

The Gradle config uses AGP **8.8.2**, Gradle **8.10.2** and LiteRT **1.4.2** with uncompressed libraries. We do not suppress compatibility warnings or ship a hand-built NDK library. Because LiteRT contains prebuilt native `.so` files, **the APK must be built and verified** using `zipalign -v -c -P 16 4`, ELF `LOAD` alignment inspection, and ideally an Android 15+ 16 KB emulator. See [`docs/16KB_PAGE_SIZE.md`](docs/16KB_PAGE_SIZE.md). After `assembleDebug`, run `powershell -ExecutionPolicy Bypass -File tools\check_16kb_windows.ps1` from the project root (install NDK r28+ first).

## Assignment No. 2 and acknowledgement

For **Part B Task 1**, you must also clone, open, run and analyze the teacher-provided repository: https://github.com/Uzair390-Del/NumberGuessingAppTflite.git. This project is a **separate new AI application**. It does not claim to have copied, inspected or executed that repository. Clone it locally and document its real code and execution in your theory report.

References: Google LiteRT: https://ai.google.dev/edge/litert ; Google 16 KB Android guidance: https://developer.android.com/guide/practices/page-sizes ; TensorFlow Lite converter: https://www.tensorflow.org/lite/convert .

## Licensing

Original app code, tiny FlatBuffer builder and synthetic data generator supplied for this assignment. Google LiteRT is Apache-2.0 licensed. PyTorch used for training is an external open-source library. No external copyrighted emoji training images were used; sample sketches are generated by the training script.

## If buttons still do not respond

- Check the installed app name: it should be **Emoji Sketch AI Fixed**, not the previous Emoji Sketch AI.
- In Android Studio select the extracted folder containing `settings.gradle`, not the old ZIP or its previous folder.
- Go to **Build > Clean Project**, then **Build > Rebuild Project**.
- Remove the previous app from the device before installing if Android Studio keeps launching an old installation.
- **Example** should immediately display a sketch even if the native TensorFlow Lite runtime is unavailable.
- If it fails, open **View > Tool Windows > Logcat**, filter for `EmojiSketchAI`, and note the first exception.
- If the UI shows `AI engine: Java neural fallback (TFLite failed)`, use the **Retry TensorFlow Lite** button and report the Logcat error. Fallback prediction is a diagnosis aid and does NOT meet the assignment's TFLite requirement until the native engine is fixed.

See [docs/FIX_VALIDATION.md](docs/FIX_VALIDATION.md) for the performed checks and still-required Android tests.
