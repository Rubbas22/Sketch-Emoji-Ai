# Manual Android application test plan

Build first (see README). Do not claim screenshots or results were produced by a real device until you have run these tests.

| Test | Steps | Expected |
|---|---|---|
| Startup | Launch the app | Title, canvas and ready status appear |
| Model load | Wait for status text | `AI model ready` without any exception |
| Empty input | Tap Recognize with empty canvas | Friendly warning, no crash |
| Example happy | Tap Example once, then Recognize | Happy with probability output |
| Example sad | Tap Example twice, then Recognize | Sad with probability output |
| Example surprised | Tap Example three times, then Recognize | Surprised with probability output |
| Example neutral | Tap Example four times, then Recognize | Neutral with probability output |
| Freehand drawing | Clear, draw an emoticon face, Recognize | Returns one of 4 classes and all probabilities |
| Undo | Draw a stroke, tap Undo | Most recent stroke disappears |
| Clear | Draw/Example, tap Clear | Canvas becomes blank and result hides |
| Offline | Enable airplane mode after install, repeat | Inference works without network |
| Orientation | Keep portrait; rotate test optional | No crash (drawing is not persisted on rotation) |
| 16KB | Use 16 KB emulator, run verification commands | All APK ZIP/ELF checks and app runtime tests pass |

## Screenshot evidence to collect in Android Studio / phone

1. Gradle sync successful.
2. Running app showing the empty drawing canvas.
3. Happy/sad/neutral/surprised sample recognition and top-4 percentages.
4. Freehand input and result.
5. APK Analyzer library alignment inspection.
6. PowerShell zipalign successful output and `adb shell getconf PAGE_SIZE = 16384`.

Do not fabricate screenshots. Put your real images in `captures/` locally when preparing Assignment No. 2 reports.
