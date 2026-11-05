# Architecture overview

UI (`activity_main.xml`) → `MainActivity.java` → `EmojiDrawingView.asModelBitmap()` → `EmojiClassifier.recognize()` → LiteRT `Interpreter.run()` → 4 softmax probabilities → result UI.

- `EmojiDrawingView`: captures finger strokes with Android `Path` objects; rescales the drawing to exactly 32×32 pixels.
- `EmojiClassifier`: converts each pixel into float32 grayscale, runs `emoji_sketch.tflite` offline, sorts probabilities, and returns a result.
- `MainActivity`: buttons, UI state, sample drawings, and a background executor for model loading and prediction.
- `assets/emoji_sketch.tflite`: trained neural network, input `[1,1024]`, output `[1,4]`.
- `assets/examples/`: four generated reference drawings for reproducible demonstrations.

Model architecture: 1024 input values → Dense(128, ReLU) → Dense(48, ReLU) → Dense(4) → Softmax.

The dataset consists of programmatically generated face sketches. It is **not** a natural-photo facial emotion detector and it does not attempt to assess human emotions. Only the four designated cartoon sketches are supported.

See `tools/train_and_export.py` for PyTorch training, `tools/inspect_and_test_model.py` for portable FlatBuffer checks and `tools/convert_via_tensorflow.py` for canonical TensorFlow Lite conversion of the same trained weights.
