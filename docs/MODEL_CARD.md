# Model card — Emoji Sketch Classifier

**Purpose:** Educational recognition of four simple, hand-drawn emoji faces. Not intended for assessing real people's emotions, identity, or mental health.

**Input:** Float32 `[1, 1024]`: 32×32 RGB-to-grayscale (PIL-style luminance) inverted so black line = 1, white = 0. **Output:** Float32 `[1,4]`: probability distribution in order `happy`, `sad`, `surprised`, `neutral`.

**Architecture:** Fully-connected 1024→128→48→4 with fused ReLU, Softmax output. The model is a supervised neural network, not rule-based classification.

**Dataset:** 7,200 synthetic cartoon faces generated procedurally with varied line widths, ellipse radii, position, rotation, and mouth geometry. Random 88%/12% train/test split over this same synthetic data distribution.

**Training:** PyTorch, cross entropy, Adam; random seed 20261030. The offline environment did not have TensorFlow; the trained network was serialized to the open TFLite v3 schema directly. A standard TensorFlow/Keras conversion script based on the learned weights is included separately.

**Synthetic validation:** 97.11% on held-out generator examples. This is not a real-world drawing accuracy estimate. No independently collected handwriting or classroom drawings were used for validation. A new group of 600 synthetic samples from a different random seed reached 592/600, but those still share the same synthetic generator.

**Limitations:** Out-of-distribution hand sketches can be predicted incorrectly, and the four labels may be inappropriate for non-face doodles. The confidence percentage is a softmax output, not calibrated correctness probability.

**Compatibility:** Small float32 model (~540 KiB), CPU-only inference, on-device and offline. The LiteRT native runtime still requires 16 KB APK packaging and ELF checks on the built application.
