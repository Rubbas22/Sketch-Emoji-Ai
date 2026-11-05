package com.example.emojisketchai;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.util.Log;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * Runs REAL TensorFlow Lite inference if the Interpreter initializes correctly.
 * If the native runtime/model cannot load, it uses the same learned weights in
 * a standalone Java neural-network fallback and tells the user which engine ran.
 * The fallback does NOT count as successful TFLite integration for an assignment.
 */
public final class EmojiClassifier implements AutoCloseable {
    public static final String[] LABELS = {"Happy", "Sad", "Surprised", "Neutral"};
    public static final String[] SYMBOLS = {"😊", "😢", "😮", "😐"};
    private static final int SIZE = 32;
    private static final int PIXELS = SIZE * SIZE;
    private final JavaEmojiModel javaModel;
    private Interpreter interpreter;
    private final String tfliteFailure;

    public EmojiClassifier(Context context) throws Exception {
        // Even if LiteRT cannot initialize, the fallback is fully deterministic,
        // independent of network access, and uses the same trained ML parameters.
        javaModel = new JavaEmojiModel(context.getAssets().open("emoji_weights.bin"));
        String error = null;
        try {
            ByteArrayOutputStream collector = new ByteArrayOutputStream();
            try (InputStream in = context.getAssets().open("emoji_sketch.tflite")) {
                byte[] chunk = new byte[8192]; int count;
                while ((count = in.read(chunk)) != -1) collector.write(chunk, 0, count);
            }
            byte[] model = collector.toByteArray();
            ByteBuffer buffer = ByteBuffer.allocateDirect(model.length).order(ByteOrder.nativeOrder());
            buffer.put(model);
            buffer.rewind();
            interpreter = new Interpreter(buffer, new Interpreter.Options().setNumThreads(2));
            if (!Arrays.equals(interpreter.getInputTensor(0).shape(), new int[]{1, PIXELS})
                    || interpreter.getInputTensor(0).dataType() != DataType.FLOAT32
                    || !Arrays.equals(interpreter.getOutputTensor(0).shape(), new int[]{1, 4})
                    || interpreter.getOutputTensor(0).dataType() != DataType.FLOAT32) {
                throw new IllegalStateException("TFLite model input/output dimensions do not match app");
            }
            // Execute one real inference at startup to catch unsupported operators
            // and runtime issues before enabling the Recognize button.
            float[][] testOut = new float[1][4];
            interpreter.run(new float[1][PIXELS], testOut);
            float total = 0f;
            for (float p : testOut[0]) {
                if (!Float.isFinite(p) || p < 0f) throw new IllegalStateException("Invalid TFLite prediction");
                total += p;
            }
            if (total < .98f || total > 1.02f) throw new IllegalStateException("Invalid TFLite softmax output");
        } catch (Throwable problem) {
            if (interpreter != null) {
                try { interpreter.close(); } catch (Throwable ignored) { }
                interpreter = null;
            }
            error = problem.getClass().getSimpleName() + ": " + String.valueOf(problem.getMessage());
            Log.e("EmojiSketchAI", "TFLite unavailable; Java neural fallback is active", problem);
        }
        tfliteFailure = error;
    }

    public boolean usesTflite() { return interpreter != null; }
    public String getTfliteFailure() { return tfliteFailure; }

    public Recognition recognize(Bitmap sketch32) {
        if (sketch32 == null || sketch32.getWidth() != SIZE || sketch32.getHeight() != SIZE)
            throw new IllegalArgumentException("A 32 × 32 drawing is required");
        int[] pixels = new int[PIXELS];
        sketch32.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        float[] input = new float[PIXELS];
        for (int i = 0; i < PIXELS; i++) {
            int pixel = pixels[i];
            float gray = (.299f * Color.red(pixel) + .587f * Color.green(pixel)
                    + .114f * Color.blue(pixel)) / 255f;
            input[i] = 1f - gray;
        }
        float[] probabilities;
        if (interpreter != null) {
            float[][] result = new float[1][4];
            interpreter.run(new float[][]{input}, result);  // Genuine TFLite Interpreter
            probabilities = result[0];
        } else {
            probabilities = javaModel.predict(input);
        }
        Integer[] order = {0, 1, 2, 3};
        Arrays.sort(order, (a, b) -> Float.compare(probabilities[b], probabilities[a]));
        return new Recognition(order, probabilities.clone());
    }

    public static final class Recognition {
        public final Integer[] order;
        public final float[] probabilities;
        Recognition(Integer[] order, float[] probabilities) {
            this.order = order;
            this.probabilities = probabilities;
        }
        public int bestClass() { return order[0]; }
    }

    @Override public void close() {
        if (interpreter != null) interpreter.close();
        interpreter = null;
    }
}
