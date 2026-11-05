package com.example.emojisketchai;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * A transparent CPU-only fallback which runs the SAME trained neural-network
 * weights as the .tflite model. This is not TensorFlow Lite inference: the UI
 * explicitly labels fallback mode so it cannot be mistaken for TFLite evidence.
 *
 * Model layers: 1024 -> 128 ReLU -> 48 ReLU -> 4 Softmax.
 */
public final class JavaEmojiModel {
    private final float[] w1, b1, w2, b2, w3, b3;

    public JavaEmojiModel(InputStream source) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] chunk = new byte[8192];
        int count;
        try (InputStream in = source) {
            while ((count = in.read(chunk)) != -1) out.write(chunk, 0, count);
        }
        ByteBuffer buf = ByteBuffer.wrap(out.toByteArray()).order(ByteOrder.LITTLE_ENDIAN);
        if (buf.remaining() < 8 || buf.get() != 'E' || buf.get() != 'M'
                || buf.get() != 'O' || buf.get() != 'W' || buf.getInt() != 1) {
            throw new IOException("Invalid neural network weight file");
        }
        w1 = floats(buf, 128 * 1024);
        b1 = floats(buf, 128);
        w2 = floats(buf, 48 * 128);
        b2 = floats(buf, 48);
        w3 = floats(buf, 4 * 48);
        b3 = floats(buf, 4);
        if (buf.hasRemaining()) throw new IOException("Unexpected trailing model bytes");
    }

    private static float[] floats(ByteBuffer buf, int expected) throws IOException {
        if (buf.remaining() < 4 || buf.getInt() != expected || buf.remaining() < expected * 4)
            throw new IOException("Model weights have an unexpected shape");
        float[] values = new float[expected];
        for (int i = 0; i < expected; i++) values[i] = buf.getFloat();
        return values;
    }

    private static float[] dense(float[] input, float[] weights, float[] bias, boolean relu) {
        int outSize = bias.length;
        int inSize = input.length;
        float[] output = new float[outSize];
        for (int row = 0; row < outSize; row++) {
            float value = bias[row];
            int offset = row * inSize;
            for (int col = 0; col < inSize; col++) value += weights[offset + col] * input[col];
            output[row] = relu ? Math.max(0f, value) : value;
        }
        return output;
    }

    public float[] predict(float[] pixels) {
        if (pixels == null || pixels.length != 1024) {
            throw new IllegalArgumentException("Expected exactly 1024 grayscale values");
        }
        float[] h1 = dense(pixels, w1, b1, true);
        float[] h2 = dense(h1, w2, b2, true);
        float[] result = dense(h2, w3, b3, false);
        float max = Math.max(Math.max(result[0], result[1]), Math.max(result[2], result[3]));
        float total = 0;
        for (int i = 0; i < result.length; i++) {
            result[i] = (float) Math.exp(result[i] - max);
            total += result[i];
        }
        for (int i = 0; i < result.length; i++) result[i] /= total;
        return result;
    }
}
