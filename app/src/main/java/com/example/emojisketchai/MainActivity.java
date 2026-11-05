package com.example.emojisketchai;

import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.Button;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.InputStream;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Java app controller. Every button has an explicit click listener and feedback.
 * The prediction button only runs once a genuine trained model is initialized.
 * On load failure, the user can retry without reinstalling the application.
 */
public final class MainActivity extends Activity {
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private EmojiClassifier classifier;
    private EmojiDrawingView drawingView;
    private TextView statusText, engineStatus, predictionSymbol, predictionName, confidenceText;
    private TextView[] rankLines;
    private View resultsCard;
    private ProgressBar confidenceBar;
    private Button predictButton, retryButton;
    private ScrollView scroll;
    private int exampleIndex = 0;
    private final String[] exampleNames = {"happy", "sad", "surprised", "neutral"};
    private boolean isBusy = false;
    private volatile boolean isDestroyed = false;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        setContentView(R.layout.activity_main);
        drawingView = findViewById(R.id.sketchCanvas);
        statusText = findViewById(R.id.statusText);
        engineStatus = findViewById(R.id.engineStatus);
        predictionSymbol = findViewById(R.id.predictionSymbol);
        predictionName = findViewById(R.id.predictionName);
        confidenceText = findViewById(R.id.confidenceText);
        confidenceBar = findViewById(R.id.confidenceBar);
        resultsCard = findViewById(R.id.resultCard);
        predictButton = findViewById(R.id.predictButton);
        retryButton = findViewById(R.id.retryButton);
        scroll = findViewById(R.id.mainScroll);
        rankLines = new TextView[]{findViewById(R.id.rank1), findViewById(R.id.rank2),
                findViewById(R.id.rank3), findViewById(R.id.rank4)};

        resultsCard.setVisibility(View.GONE);
        retryButton.setVisibility(View.GONE);
        drawingView.setOnSketchEditedListener(() -> {
            resultsCard.setVisibility(View.GONE);
            statusText.setText("Sketch updated. Tap Recognize Emoji.");
        });

        findViewById(R.id.undoButton).setOnClickListener(v -> {
            boolean wasEmpty = drawingView.isEmpty();
            drawingView.undo();
            resetResult();
            feedback(wasEmpty ? "Nothing to undo" : "Last stroke removed");
        });
        findViewById(R.id.clearButton).setOnClickListener(v -> {
            drawingView.clearDrawing();
            resetResult();
            feedback("Canvas cleared. Draw a new face.");
        });
        findViewById(R.id.exampleButton).setOnClickListener(v -> loadNextExample());
        predictButton.setOnClickListener(v -> recognize());
        retryButton.setOnClickListener(v -> initializeModel());
        initializeModel();
    }

    private void feedback(String message) {
        statusText.setText(message);
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show();
    }
    private void resetResult() { resultsCard.setVisibility(View.GONE); }

    private void loadNextExample() {
        String label = exampleNames[exampleIndex];
        try (InputStream in = getAssets().open("examples/" + label + ".png")) {
            Bitmap bitmap = BitmapFactory.decodeStream(in);
            if (bitmap == null) throw new IllegalStateException("Image cannot be decoded");
            drawingView.showExample(bitmap);
            resetResult();
            exampleIndex = (exampleIndex + 1) % exampleNames.length;
            feedback("Loaded " + label + " example. Tap Recognize Emoji.");
        } catch (Exception error) {
            feedback("Example image error: " + error.getMessage());
        }
    }

    private void initializeModel() {
        if (isBusy) return;
        isBusy = true;
        predictButton.setEnabled(false);
        retryButton.setVisibility(View.GONE);
        engineStatus.setText("Initializing local AI model…");
        worker.execute(() -> {
            try {
                EmojiClassifier next = new EmojiClassifier(getApplicationContext());
                if (classifier != null) classifier.close();
                classifier = next;
                runOnUiThread(() -> {
                    if (isDestroyed) return;
                    isBusy = false;
                    predictButton.setEnabled(true);
                    if (next.usesTflite()) {
                        engineStatus.setText("AI engine: TensorFlow Lite ✓");
                    } else {
                        engineStatus.setText("AI engine: Java neural fallback (TFLite failed)");
                        retryButton.setVisibility(View.VISIBLE);
                        Log.w("EmojiSketchAI", "Interpreter unavailable: " + next.getTfliteFailure());
                    }
                    statusText.setText("AI ready. Draw a face or choose Example.");
                });
            } catch (Throwable issue) {
                Log.e("EmojiSketchAI", "Cannot initialize any model", issue);
                runOnUiThread(() -> {
                    if (isDestroyed) return;
                    isBusy = false;
                    engineStatus.setText("Model loading failed: " + issue.getClass().getSimpleName());
                    retryButton.setVisibility(View.VISIBLE);
                    predictButton.setEnabled(false);
                    statusText.setText("Tap Retry AI. See Logcat for details.");
                });
            }
        });
    }

    private void recognize() {
        if (isBusy) return;
        if (classifier == null) { feedback("AI not ready yet. Tap Retry AI."); return; }
        if (drawingView.isEmpty()) {
            feedback("Draw an emoji face or load an Example first.");
            return;
        }
        final Bitmap sketch;
        try { sketch = drawingView.asModelBitmap(); }
        catch (Exception problem) { feedback("Cannot capture drawing: " + problem.getMessage()); return; }

        isBusy = true;
        predictButton.setEnabled(false);
        engineStatus.setText(classifier.usesTflite()
                ? "Running TensorFlow Lite inference…" : "Running Java neural fallback…");
        statusText.setText("Analyzing drawing…");
        worker.execute(() -> {
            try {
                EmojiClassifier.Recognition result = classifier.recognize(sketch);
                runOnUiThread(() -> {
                    if (!isDestroyed) showResult(result);
                });
            } catch (Throwable problem) {
                Log.e("EmojiSketchAI", "Recognition failed", problem);
                runOnUiThread(() -> {
                    if (!isDestroyed) statusText.setText("Recognition error: " + problem.getMessage());
                });
            } finally {
                sketch.recycle();
                runOnUiThread(() -> {
                    if (!isDestroyed) {
                        isBusy = false;
                        predictButton.setEnabled(true);
                        engineStatus.setText(classifier.usesTflite()
                                ? "AI engine: TensorFlow Lite ✓" : "AI engine: Java neural fallback (TFLite failed)");
                    }
                });
            }
        });
    }

    private void showResult(EmojiClassifier.Recognition result) {
        int winner = result.bestClass();
        float score = result.probabilities[winner];
        predictionSymbol.setText(EmojiClassifier.SYMBOLS[winner]);
        predictionName.setText(EmojiClassifier.LABELS[winner]);
        confidenceText.setText(String.format(Locale.US, "%.1f%% model score", score * 100));
        confidenceBar.setProgress(Math.round(score * 100));
        for (int i = 0; i < 4; i++) {
            int rank = result.order[i];
            rankLines[i].setText(String.format(Locale.US, "%s  %s            %.1f%%",
                    EmojiClassifier.SYMBOLS[rank], EmojiClassifier.LABELS[rank],
                    result.probabilities[rank] * 100));
        }
        resultsCard.setVisibility(View.VISIBLE);
        statusText.setText(classifier.usesTflite()
                ? "Recognition complete • processed offline with TFLite"
                : "Recognition complete • Java fallback; see TFLite warning above");
        // Scroll to the output card so it is visible without manual searching.
        resultsCard.post(() -> scroll.smoothScrollTo(0, resultsCard.getTop()));
    }

    @Override protected void onDestroy() {
        isDestroyed = true;
        worker.execute(() -> { if (classifier != null) classifier.close(); });
        worker.shutdown();
        super.onDestroy();
    }
}
