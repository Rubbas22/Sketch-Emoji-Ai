package com.example.emojisketchai;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Rect;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.View;

import java.util.ArrayList;
import java.util.List;

/**
 * Touch-enabled canvas with deterministic drawing input. ScrollView must not
 * intercept drag strokes. AI input is a centered 32x32 grayscale sketch.
 */
public final class EmojiDrawingView extends View {
    private final List<Path> strokes = new ArrayList<>();
    private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint imagePaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Paint hintPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF area = new RectF();
    private Bitmap example;
    private Path currentStroke;
    private float lastX, lastY;
    private Runnable sketchEditedListener;

    public EmojiDrawingView(Context context, AttributeSet attrs) {
        super(context, attrs);
        strokePaint.setColor(Color.rgb(35, 42, 75));
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeCap(Paint.Cap.ROUND);
        strokePaint.setStrokeJoin(Paint.Join.ROUND);
        strokePaint.setStrokeWidth(12f * getResources().getDisplayMetrics().density);
        hintPaint.setColor(Color.rgb(159, 169, 192));
        hintPaint.setTextAlign(Paint.Align.CENTER);
        hintPaint.setTextSize(15f * getResources().getDisplayMetrics().scaledDensity);
        // Software canvas ensures consistent antialiasing when snapshotting.
        setLayerType(View.LAYER_TYPE_SOFTWARE, null);
        setClickable(true);
    }

    public void setOnSketchEditedListener(Runnable listener) {
        sketchEditedListener = listener;
    }

    private void notifyEdited() {
        if (sketchEditedListener != null) sketchEditedListener.run();
    }

    @Override protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        renderArtwork(canvas);
        if (isEmpty()) canvas.drawText("Draw a circle, two eyes, and a mouth",
                getWidth() / 2f, getHeight() / 2f, hintPaint);
    }

    private void renderArtwork(Canvas canvas) {
        if (example != null) {
            area.set(0, 0, getWidth(), getHeight());
            canvas.drawBitmap(example, null, area, imagePaint);
        }
        for (Path path : strokes) canvas.drawPath(path, strokePaint);
    }

    @Override public boolean onTouchEvent(MotionEvent event) {
        float x = Math.max(0f, Math.min(event.getX(), getWidth()));
        float y = Math.max(0f, Math.min(event.getY(), getHeight()));
        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                if (example != null) {
                    example = null;
                    strokes.clear();
                }
                currentStroke = new Path();
                currentStroke.moveTo(x, y);
                currentStroke.lineTo(x + .01f, y + .01f);
                strokes.add(currentStroke);
                lastX = x; lastY = y;
                // Tell the parent ScrollView to let this view handle drawing.
                if (getParent() != null) getParent().requestDisallowInterceptTouchEvent(true);
                notifyEdited();
                invalidate();
                return true;
            case MotionEvent.ACTION_MOVE:
                if (currentStroke == null) return false;
                for (int i = 0; i < event.getHistorySize(); i++) {
                    float hx = event.getHistoricalX(i), hy = event.getHistoricalY(i);
                    currentStroke.quadTo(lastX, lastY, (hx + lastX) / 2f, (hy + lastY) / 2f);
                    lastX = hx; lastY = hy;
                }
                currentStroke.quadTo(lastX, lastY, (x + lastX) / 2f, (y + lastY) / 2f);
                lastX = x; lastY = y;
                invalidate();
                return true;
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_CANCEL:
                if (currentStroke != null) currentStroke.lineTo(x, y);
                currentStroke = null;
                if (getParent() != null) getParent().requestDisallowInterceptTouchEvent(false);
                invalidate();
                return true;
            default:
                return false;
        }
    }

    public boolean isEmpty() { return example == null && strokes.isEmpty(); }

    public void clearDrawing() {
        strokes.clear();
        currentStroke = null;
        example = null;
        invalidate();
    }

    public void undo() {
        if (example != null) example = null;
        else if (!strokes.isEmpty()) strokes.remove(strokes.size() - 1);
        invalidate();
    }

    public void showExample(Bitmap bitmap) {
        strokes.clear();
        currentStroke = null;
        example = bitmap;
        invalidate();
    }

    /** Render the current artwork to the same 32x32 format used during training. */
    public Bitmap asModelBitmap() {
        if (getWidth() == 0 || getHeight() == 0)
            throw new IllegalStateException("Drawing canvas has not been laid out");
        // Training examples are already correctly scaled 32x32 bitmaps.
        if (example != null) return Bitmap.createScaledBitmap(example, 32, 32, true).copy(Bitmap.Config.ARGB_8888, false);

        Bitmap large = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888);
        Canvas preview = new Canvas(large);
        preview.drawColor(Color.WHITE);
        preview.save();
        preview.scale(128f / getWidth(), 128f / getHeight());
        renderArtwork(preview);
        preview.restore();

        int[] p = new int[128 * 128];
        large.getPixels(p, 0, 128, 0, 0, 128, 128);
        int minX=128, minY=128, maxX=-1, maxY=-1;
        for (int y=0; y<128; y++) for (int x=0; x<128; x++) {
            int c = p[y*128+x];
            // Ignore nearly white antialiasing outside the actual drawing.
            if (Color.red(c) < 220 || Color.green(c) < 220 || Color.blue(c) < 220) {
                minX=Math.min(minX,x); maxX=Math.max(maxX,x);
                minY=Math.min(minY,y); maxY=Math.max(maxY,y);
            }
        }
        Bitmap small = Bitmap.createBitmap(32, 32, Bitmap.Config.ARGB_8888);
        Canvas result = new Canvas(small);
        result.drawColor(Color.WHITE);
        if (maxX >= minX && maxY >= minY) {
            int width=maxX-minX+1, height=maxY-minY+1;
            float scale=24f/Math.max(width,height);
            float drawW=width*scale, drawH=height*scale;
            Rect src=new Rect(minX,minY,maxX+1,maxY+1);
            RectF dest=new RectF((32-drawW)/2, (32-drawH)/2,
                    (32+drawW)/2,(32+drawH)/2);
            result.drawBitmap(large,src,dest,imagePaint);
        }
        large.recycle();
        return small;
    }
}
