#!/usr/bin/env python3
"""Convert the trained neural network via TensorFlow's official converter.

Use in a separate environment with TensorFlow 2.x installed:
  pip install tensorflow numpy
  python tools/convert_via_tensorflow.py

Weights were learned by the offline PyTorch training script and stored in
learned_weights.npz. This rebuilds an equivalent Keras model, assigns the learned
weights, and converts through tf.lite.TFLiteConverter.from_keras_model().
The Android app already contains a complete .tflite so running this is optional.
"""
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT=Path(__file__).resolve().parents[1]
w=np.load(ROOT/'tools'/'learned_weights.npz')
# Equivalent MLP architecture; same learned parameters and preprocessing.
model=tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1024,),dtype=tf.float32),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dense(48,activation='relu'),
    tf.keras.layers.Dense(4,activation='softmax'),
])
model.set_weights([w['w1'].T,w['b1'],w['w2'].T,w['b2'],w['w3'].T,w['b3']])
converter=tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations=[] # Keep float32 model for transparent input/output.
content=converter.convert()
out=ROOT/'app/src/main/assets/emoji_sketch.tflite'
# A newly converted model can have different internal graph op/tensor counts.
# The Android app depends ONLY on the [1,1024] FP32 input and [1,4] output.
out.write_bytes(content)
interp=tf.lite.Interpreter(model_content=content)
interp.allocate_tensors()
print('TensorFlow TFLite model exported:',out,len(content),'bytes')
print('Input:',interp.get_input_details()[0]['shape'],'Output:',interp.get_output_details()[0]['shape'])
