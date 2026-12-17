"""
Run this on your training machine (or Colab), NOT on Render.

    pip install tensorflow tf2onnx onnxruntime numpy
    python convert_to_onnx.py

Input:  model.keras   (the model you trained, with preprocess_input inside it)
Output: model.onnx    (upload this to the backend repo)
"""
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import tensorflow as tf

model = tf.keras.models.load_model("model.keras")

# Export as a TensorFlow SavedModel (Keras 3 uses .export, Keras 2 uses .save)
if hasattr(model, "export"):
    model.export("saved_model")
else:
    model.save("saved_model")

subprocess.run(
    [
        sys.executable, "-m", "tf2onnx.convert",
        "--saved-model", "saved_model",
        "--output", "model.onnx",
        "--opset", "13",
    ],
    check=True,
)

# ---- Verify: Keras and ONNX must give (almost) the same answer ----
x = np.random.randint(0, 256, (1, 224, 224, 3)).astype(np.float32)  # raw 0-255 pixels
keras_out = model.predict(x, verbose=0)

sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
channels_first = len(inp.shape) == 4 and inp.shape[1] == 3
xin = x.transpose(0, 3, 1, 2) if channels_first else x
onnx_out = sess.run(None, {inp.name: xin})[0]

print("input name :", inp.name, "shape:", inp.shape)
print("keras out  :", keras_out.reshape(-1))
print("onnx out   :", onnx_out.reshape(-1))
np.testing.assert_allclose(keras_out, onnx_out, atol=1e-3)
print("OK: ONNX model matches the Keras model.")
