import tensorflow as tf

print("TensorFlow version:", tf.__version__)
print("Available devices:", tf.config.list_physical_devices())

if any("GPU" in d.device_type for d in tf.config.list_physical_devices()):
    print("✅ Metal GPU acceleration is active on your Mac!")
else:
    print("⚠️ GPU not detected — TensorFlow is using CPU only.")
