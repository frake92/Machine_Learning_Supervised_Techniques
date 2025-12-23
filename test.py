import tensorflow as tf
import time

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

def benchmark(size):
    with tf.device('/GPU:0'):
        a = tf.random.normal([size, size])
        b = tf.random.normal([size, size])
        
        memory_mb = (size * size * 4 * 2) / (1024**2)  # 2 mátrix, float32
        print(f"Mátrix {size}x{size}: ~{memory_mb:.0f} MB foglalva")
        
        start = time.time()
        c = tf.matmul(a, b)
        c.numpy()
        end = time.time()
        
        return end - start

print("Növekvő memória teszt:")
for size in [1000, 5000, 10000, 15000, 20000]:
    t = benchmark(size)
    print(f"  → Idő: {t:.4f} mp\n")