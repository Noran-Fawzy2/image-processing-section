import numpy as np

# 1. Calculate gray levels
k = 12
L = 2**k
print(f"1. Number of gray levels: {L}")

# 2. Calculate theoretical storage required in MB
M, N = 1024, 1024
b_bits = M * N * k
b_bytes = b_bits / 8
b_mb = b_bytes / (1024**2)
print(f"2. Theoretical storage required: {b_mb:.3f} MB")

# 3. Create array and check actual memory usage
arr = np.zeros((1024, 1024), dtype=np.uint16)
real_mb = arr.nbytes / (1024**2)
print(f"3. Array size in memory using np.uint16: {real_mb:.3f} MB")