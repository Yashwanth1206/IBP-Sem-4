import numpy as np
import cupy as cp
from time import time
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

def fft_radix2_cupy(x):
    def bit_reverse_indices(n):
        bits = int(cp.log2(n))
        indices = cp.arange(n)
        reversed_indices = cp.array([int('{:0{width}b}'.format(int(i), width=bits)[::-1], 2) for i in indices])
        return reversed_indices

    N = len(x)
    x = cp.asarray(x, dtype=complex)
    x = x[bit_reverse_indices(N)]

    m = 2
    while m <= N:
        W_m = cp.exp(-2j * cp.pi / m)
        half_m = m // 2
        for k in range(0, N, m):
            W = 1.0
            for j in range(half_m):
                t = W * x[k + j + half_m]
                u = x[k + j]
                x[k + j] = u + t
                x[k + j + half_m] = u - t
                W *= W_m
        m *= 2
    return x

def fft2_cupy(img):
    img_cp = cp.asarray(img, dtype=cp.complex128)
    rows, cols = img_cp.shape
    
    F = cp.zeros_like(img_cp)
    for i in range(rows):
        F[i, :] = fft_radix2_cupy(img_cp[i, :])
        
    F2 = cp.zeros_like(F)
    for j in range(cols):
        F2[:, j] = fft_radix2_cupy(F[:, j])
        
    return cp.asnumpy(F2)

def timeit(img, func, name):
    st = time()
    out = func(img)
    et = time()
    t = et - st
    print(f"[{name}] Time taken: {t:.4f} seconds")
    return out, t

if __name__ == '__main__':
    img_512 = np.zeros((512, 512), dtype=np.float32)
    img_512[200:312, 200:312] = 255.0
    
    try:
        _ = fft2_cupy(img_512[:64, :64])
    except: pass
    
    print("--- Running 512x512 ---")
    out_cp, t_cp = timeit(img_512, fft2_cupy, "CuPy GPU")
    
    img_1024 = np.zeros((1024, 1024), dtype=np.float32)
    img_1024[400:624, 400:624] = 255.0
    
    print("\n--- Running 1024x1024 ---")
    _, t_cp_1k = timeit(img_1024, fft2_cupy, "CuPy GPU")
