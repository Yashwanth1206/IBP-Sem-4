import numpy as np
from numba import cuda
from time import time
import matplotlib.pyplot as plt
import math

@cuda.jit(device=True)
def reverse_bits(n, bits):
    rev = 0
    for i in range(bits):
        rev = (rev << 1) | (n & 1)
        n >>= 1
    return rev

@cuda.jit
def fft_row_kernel(data, bits):
    row = cuda.grid(1)
    if row >= data.shape[0]:
        return
        
    N = data.shape[1]
    
    for i in range(N):
        rev = reverse_bits(i, bits)
        if i < rev:
            tmp = data[row, i]
            data[row, i] = data[row, rev]
            data[row, rev] = tmp
            
    m = 2
    while m <= N:
        half_m = m // 2
        theta = -2.0 * math.pi / m
        W_m_real = math.cos(theta)
        W_m_imag = math.sin(theta)
        
        for k in range(0, N, m):
            W_real = 1.0
            W_imag = 0.0
            for j in range(half_m):
                u = data[row, k + j]
                v = data[row, k + j + half_m]
                
                t_real = W_real * v.real - W_imag * v.imag
                t_imag = W_real * v.imag + W_imag * v.real
                t = t_real + 1j * t_imag
                
                data[row, k + j] = u + t
                data[row, k + j + half_m] = u - t
                
                next_W_real = W_real * W_m_real - W_imag * W_m_imag
                next_W_imag = W_real * W_m_imag + W_imag * W_m_real
                W_real = next_W_real
                W_imag = next_W_imag
        m *= 2

def fft2_gpu(img):
    img = np.asarray(img, dtype=np.complex128)
    threads = 256
    
    d_img = cuda.to_device(img)
    blocks = (img.shape[0] + threads - 1) // threads
    bits = int(np.log2(img.shape[1]))
    fft_row_kernel[blocks, threads](d_img, bits)
    img_transformed_rows = d_img.copy_to_host()
    
    img_T = img_transformed_rows.T.copy()
    d_img_T = cuda.to_device(img_T)
    blocks_T = (img_T.shape[0] + threads - 1) // threads
    bits_T = int(np.log2(img_T.shape[1]))
    fft_row_kernel[blocks_T, threads](d_img_T, bits_T)
    
    final_img = d_img_T.copy_to_host().T
    return final_img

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
        _ = fft2_gpu(img_512[:64, :64])
    except: pass
    
    print("--- Running 512x512 ---")
    out_gpu, t_gpu = timeit(img_512, fft2_gpu, "Numba CUDA GPU")
    
    img_1024 = np.zeros((1024, 1024), dtype=np.float32)
    img_1024[400:624, 400:624] = 255.0
    
    print("\n--- Running 1024x1024 ---")
    _, t_gpu_1k = timeit(img_1024, fft2_gpu, "Numba CUDA GPU")
