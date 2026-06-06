import numpy as np
from time import time
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

def fft_radix2_optimized(x):
    def bit_reverse_indices(n):
        bits = int(np.log2(n))
        indices = np.arange(n)
        reversed_indices = np.array([int('{:0{width}b}'.format(i, width=bits)[::-1], 2) for i in indices])
        return reversed_indices

    N = len(x)
    if N & (N - 1) != 0:
        raise ValueError("Length must be power of 2")

    x = np.asarray(x, dtype=complex)
    x = x[bit_reverse_indices(N)]

    m = 2
    while m <= N:
        W_m = np.exp(-2j * np.pi  / m)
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

def fft2_parallel(img):
    img = np.asarray(img, dtype=np.complex128)
    
    with Pool(cpu_count()) as p:
        Fr = p.map(fft_radix2_optimized, img)
        
    Fr_T = np.array(Fr).T
    
    with Pool(cpu_count()) as p:
        F = p.map(fft_radix2_optimized, Fr_T)
        
    return np.array(F).T

def fft2_custom(img, fn):
    img = np.asarray(img, dtype=np.complex128)
    F = np.apply_along_axis(fn, axis=1, arr=img)
    F = np.apply_along_axis(fn, axis=0, arr=F)
    return F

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
    
    # Warmup
    _ = fft2_custom(img_512[:64, :64], fft_radix2_optimized)
    _ = fft2_parallel(img_512[:64, :64])
    
    print("--- Running 512x512 ---")
    out_std, t_std = timeit(img_512, lambda x: fft2_custom(x, fft_radix2_optimized), "Standard CPU (Sequential)")
    out_par, t_par = timeit(img_512, fft2_parallel, "Standard CPU (Multiprocessing)")
    
    img_1024 = np.zeros((1024, 1024), dtype=np.float32)
    img_1024[400:624, 400:624] = 255.0
    
    print("\n--- Running 1024x1024 ---")
    _, t_std_1k = timeit(img_1024, lambda x: fft2_custom(x, fft_radix2_optimized), "Standard CPU (Sequential)")
    _, t_par_1k = timeit(img_1024, fft2_parallel, "Standard CPU (Multiprocessing)")
    
    # Visualization
    imgBack = np.fft.ifft2(out_par)
    plt.figure(figsize=(10, 5))
    plt.subplot(121)
    plt.title("Original Image")
    plt.imshow(img_512, cmap='gray')
    plt.subplot(122)
    plt.title("Reconstructed")
    plt.imshow(np.abs(imgBack), cmap='gray')
    plt.show()
