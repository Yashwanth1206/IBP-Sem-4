import time
import random
import multiprocessing

def merge(left, right):
    result = []
    i = j = 0
    
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
            
    result.extend(left[i:])
    result.extend(right[j:])
    return result

def merge_sort(arr):
    if len(arr) <= 1:
        return arr
        
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    
    return merge(left, right)

def parallel_merge_sort_worker(arr):
    return merge_sort(arr)

def parallel_merge_sort(arr, num_processes=None):
    if len(arr) <= 1:
        return arr
    
    if num_processes is None:
        num_processes = multiprocessing.cpu_count()
        
    if len(arr) < 50000:
        return merge_sort(arr)
        
    chunk_size = max(1, len(arr) // num_processes)
    chunks = [arr[i:i + chunk_size] for i in range(0, len(arr), chunk_size)]
    
    with multiprocessing.Pool(processes=num_processes) as pool:
        sorted_chunks = pool.map(parallel_merge_sort_worker, chunks)
        
    while len(sorted_chunks) > 1:
        new_chunks = []
        for i in range(0, len(sorted_chunks), 2):
            if i + 1 < len(sorted_chunks):
                new_chunks.append(merge(sorted_chunks[i], sorted_chunks[i+1]))
            else:
                new_chunks.append(sorted_chunks[i])
        sorted_chunks = new_chunks
        
    return sorted_chunks[0]

if __name__ == "__main__":
    array_size = 1_000_000
    print(f"Generating an array of {array_size} random integers...")
    arr = [random.randint(0, 10_000_000) for _ in range(array_size)]
    
    print("\n--- Standard Merge Sort ---")
    start_time = time.time()
    arr_standard = merge_sort(arr.copy())
    standard_time = time.time() - start_time
    print(f"Time taken: {standard_time:.4f} seconds.")
    
    num_cpus = multiprocessing.cpu_count()
    print(f"\n--- Parallel Merge Sort ({num_cpus} processes) ---")
    start_time = time.time()
    arr_parallel = parallel_merge_sort(arr.copy(), num_processes=num_cpus)
    parallel_time = time.time() - start_time
    print(f"Time taken: {parallel_time:.4f} seconds.")
    
    print("\nVerifying Correctness...")
    assert arr_standard == arr_parallel, "Parallel sort result does not match standard sort!"
    assert arr_standard == sorted(arr), "Standard sort output is incorrect!"
    print("Correctness verified!")
    
    report = "Merge Sort Algorithm Implementation Report\n"
    report += "=" * 42 + "\n\n"
    report += f"Environment:\n"
    report += f"- Array Size: {array_size:,} integers\n"
    report += f"- Processes Available (Local Cores): {num_cpus}\n\n"
    report += "Performance Results:\n"
    report += f"- Standard Merge Sort Time: {standard_time:.4f} seconds\n"
    report += f"- Parallel Merge Sort Time: {parallel_time:.4f} seconds\n\n"
    
    if parallel_time < standard_time:
        improvement = ((standard_time - parallel_time) / standard_time) * 100
        speedup = standard_time / parallel_time
        report += f"Conclusion:\n"
        report += f"The parallel processing implementation outperformed the standard implementation.\n"
        report += f"It is {improvement:.2f}% faster with a {speedup:.2f}x speedup on {num_cpus} cores.\n"
        report += f"This speedup confirms that chunking the dataset and delegating the initial sort steps to multiple CPU cores can overcome Python's global interpreter lock (GIL) limitations using multiprocessing.\n"
    else:
        report += f"Conclusion:\nThe parallel implementation was slower. This is likely due to the overhead of inter-process communication (IPC) and setting up worker pools being greater than the speed gained from parallelism on this array size/infrastructure.\n"
        
    report_filename = "performance_report.txt"
    with open(report_filename, "w") as f:
        f.write(report)
        
    print(f"\nPerformance report saved to '{report_filename}'.")
