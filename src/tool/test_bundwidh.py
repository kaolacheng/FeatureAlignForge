import torch
import numpy as np
import gc

def test_pcie_performance(
    gpu_device: str = "cuda:0",
    num_tests: int = 50,
    dtype: torch.dtype = torch.uint8
):
    """
    完整 PCIe 性能测试：带宽 + 延迟
    """
    dtype_size = torch.tensor([], dtype=dtype).element_size()
    
    print("=" * 60)
    print("PCIe PERFORMANCE TEST")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Data type: {dtype} ({dtype_size} bytes/element)")
    print("=" * 60)
    
    
    # PART 1: 延迟测试（小数据块）
    
    print("\n" + "=" * 60)
    print("LATENCY TEST (Small Transfers)")
    print("=" * 60)
    
    # 小数据块大小：4B, 64B, 256B, 1KB, 4KB
    latency_sizes = [4, 64, 256, 1024, 4096]
    
    print("\n[Host -> Device Latency]")
    print("-" * 60)
    print(f"{'Size':>10} | {'Avg (μs)':>10} | {'Min (μs)':>10} | {'Max (μs)':>10}")
    print("-" * 60)
    
    h2d_latencies = {}
    
    for size_bytes in latency_sizes:
        num_elements = size_bytes // dtype_size
        if num_elements == 0:
            num_elements = 1
        
        actual_bytes = num_elements * dtype_size
        
        src = torch.empty(num_elements, dtype=dtype, device="cpu").pin_memory()
        dst = torch.empty(num_elements, dtype=dtype, device=gpu_device)
        
        torch.cuda.synchronize()
        
        # 预热
        for _ in range(10):
            dst.copy_(src)
        torch.cuda.synchronize()
        
        # 测试
        latencies = []
        for _ in range(num_tests):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            start.record()
            dst.copy_(src)
            end.record()
            torch.cuda.synchronize()
            
            latencies.append(start.elapsed_time(end) * 1000)  # ms -> μs
        
        latencies = sorted(latencies)[5:-5]  # 去掉首尾各5个
        avg_lat = np.mean(latencies)
        min_lat = np.min(latencies)
        max_lat = np.max(latencies)
        
        h2d_latencies[actual_bytes] = avg_lat
        
        print(f"{actual_bytes:>10} B | {avg_lat:>10.2f} | {min_lat:>10.2f} | {max_lat:>10.2f}")
        
        del src, dst
        gc.collect()
        torch.cuda.empty_cache()
    
    print("\n[Device -> Host Latency]")
    print("-" * 60)
    print(f"{'Size':>10} | {'Avg (μs)':>10} | {'Min (μs)':>10} | {'Max (μs)':>10}")
    print("-" * 60)
    
    d2h_latencies = {}
    
    for size_bytes in latency_sizes:
        num_elements = size_bytes // dtype_size
        if num_elements == 0:
            num_elements = 1
        
        actual_bytes = num_elements * dtype_size
        
        src = torch.empty(num_elements, dtype=dtype, device=gpu_device)
        dst = torch.empty(num_elements, dtype=dtype, device="cpu").pin_memory()
        
        torch.cuda.synchronize()
        
        # 预热
        for _ in range(10):
            dst.copy_(src)
        torch.cuda.synchronize()
        
        # 测试
        latencies = []
        for _ in range(num_tests):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            start.record()
            dst.copy_(src)
            end.record()
            torch.cuda.synchronize()
            
            latencies.append(start.elapsed_time(end) * 1000)
        
        latencies = sorted(latencies)[5:-5]
        avg_lat = np.mean(latencies)
        min_lat = np.min(latencies)
        max_lat = np.max(latencies)
        
        d2h_latencies[actual_bytes] = avg_lat
        
        print(f"{actual_bytes:>10} B | {avg_lat:>10.2f} | {min_lat:>10.2f} | {max_lat:>10.2f}")
        
        del src, dst
        gc.collect()
        torch.cuda.empty_cache()
    
    
    # PART 2: 带宽测试（大数据块）
    
    print("\n" + "=" * 60)
    print("BANDWIDTH TEST (Large Transfers)")
    print("=" * 60)
    
    bandwidth_sizes = [2**i * 1024 * 1024 for i in range(0, 11)]  # 1MB - 1024MB
    
    print("\n[Host -> Device Bandwidth]")
    print("-" * 60)
    
    h2d_bandwidths = []
    
    for num_elements in bandwidth_sizes:
        actual_bytes = num_elements * dtype_size
        size_mb = actual_bytes / 1024**2
        size_gb = actual_bytes / 1024**3
        
        src = torch.empty(num_elements, dtype=dtype, device="cpu").pin_memory()
        dst = torch.empty(num_elements, dtype=dtype, device=gpu_device)
        
        torch.cuda.synchronize()
        
        # 预热
        dst.copy_(src)
        torch.cuda.synchronize()
        
        # 测试
        bandwidth_list = []
        for _ in range(20):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            start.record()
            dst.copy_(src)
            end.record()
            torch.cuda.synchronize()
            
            elapsed_ms = start.elapsed_time(end)
            bandwidth_list.append(size_gb / (elapsed_ms / 1000))
        
        bandwidth_list = sorted(bandwidth_list)[2:-2]
        avg_bw = np.mean(bandwidth_list)
        h2d_bandwidths.append(avg_bw)
        
        print(f"Size: {size_mb:6.1f} MB | Bandwidth: {avg_bw:6.2f} GB/s")
        
        del src, dst
        gc.collect()
        torch.cuda.empty_cache()
    
    print("\n[Device -> Host Bandwidth]")
    print("-" * 60)
    
    d2h_bandwidths = []
    
    for num_elements in bandwidth_sizes:
        actual_bytes = num_elements * dtype_size
        size_mb = actual_bytes / 1024**2
        size_gb = actual_bytes / 1024**3
        
        src = torch.empty(num_elements, dtype=dtype, device=gpu_device)
        dst = torch.empty(num_elements, dtype=dtype, device="cpu").pin_memory()
        
        torch.cuda.synchronize()
        
        # 预热
        dst.copy_(src)
        torch.cuda.synchronize()
        
        # 测试
        bandwidth_list = []
        for _ in range(20):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            start.record()
            dst.copy_(src)
            end.record()
            torch.cuda.synchronize()
            
            elapsed_ms = start.elapsed_time(end)
            bandwidth_list.append(size_gb / (elapsed_ms / 1000))
        
        bandwidth_list = sorted(bandwidth_list)[2:-2]
        avg_bw = np.mean(bandwidth_list)
        d2h_bandwidths.append(avg_bw)
        
        print(f"Size: {size_mb:6.1f} MB | Bandwidth: {avg_bw:6.2f} GB/s")
        
        del src, dst
        gc.collect()
        torch.cuda.empty_cache()
    
    
    # SUMMARY
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    # 延迟总结
    print("\n[Latency]")
    print(f"  H2D (4B):   {h2d_latencies.get(4, 0):.2f} μs")
    print(f"  D2H (4B):   {d2h_latencies.get(4, 0):.2f} μs")
    print(f"  H2D (4KB):  {h2d_latencies.get(4096, 0):.2f} μs")
    print(f"  D2H (4KB):  {d2h_latencies.get(4096, 0):.2f} μs")
    
    # 带宽总结
    print("\n[Bandwidth]")
    print(f"  H2D Peak:   {np.max(h2d_bandwidths):.2f} GB/s")
    print(f"  D2H Peak:   {np.max(d2h_bandwidths):.2f} GB/s")
    print(f"  H2D Avg:    {np.mean(h2d_bandwidths):.2f} GB/s")
    print(f"  D2H Avg:    {np.mean(d2h_bandwidths):.2f} GB/s")
    
    # PCIe 参考值
    print("\n[PCIe 4.0 x8 Reference]")
    print(f"  Theoretical:  16.0 GB/s")
    print(f"  Expected:     12-14 GB/s")
    print(f"  Your H2D:     {np.max(h2d_bandwidths):.2f} GB/s ({np.max(h2d_bandwidths)/16*100:.0f}%)")
    print(f"  Your D2H:     {np.max(d2h_bandwidths):.2f} GB/s ({np.max(d2h_bandwidths)/16*100:.0f}%)")
    
    return {
        "latency_h2d": h2d_latencies,
        "latency_d2h": d2h_latencies,
        "bandwidth_h2d": h2d_bandwidths,
        "bandwidth_d2h": d2h_bandwidths
    }


if __name__ == "__main__":
    test_pcie_performance()
