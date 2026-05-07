#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fused Matmul-Cosine 综合诊断与 Benchmark (支持部分梯度回传)
"""

import torch
import torch.nn.functional as F
import triton
import time
import csv
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict, field

from src.kernel.fuse_matmul_cosine import fused_matmul_cosine as fms

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

@torch.compile(disable=False)
def fused_matmul_cosine(s_mid,t_mi,proj):
    return fms(
        s_mid=s_mid,
        t_mi=t_mi,
        proj=proj,
        save_m=True
    )
# =============================================================================
# 参考实现
# =============================================================================
def ref_matmul_cosine_eager(s_mid, t_mi, proj):
    M = torch.matmul(s_mid, proj)
    return F.cosine_similarity(M, t_mi, dim=-1)

_ref_matmul_cosine_compiled = torch.compile(ref_matmul_cosine_eager, mode="default")
def ref_matmul_cosine_compiled(s_mid, t_mi, proj):
    return _ref_matmul_cosine_compiled(s_mid, t_mi, proj)


# =============================================================================
# 工具函数
# =============================================================================
def reset_grads(*tensors):
    for t in tensors:
        if t.grad is not None:
            t.grad.detach_()
            t.grad.zero_()

def sync():
    torch.cuda.synchronize()


def parse_grad_scenario(scenario: str):
    """
    "s,p" -> (True, False, True)
    "t,p" -> (False, True, True)
    "all" -> (True, True, True)
    """
    if scenario == "all":
        return True, True, True
    parts = [p.strip() for p in scenario.split(",")]
    return "s" in parts, "t" in parts, "p" in parts


def measure_peak_memory(fn, args: Tuple, backward: bool = True, 
                        grad_scenario: str = "all", n_iter: int = 5) -> float:
    torch.cuda.empty_cache()
    sync()
    
    # 预热
    for _ in range(2):
        if backward:
            reset_grads(*args)
        out = fn(*args)
        if backward:
            out.sum().backward()
    sync()
    
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_iter):
        if backward:
            reset_grads(*args)
        out = fn(*args)
        if backward:
            out.sum().backward()
    sync()
    
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def measure_latency(fn, args: Tuple, backward: bool = True,
                    grad_scenario: str = "all", n_iter: int = 100) -> float:
    # 充分预热
    for _ in range(20):
        if backward:
            reset_grads(*args)
        out = fn(*args)
        if backward:
            out.sum().backward()
    sync()
    
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    start.record()
    for _ in range(n_iter):
        if backward:
            reset_grads(*args)
        out = fn(*args)
        if backward:
            out.sum().backward()
    end.record()
    sync()
    
    return start.elapsed_time(end) / n_iter


def compute_diff(a, b):
    diff = (a - b).abs()
    return diff.max().item(), diff.mean().item()


# =============================================================================
# 核心诊断类
# =============================================================================
@dataclass
class BenchResult:
    name: str
    N: int
    Ds: int
    Dt: int
    dtype: str
    grad_scenario: str          # "all", "s,p", "t,p" 等
    max_diff: float = 0.0
    mean_diff: float = 0.0
    passed: bool = False
    latency_ms: float = 0.0
    peak_mem_mb: float = 0.0
    speedup_vs_eager: float = 0.0
    speedup_vs_compiled: float = 0.0
    mem_save_vs_eager: float = 0.0


class FusedMatmulCosineDiagnostics:
    def __init__(self, device="cuda"):
        self.device = device
        self.results: List[BenchResult] = []
    
    def _create_inputs(self, N, Ds, Dt, dtype, seed=42, 
                       grad_s=True, grad_t=True, grad_p=True):
        torch.manual_seed(seed)
        s = torch.randn((N, Ds), device=self.device, dtype=dtype, requires_grad=grad_s)
        t = torch.randn((N, Dt), device=self.device, dtype=dtype, requires_grad=grad_t)
        p = torch.randn((Ds, Dt), device=self.device, dtype=dtype, requires_grad=grad_p)
        return s, t, p
    
    # -------------------------------------------------------------------------
    # 正确性验证（全梯度 + 部分梯度）
    # -------------------------------------------------------------------------
    def run_correctness(self, N, Ds, Dt, dtype, grad_scenario="all"):
        gs, gt, gp = parse_grad_scenario(grad_scenario)
        s, t, p = self._create_inputs(N, Ds, Dt, dtype, grad_s=gs, grad_t=gt, grad_p=gp)
        
        # Triton 路径
        out_tri = fused_matmul_cosine(s, t, p)
        out_tri.sum().backward()
        grad_s_tri = s.grad.clone() if gs else None
        grad_t_tri = t.grad.clone() if gt else None
        grad_p_tri = p.grad.clone() if gp else None
        
        reset_grads(s, t, p)
        
        # Eager 路径
        out_ref = ref_matmul_cosine_eager(s, t, p)
        out_ref.sum().backward()
        grad_s_ref = s.grad if gs else None
        grad_t_ref = t.grad if gt else None
        grad_p_ref = p.grad if gp else None
        
        # 对比
        max_diff = 0.0
        mean_diff = 0.0
        
        def cmp(a, b, label):
            nonlocal max_diff, mean_diff
            if a is not None and b is not None:
                mx, mn = compute_diff(a, b)
                max_diff = max(max_diff, mx)
                mean_diff = max(mean_diff, mn)
        
        cmp(out_tri, out_ref, "out")
        cmp(grad_s_tri, grad_s_ref, "grad_s")
        cmp(grad_t_tri, grad_t_ref, "grad_t")
        cmp(grad_p_tri, grad_p_ref, "grad_p")
        
        threshold = 1e-3 if dtype != torch.float32 else 1e-4
        passed = max_diff < threshold
        
        return BenchResult(
            name="triton_fused", N=N, Ds=Ds, Dt=Dt,
            dtype=str(dtype).split('.')[-1], grad_scenario=grad_scenario,
            max_diff=max_diff, mean_diff=mean_diff, passed=passed
        )
    
    # -------------------------------------------------------------------------
    # 性能测量（支持部分梯度）
    # -------------------------------------------------------------------------
    def run_performance(self, N, Ds, Dt, dtype, grad_scenario="all"):
        gs, gt, gp = parse_grad_scenario(grad_scenario)
        
        # 为每种后端独立创建输入，避免交叉污染
        def make_inputs():
            return self._create_inputs(N, Ds, Dt, dtype, grad_s=gs, grad_t=gt, grad_p=gp)
        
        s_tri, t_tri, p_tri = make_inputs()
        s_eag, t_eag, p_eag = make_inputs()
        s_cmp, t_cmp, p_cmp = make_inputs()
        
        # --- Triton ---
        res_tri = BenchResult(name="triton_fused", N=N, Ds=Ds, Dt=Dt,
                              dtype=str(dtype).split('.')[-1], grad_scenario=grad_scenario)
        res_tri.latency_ms = measure_latency(
            lambda s,t,p: fused_matmul_cosine(s,t,p), (s_tri, t_tri, p_tri),
            backward=True, grad_scenario=grad_scenario
        )
        res_tri.peak_mem_mb = measure_peak_memory(
            lambda s,t,p: fused_matmul_cosine(s,t,p), (s_tri, t_tri, p_tri),
            backward=True, grad_scenario=grad_scenario
        )
        
        # --- Eager ---
        res_eag = BenchResult(name="eager", N=N, Ds=Ds, Dt=Dt,
                              dtype=str(dtype).split('.')[-1], grad_scenario=grad_scenario)
        res_eag.latency_ms = measure_latency(ref_matmul_cosine_eager, (s_eag, t_eag, p_eag),
                                             backward=True, grad_scenario=grad_scenario)
        res_eag.peak_mem_mb = measure_peak_memory(ref_matmul_cosine_eager, (s_eag, t_eag, p_eag),
                                                  backward=True, grad_scenario=grad_scenario)
        
        # --- Compiled ---
        res_cmp = BenchResult(name="torch_compile", N=N, Ds=Ds, Dt=Dt,
                              dtype=str(dtype).split('.')[-1], grad_scenario=grad_scenario)
        res_cmp.latency_ms = measure_latency(ref_matmul_cosine_compiled, (s_cmp, t_cmp, p_cmp),
                                             backward=True, grad_scenario=grad_scenario)
        res_cmp.peak_mem_mb = measure_peak_memory(ref_matmul_cosine_compiled, (s_cmp, t_cmp, p_cmp),
                                                  backward=True, grad_scenario=grad_scenario)
        
        # 相对指标
        res_tri.speedup_vs_eager = res_eag.latency_ms / res_tri.latency_ms
        res_tri.speedup_vs_compiled = res_cmp.latency_ms / res_tri.latency_ms
        res_tri.mem_save_vs_eager = (res_eag.peak_mem_mb - res_tri.peak_mem_mb) / res_eag.peak_mem_mb * 100
        
        return res_tri, res_eag, res_cmp
    
    # -------------------------------------------------------------------------
    # 完整测试套
    # -------------------------------------------------------------------------
    def run_suite(self, shapes, dtypes, grad_scenarios=["all", "s,p", "t,p", "s,t"]):
        # ---------- 阶段 1：全梯度正确性 ----------
        print("\n" + "="*80)
        print("阶段 1/4: 数值正确性验证 (全梯度)")
        print("="*80)
        for dtype in dtypes:
            for N, Ds, Dt in shapes:
                res = self.run_correctness(N, Ds, Dt, dtype, "all")
                status = "✅ PASS" if res.passed else "❌ FAIL"
                print(f"  [{status}] N={N:4d} Ds={Ds:3d} Dt={Dt:3d} | "
                      f"dtype={res.dtype:7s} | max_diff={res.max_diff:.2e}")
                self.results.append(res)
        
        # ---------- 阶段 2：部分梯度正确性 ----------
        print("\n" + "="*80)
        print("阶段 2/4: 数值正确性验证 (部分梯度回传)")
        print("="*80)
        for dtype in dtypes:
            for N, Ds, Dt in shapes:
                for scen in grad_scenarios:
                    if scen == "all":
                        continue
                    res = self.run_correctness(N, Ds, Dt, dtype, scen)
                    status = "✅ PASS" if res.passed else "❌ FAIL"
                    print(f"  [{status}] scenario={scen:5s} | N={N:4d} | "
                          f"dtype={res.dtype:7s} | max_diff={res.max_diff:.2e}")
                    self.results.append(res)
        
        # ---------- 阶段 3：性能 Benchmark ----------
        print("\n" + "="*80)
        print("阶段 3/4: 性能与内存 Benchmark (含部分梯度场景)")
        print("="*80)
        
        perf_results = []
        for dtype in dtypes:
            for N, Ds, Dt in shapes:
                for scen in grad_scenarios:
                    print(f"\n  [{scen:5s}] N={N}, Ds={Ds}, Dt={Dt}, dtype={str(dtype).split('.')[-1]} ...")
                    r_tri, r_eag, r_cmp = self.run_performance(N, Ds, Dt, dtype, grad_scenario=scen)
                    perf_results.extend([r_tri, r_eag, r_cmp])
                    
                    print(f"    {'Backend':<15} {'Latency(ms)':>12} {'PeakMem(MB)':>12} "
                          f"{'vs-Eager':>10} {'vs-Compile':>10} {'MemSave%':>10}")
                    for r in [r_eag, r_cmp, r_tri]:
                        tag = "★" if r.name == "triton_fused" else " "
                        print(f"  {tag} {r.name:<15} {r.latency_ms:>12.3f} {r.peak_mem_mb:>12.1f} "
                              f"{r.speedup_vs_eager:>10.2f}x {r.speedup_vs_compiled:>10.2f}x "
                              f"{r.mem_save_vs_eager:>9.1f}%")
        
        self.results.extend(perf_results)
        self._print_summary(perf_results, grad_scenarios)
    
    def _print_summary(self, perf_results: List[BenchResult], grad_scenarios: List[str]):
        print("\n" + "="*80)
        print("阶段 4/4: 汇总报表 (按梯度场景分组)")
        print("="*80)
        
        for scen in grad_scenarios:
            print(f"\n--- 梯度场景: {scen} ---")
            subset = [r for r in perf_results if r.grad_scenario == scen and r.name == "triton_fused"]
            if not subset:
                continue
            
            print(f"{'Shape (N,Ds,Dt)':<20} {'dtype':<7} {'Latency(ms)':>12} "
                  f"{'vs-Eager':>10} {'vs-Compile':>12} {'MemSave%':>10}")
            print("-" * 75)
            
            for r in subset:
                shape_str = f"({r.N},{r.Ds},{r.Dt})"
                print(f"{shape_str:<20} {r.dtype:<7} {r.latency_ms:>12.3f} "
                      f"{r.speedup_vs_eager:>10.2f}x {r.speedup_vs_compiled:>12.2f}x "
                      f"{r.mem_save_vs_eager:>9.1f}%")
            
            avg_e = sum(r.speedup_vs_eager for r in subset) / len(subset)
            avg_c = sum(r.speedup_vs_compiled for r in subset) / len(subset)
            avg_m = sum(r.mem_save_vs_eager for r in subset) / len(subset)
            print(f"  📊 平均: vs Eager {avg_e:.2f}x | vs Compile {avg_c:.2f}x | MemSave {avg_m:.1f}%")


# =============================================================================
# 主入口
# =============================================================================
if __name__ == "__main__":
    SHAPES = [
        (8192, 1024, 3072),
        (4096, 512, 1024),
        (8192, 768, 2048),
        (2048, 128, 256),
    ]
    DTYPES = [torch.float32, torch.float16]
    
    # 常用场景：s,p（只更新 S 和 Proj）；t,p（只更新 T 和 Proj）；s,t（无 Proj 梯度）
    GRAD_SCENARIOS = ["all", "s,p", "t,p", "s,t"]
    
    diag = FusedMatmulCosineDiagnostics()
    diag.run_suite(SHAPES, DTYPES, GRAD_SCENARIOS)
