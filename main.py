import torch
import triton_ops

def test_histogram():
    print("--- Testing Histogram Kernel ---")
    N = 4096
    num_bins = 256
    
    x = torch.randint(0, num_bins, (N,), device='cuda', dtype=torch.int32)
    hist_triton = torch.zeros(num_bins, device='cuda', dtype=torch.int32)
    triton_ops.histogram(x, hist_triton, N, num_bins)
    hist_torch = torch.histc(x.float(), bins=num_bins, min=0, max=num_bins)
    
    if torch.allclose(hist_triton.float(), hist_torch):
        print("✅ Histogram Match: Success")
    else:
        print("❌ Histogram Mismatch")
        print(f"Triton: {hist_triton[:10]}")
        print(f"Torch:  {hist_torch[:10]}")

def test_vector_add():
    print("\n--- Testing Vector Addition ---")
    size = 1024
    x = torch.rand(size, device='cuda')
    y = torch.rand(size, device='cuda')
    output = torch.empty(size, device='cuda')
    try:
        triton_ops.vector_add(x, y, output, size)
        print("✅ Vector Add ran successfully")
    except Exception as e:
        print(f"⚠️ Could not run Vector Add (check arguments): {e}")

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Triton requires a GPU.")
    else:
        test_histogram()
        test_vector_add()