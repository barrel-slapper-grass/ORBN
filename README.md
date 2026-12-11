# ORBN
A transformer-less sequence architecture primitive using a 4D spatial-temporal octree. Achieves  O(logN) complexity for 1M+ token contexts with ultra-low VRAM overhead and flat latency via CUDA Graphs. Outperforms FlashAttention 2 in long-range scaling and decoding efficiency.
