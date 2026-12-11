import json
import sys
import time
from pathlib import Path
import torch

V2_ROOT = Path(__file__).resolve().parent.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from orbn_v2 import ModernGPT_LM, ORBNv2_LM


def bench(model, lengths, *, ce_chunk_size=1024, repeats=3):
    model.train()
    out = {}
    for n in lengths:
        n_rep = 2 if n >= 65536 else repeats
        try:
            ids = torch.randint(0, 50257, (1, n), device='cuda:0')
            mask = torch.ones((1, n), dtype=torch.bool, device='cuda:0')
            seq = torch.zeros((1, n), dtype=torch.long, device='cuda:0')
            times = []
            peak = 0.0
            for r in range(n_rep + 1):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                loss, _ = model.chunked_nll(ids, mask, seq, mixed=True, ce_chunk_size=ce_chunk_size)
                loss.backward()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                pk = torch.cuda.max_memory_allocated() / 1e9
                model.zero_grad(set_to_none=True)
                if r > 0:
                    times.append(dt)
                    peak = max(peak, pk)
            ms = sum(times) / len(times)
            out[str(n)] = dict(step_ms=ms, tokens_per_sec=n / (ms / 1000.0), peak_vram_gb=peak)
        except Exception as exc:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            out[str(n)] = dict(error=str(exc))
    return out


lengths = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)

v2_unfused = ORBNv2_LM(vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024, checkpoint_blocks=True).to('cuda:0')
for b in v2_unfused.blocks:
    b.mixer.use_fused = False

v2_fused_nockpt = ORBNv2_LM(vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024, checkpoint_blocks=False).to('cuda:0')
v2_fused_ckpt = ORBNv2_LM(vocab_size=50257, n_layers=4, d_model=384, n_charts=8, d_ff=1024, checkpoint_blocks=True).to('cuda:0')
gpt = ModernGPT_LM(vocab_size=50257, n_layers=4, d_model=384, n_heads=6, d_ff=1024, checkpoint_blocks=True).to('cuda:0')

r_unf = bench(v2_unfused, lengths[:8])
r_fus = bench(v2_fused_nockpt, lengths[:8])
r_fck = bench(v2_fused_ckpt, lengths)
r_gpt = bench(gpt, lengths)

print('SeqLen | v2 unfused (ms / GB) | v2 FUSED no-ckpt (ms / tok/s / GB)  | v2 FUSED ckpt (ms / tok/s / GB)   | ModernGPT ckpt (ms / tok/s / GB) | Best v2 vs GPT', flush=True)
print('-' * 156, flush=True)
for n in lengths:
    k = str(n)
    def fs(d):
        if d is None or 'error' in d:
            return 'N/A'
        return f'{d["step_ms"]:6.1f} ms / {d["peak_vram_gb"]:.2f} GB'
    def ff(d):
        if d is None or 'error' in d:
            return 'N/A'
        return f'{d["step_ms"]:6.1f} ms / {d["tokens_per_sec"]:7.0f} / {d["peak_vram_gb"]:.2f} GB'
    u = r_unf.get(k)
    f = r_fus.get(k)
    fc = r_fck.get(k)
    g = r_gpt.get(k)
    best_v2 = min([x['step_ms'] for x in (f, fc) if x and 'step_ms' in x], default=float('nan'))
    ratio = best_v2 / g['step_ms'] if (g and 'step_ms' in g) else float('nan')
    print(f'{n:6d} | {fs(u):20s} | {ff(f):35s} | {ff(fc):33s} | {ff(g):32s} | {ratio:5.2f}x', flush=True)

out_path = V2_ROOT / 'output/fused_scaling_curve.json'
out_path.write_text(json.dumps(dict(lengths=list(lengths), v2_unfused=r_unf, v2_fused_nockpt=r_fus, v2_fused_ckpt=r_fck, modern_gpt_ckpt=r_gpt), indent=2), encoding='utf-8')
print(f'\nSaved -> {out_path}', flush=True)
