"""Stream & tokenize genuine 256K+-token single books from PG-19 (GPT-2 BPE via tiktoken).

Produces:
  data/pg19_256k/
    train.npy         (uint16, ~120M tokens, every book >= 262,144 tokens)
    train_bounds.npy  (int64, exact book boundaries [0, b1, b2, ...])
    valid.npy         (uint16, held-out validation+test books >= 262,144 tokens)
    valid_bounds.npy  (int64, exact book boundaries)
    meta.json         (dataset stats)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import tiktoken
from datasets import load_dataset


V2_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = V2_ROOT.parent / 'data' / 'pg19_256k'


def _open_pg19_split(split: str):
    for repo in ('emozilla/pg19', 'deepmind/pg19'):
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            return ds, repo
        except Exception as e:
            print(f'  [info] could not load {repo} ({split}): {e}', flush=True)
    raise RuntimeError(f'Could not stream PG-19 split={split} from HuggingFace')


def _collect_books(
    splits: tuple[str, ...],
    enc,
    *,
    min_book_tokens: int,
    target_tokens: int,
    min_books: int,
    max_scan: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    chunks: list[np.ndarray] = []
    bounds = [0]
    book_meta: list[dict] = []
    total_tok = 0
    scanned = 0
    t0 = time.perf_counter()

    for split in splits:
        ds, repo = _open_pg19_split(split)
        print(f'[{label}] Streaming {repo} split={split} (min_book_tokens={min_book_tokens:,}, target={target_tokens/1e6:.1f}M)...', flush=True)
        for row in ds:
            scanned += 1
            text = row.get('text', '')
            # Fast char pre-filter (~3.5-4.5 chars/token -> skip clearly short books before BPE)
            if len(text) < int(min_book_tokens * 2.5):
                if scanned >= max_scan:
                    break
                continue
            toks = enc.encode(text, disallowed_special=())
            n = len(toks)
            if n >= min_book_tokens:
                arr = np.asarray(toks, dtype=np.uint16)
                chunks.append(arr)
                total_tok += n
                bounds.append(total_tok)
                book_meta.append(dict(
                    split=split,
                    title=str(row.get('short_book_title', ''))[:80],
                    tokens=n,
                ))
                if len(book_meta) % 25 == 0 or total_tok >= target_tokens:
                    print(
                        f'  [{label}] kept {len(book_meta):3d} books / scanned {scanned:5d} | '
                        f'{total_tok/1e6:6.2f}M tok | t={time.perf_counter()-t0:.1f}s',
                        flush=True,
                    )
                if total_tok >= target_tokens and len(book_meta) >= min_books:
                    break
            if scanned >= max_scan:
                break
        if total_tok >= target_tokens and len(book_meta) >= min_books:
            break

    if not chunks:
        raise RuntimeError(f'[{label}] No books found with >= {min_book_tokens} tokens!')
    tokens = np.concatenate(chunks, axis=0)
    return tokens, np.asarray(bounds, dtype=np.int64), book_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default=str(DATA_DIR))
    parser.add_argument('--min-book-tokens', type=int, default=262144)
    parser.add_argument('--train-tokens', type=int, default=120_000_000)
    parser.add_argument('--valid-books', type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding('gpt2')

    # 1. Held-out validation books strictly from PG-19 validation + test splits
    val_toks, val_bounds, val_meta = _collect_books(
        ('validation', 'test'),
        enc,
        min_book_tokens=args.min_book_tokens,
        target_tokens=args.valid_books * args.min_book_tokens,
        min_books=args.valid_books,
        max_scan=500,
        label='VALID',
    )
    np.save(out_dir / 'valid.npy', val_toks)
    np.save(out_dir / 'valid_bounds.npy', val_bounds)

    # 2. Training books strictly from PG-19 train split
    tr_toks, tr_bounds, tr_meta = _collect_books(
        ('train',),
        enc,
        min_book_tokens=args.min_book_tokens,
        target_tokens=args.train_tokens,
        min_books=50,
        max_scan=28000,
        label='TRAIN',
    )
    np.save(out_dir / 'train.npy', tr_toks)
    np.save(out_dir / 'train_bounds.npy', tr_bounds)

    tr_lens = np.diff(tr_bounds)
    va_lens = np.diff(val_bounds)
    meta = dict(
        tokenizer='gpt2 (tiktoken)',
        vocab_size=50257,
        min_book_tokens=args.min_book_tokens,
        train=dict(
            tokens=int(len(tr_toks)),
            books=int(len(tr_lens)),
            min_len=int(tr_lens.min()),
            median_len=int(np.median(tr_lens)),
            max_len=int(tr_lens.max()),
        ),
        valid=dict(
            tokens=int(len(val_toks)),
            books=int(len(va_lens)),
            min_len=int(va_lens.min()),
            median_len=int(np.median(va_lens)),
            max_len=int(va_lens.max()),
            sample_titles=[m['title'] for m in val_meta[:10]],
        ),
    )
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'\nSaved PG-19 256K+ dataset -> {out_dir}\n{json.dumps(meta, indent=2)}', flush=True)


if __name__ == '__main__':
    main()
