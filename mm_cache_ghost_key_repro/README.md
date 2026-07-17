# Multimodal cache "ghost key" — reproduction & fix analysis

Root-cause reproduction and fix analysis for the vLLM multimodal processor-cache
desync that surfaces as two upstream bugs:

- **#47958** — EngineCore `process_input_sockets` thread hangs indefinitely in
  mm-cache eviction (`popitem`), one core pinned, requests silently stuck.
- **#46354 / #33865** — `AssertionError: Expected a cached item for mm_hash=...`.

Both share one root cause: `LRUCache.touch()` (`vllm/utils/cache.py`) inserts a
key into the LRU **order** dict but not the **data** dict when the key is absent,
creating an order-only "ghost". A ghost at the head of the order dict makes
`popitem()` re-select it forever (`pop()` returns the default without freeing
anything, `currsize` never drops) → infinite eviction loop.

Verified on **vllm==0.23.0** (cachetools 7.1.4, Python 3.12, H200).

## Files

| file | what |
|---|---|
| `repro_ghost_key.py` | 3-part repro: ghost creation, eviction livelock (manual popitem), assertion |
| `repro_hang.py` | triggers the real `__setitem__` eviction hang with a 5s watchdog |
| `validate_fix.py` | validates the proposed fix (ghost prevented, hang healed, LRU semantics + batch intent preserved) |
| `validate_d.py` | proves base vs fixed eviction is byte-identical (no regression) + shows the transient single-thread ghost |
| `repro-output.txt` | captured outputs + exact code refs |
| `fix-analysis.md` | evaluation of draft PR #47966 + the proposed minimal `touch()` fix |
| `47958-comment.md` | write-up posted to #47958 |

## Proposed minimal origin fix (`vllm/utils/cache.py`, `LRUCache.touch`)

```python
def touch(self, key):
    try:
        self._LRUCache__order.move_to_end(key)
    except KeyError:
        pass   # do not create an order-only entry for an absent key
```

Complements PR #47966 (receiver-cache lock + self-healing `popitem`) by removing
the ghost at its source, including the single-threaded P0→P1 desync path the lock
does not cover.

## Run

```bash
python mm_cache_ghost_key_repro/repro_ghost_key.py
python mm_cache_ghost_key_repro/validate_fix.py
```
