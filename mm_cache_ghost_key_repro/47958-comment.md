Independent corroboration of @AG0708's root cause — still reproducing on **vllm 0.23.0** (cachetools 7.1.4, Python 3.12) — plus a note that the same desync produces the `AssertionError: Expected a cached item for mm_hash=...` in #46354 / #33865 (same bug, non-eviction path), and one suggested addition to the PR.

### Where the order-only "ghost" entry actually originates

The line that lets a key live in the LRU **order** dict while absent from **data** is `LRUCache.touch()` (`vllm/utils/cache.py`):

```python
def touch(self, key):
    try:
        self._LRUCache__order.move_to_end(key)
    except KeyError:
        self._LRUCache__order[key] = None   # <-- creates an order-only "ghost" for an absent key
```

`MultiModalReceiverCache.get_and_update_features()` touches **every** incoming `mm_hash` in pass 1 before membership is checked in pass 2, so a hash that isn't in `data` becomes a ghost. In the normal path pass 2 backfills it, so it's reconciled. It only leaks when the item is never inserted — i.e. a P0→P1 desync ships `data=None` for a hash the receiver lacks (sleep/wake #42995, clear-frontend-only #47147), **or** the concurrent `clear_cache` race you identified. Then:

- **eviction livelock (#47958):** the ghost is oldest in `order`; `popitem()` selects it, `pop()` returns the default because it's not in `data`, nothing is freed, `currsize` never drops → one core spins forever.
- **assertion (#46354, #33865):** on the non-eviction path, `get_and_update_item` sees a `get()` miss with `mm_item is None` → `assert ... Expected a cached item`.

### Minimal, model-free repro (vllm 0.23.0)

```python
import threading, vllm
from vllm.utils.cache import LRUCache
print("vllm", vllm.__version__)

# (1) touch() on a missing key -> order/data desync ("ghost"), single-threaded
c = LRUCache(capacity=4); c["real"] = "R"; c.touch("ghost")
assert "ghost" not in c and "ghost" in c.order

# (2) ghost at head of order -> real eviction path hangs
c = LRUCache(capacity=2); c.touch("ghost"); c["a"]="A"; c["b"]="B"
done = threading.Event()
threading.Thread(target=lambda: (c.__setitem__("c","C"), done.set()), daemon=True).start()
done.wait(5)
assert not done.is_set(), "expected hang"        # c['c']='C' never returns

# (3) receiver two-pass logic -> 'Expected a cached item'
cache = LRUCache(capacity=8)
feats = [{"mm_hash": "h", "data": None}]          # P0 shipped data=None, P1 lacks it
for f in feats: cache.touch(f["mm_hash"])         # pass 1 (touch-all)
try:
    for f in feats:
        assert cache.get(f["mm_hash"]) is not None or f["data"] is not None, \
            f'Expected a cached item for mm_hash={f["mm_hash"]!r}'
except AssertionError as e:
    print("reproduced:", e)
```

`py-spy` on step (2) shows the thread pinned in `popitem (vllm/utils/cache.py)`, identical to the original dump.

### On the PR (#47966)

Both layers look right and fix the hang:

- the `MultiModalReceiverCache` lock removes the `clear_cache` race, and
- the self-healing `popitem()` is a good source-agnostic backstop.

One suggested addition: the two layers heal/serialize the *consequences*, but `touch()` still **manufactures** the order-only entry, and it does so **single-threaded** on the `data=None` desync path — which the lock doesn't cover. On that path a ghost is still created and later dropped by `popitem` while logging *"cache was mutated concurrently without a lock"*, which is misleading (no concurrency was involved). A one-line change at the origin removes the whole class:

```python
def touch(self, key):
    try:
        self._LRUCache__order.move_to_end(key)
    except KeyError:
        pass   # do not create an order-only entry for an absent key
```

I verified on 0.23.0 that this prevents ghost creation, leaves eviction behavior byte-identical (LRU order + the "touch-before-insert" batch protection unchanged, cap 2 and 3), and — combined with your `popitem` heal — turns the "desync detected" warning into a true concurrency signal. Happy to send this as a follow-up commit against your branch if useful.
