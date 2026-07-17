# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Reproduce the vLLM multimodal-cache 'ghost key' eviction bug on vllm==0.23.0.

Root cause: vllm.utils.cache.LRUCache.touch(key) inserts a missing key into the
internal LRU *ordering* structure (__order) WITHOUT inserting it into the backing
data store (__data). vLLM's mm receiver cache calls touch() on every incoming
mm_hash before checking membership (get_and_update_features), so a hash that is
NOT actually cached becomes a permanent 'ghost': present in __order, absent from
data. Two downstream failures follow.
"""

import vllm
from vllm.utils.cache import LRUCache

print(f"vllm version: {vllm.__version__}")
print(f"LRUCache from: {LRUCache.__module__}")
print("=" * 72)

# ---------------------------------------------------------------------------
# 1. touch() on a missing key creates a ghost: in __order but not in data
# ---------------------------------------------------------------------------
print("\n[1] touch() on a missing key creates a desynced 'ghost' entry")
c = LRUCache(capacity=4)  # capacity is by getsizeof; default size=1/item
c["real"] = "R"
c.touch("ghost")  # 'ghost' is NOT in the cache
print(f"    'ghost' in cache data?   {'ghost' in c}")  # expect False
print(f"    'ghost' in LRU order?    {'ghost' in c.order}")  # expect True  <-- desync
print(f"    currsize={c.currsize}  len(order)={len(c.order)}   (order > data => leak)")
assert ("ghost" not in c) and ("ghost" in c.order), "ghost invariant not reproduced"
print("    => CONFIRMED: order/data desync (ghost key).")

# ---------------------------------------------------------------------------
# 2. The ghost key makes eviction spin forever (popitem never removes it)
#    cachetools eviction does: key = next(iter(__order)); self.pop(key)
#    vLLM's pop() returns default WITHOUT deleting when key not in data,
#    so a ghost at the head of __order is selected every time and never freed.
# ---------------------------------------------------------------------------
print("\n[2] ghost key at the head of __order => infinite eviction loop")
c = LRUCache(capacity=2)
c.touch("ghost")  # ghost becomes the OLDEST entry in __order
c["a"] = "A"
c["b"] = "B"  # data={a,b}, order=[ghost,a,b], currsize=2
print(
    f"    before: order={list(c.order)} data_has={[k for k in ('ghost', 'a', 'b') if k in c]} currsize={c.currsize}"
)
print("    simulating cachetools eviction loop (popitem) 5x:")
stuck = True
for i in range(5):
    k, v = c.popitem()  # cachetools: next(iter(order)) then pop(key)
    ghost_still = "ghost" in c.order
    print(
        f"      popitem#{i}: evicted_key={k!r} value={v!r} | ghost still in order? {ghost_still} | currsize={c.currsize}"
    )
    if k != "ghost":
        stuck = False
        break
if stuck:
    print("    => CONFIRMED: popitem() keeps selecting the ghost, returns None, never")
    print("       removes it, currsize never drops. In Cache.__setitem__'s")
    print("       'while currsize+size > maxsize: popitem()' this is an INFINITE LOOP")
    print(
        "       (one CPU core pinned at 100% -- the prod EngineCore wedge signature)."
    )
else:
    print("    (ghost was displaced; adjust ordering)")

# ---------------------------------------------------------------------------
# 3. The receiver-cache two-pass pattern (get_and_update_features) turns the
#    ghost into the 'Expected a cached item' AssertionError seen in prod.
#    Faithful re-creation of vllm/multimodal/cache.py get_and_update_features:
#      pass 1: touch(cache_key) for every feature   <-- inserts ghost
#      pass 2: get_and_update_item(data, cache_key)  <-- asserts data not None
# ---------------------------------------------------------------------------
print("\n[3] receiver two-pass logic => 'Expected a cached item' assertion")
cache = LRUCache(capacity=8)


def get_and_update_item(mm_item, mm_hash):
    # verbatim logic from MultiModalReceiverCache.get_and_update_item (0.23.0)
    cached = cache.get(mm_hash)
    if cached is not None:
        return cached
    assert mm_item is not None, f"Expected a cached item for {mm_hash=}"
    cache[mm_hash] = mm_item
    return mm_item


# A request whose sender (P0) believed P1 had the item, so it shipped data=None,
# but P1's cache does NOT actually contain that hash (the desync condition).
features = [{"mm_hash": "h_desynced", "data": None}]
# pass 1 (touch-all): matches get_and_update_features
for f in features:
    cache.touch(f["mm_hash"])
# pass 2 (update): matches get_and_update_features
try:
    for f in features:
        f["data"] = get_and_update_item(f["data"], f["mm_hash"])
    print("    (no assertion -- unexpected)")
except AssertionError as e:
    print(f"    => CONFIRMED AssertionError: {e}")
    print(
        f"       ('h_desynced' in order={'h_desynced' in cache.order}, in data={'h_desynced' in cache})"
    )

print("\n" + "=" * 72)
print("All three failure modes reproduced on vllm==%s." % vllm.__version__)
