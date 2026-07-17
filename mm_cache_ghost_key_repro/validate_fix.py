# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading

import vllm
from vllm.utils.cache import LRUCache

print("vllm", vllm.__version__)
SEP = "-" * 68


# ---- Proposed minimal fix as a subclass (mirrors a source patch) ----
class FixedLRUCache(LRUCache):
    def touch(self, key):
        # FIX 1 (origin): never create an order-only 'ghost' for an absent key
        try:
            self._LRUCache__order.move_to_end(key)
        except KeyError:
            pass

    def popitem(self, remove_pinned: bool = False):
        # FIX 2 (backstop): drop stale order entries instead of spinning
        from vllm.utils.cache import ALL_PINNED_SENTINEL

        while True:
            if not remove_pinned:
                lru_key = next(
                    (k for k in self.order if k not in self.pinned_items),
                    ALL_PINNED_SENTINEL,
                )
                if lru_key is ALL_PINNED_SENTINEL:
                    raise RuntimeError("all pinned")
            else:
                lru_key = next(iter(self.order))
            if lru_key in self:
                break
            del self._LRUCache__order[lru_key]  # heal stale entry
        return (lru_key, self.pop(lru_key))


def hangs(fn, timeout=4):
    ev = threading.Event()
    threading.Thread(target=lambda: (fn(), ev.set()), daemon=True).start()
    return not ev.wait(timeout)


print(SEP)
print("A) touch() footgun: does touch(missing) create a ghost?")
b = LRUCache(4)
b["x"] = "X"
b.touch("miss")
f = FixedLRUCache(4)
f["x"] = "X"
f.touch("miss")
print(f"   base  LRUCache : 'miss' in order={'miss' in b.order}  (ghost created)")
print(f"   fixed touch()  : 'miss' in order={'miss' in f.order}  (no ghost)")

print(SEP)
print("B) hang: is the eviction livelock gone with the fix?")
b = LRUCache(2)
b.touch("ghost")
b["a"] = "A"
b["b"] = "B"
print(
    f"   base  LRUCache : insert-over-capacity hangs? {hangs(lambda: b.__setitem__('c', 'C'))}"
)
f = FixedLRUCache(2)
f._LRUCache__order["ghost"] = None  # inject a stale entry from ANY source
f["a"] = "A"
f["b"] = "B"
print(
    f"   fixed popitem  : insert-over-capacity hangs? {hangs(lambda: f.__setitem__('c', 'C'))}  (healed)"
)
print(
    f"                    after insert, keys={sorted(f.cache.keys())} order={list(f.order)} currsize={f.currsize}"
)

print(SEP)
print("C) normal LRU semantics preserved with the fix?")
f = FixedLRUCache(3)
for k in ("a", "b", "c"):
    f[k] = k.upper()
f.touch("a")  # bump 'a' to MRU
f["d"] = "D"  # over capacity -> should evict LRU = 'b'
print(
    f"   after touch('a') + insert 'd': keys={sorted(f.cache.keys())} (expect a,c,d; b evicted)"
)
print(f"   order (LRU->MRU)={list(f.order)}")

print(SEP)
print("D) 'touch-before-insert' batch intent preserved?")
# get_and_update_features touches all keys of a batch, then inserts new ones.
# A cached key touched in pass1 must survive eviction caused by pass2 inserts.
f = FixedLRUCache(2)
f["keep"] = "K"  # currsize=1
batch = ["keep", "new1"]  # 'keep' cached, 'new1' new
for k in batch:
    f.touch(k)  # pass 1: touch all
f["new1"] = "N1"  # pass 2 insert (currsize 2, ok)
f["new2"] = "N2"  # further insert -> evict LRU
print(
    f"   keep still present after batch+evict? {'keep' in f}  keys={sorted(f.cache.keys())}"
)
