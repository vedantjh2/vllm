# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Confirm the ghost key causes a REAL infinite loop via the normal __setitem__
eviction path (cachetools Cache.__setitem__ -> while over-capacity: popitem())."""

import threading

import vllm
from vllm.utils.cache import LRUCache

print(f"vllm {vllm.__version__}: real __setitem__ eviction hang test")
c = LRUCache(capacity=2)
c.touch("ghost")  # ghost = oldest entry in __order, absent from data
c["a"] = "A"
c["b"] = "B"  # at capacity (currsize=2); order=[ghost,a,b]

done = threading.Event()


def insert():
    c["c"] = "C"  # over capacity -> Cache.__setitem__ loops popitem() to free space
    done.set()


t = threading.Thread(target=insert, daemon=True)
t.start()
t.join(timeout=5.0)
if done.is_set():
    print("  insert completed (no hang) -- NOT reproduced")
else:
    print("  => CONFIRMED: c['c']='C' did NOT return within 5s.")
    print(
        "     Cache.__setitem__ is spinning in 'while currsize+size>maxsize: popitem()',"
    )
    print("     popitem() forever re-selecting the ghost key. This is the wedge:")
    print(
        "     a single thread pinned at 100% CPU, the engine input loop never returns."
    )
