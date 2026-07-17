# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.utils.cache import LRUCache


class FixedLRUCache(LRUCache):
    def touch(self, key):
        try:
            self._LRUCache__order.move_to_end(key)
        except KeyError:
            pass


def scenario(cls, cap):
    c = cls(cap)
    c["keep"] = "K"
    for k in ("keep", "new1"):
        c.touch(k)
    c["new1"] = "N1"
    c["new2"] = "N2"
    return sorted(c.cache.keys()), ("keep" in c)


for cap in (2, 3):
    bk, bkeep = scenario(LRUCache, cap)
    fk, fkeep = scenario(FixedLRUCache, cap)
    print(
        f"cap={cap}: base keys={bk} keep={bkeep} | fixed keys={fk} keep={fkeep} | identical={bk == fk and bkeep == fkeep}"
    )
# also: does base leak a ghost here (order>data) while fixed doesn't?
b = LRUCache(3)
b["keep"] = "K"
for k in ("keep", "new1"):
    b.touch(k)
print(
    "base order after touch(new1) before insert:",
    list(b.order),
    "data has new1?",
    "new1" in b,
)
