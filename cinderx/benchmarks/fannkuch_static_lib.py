# Copyright (c) Facebook, Inc. and its affiliates. (http://www.facebook.com)
"""
The Computer Language Benchmarks Game
http://benchmarksgame.alioth.debian.org/
Contributed by Sokolov Yura, modified by Tupteq.
"""

from __future__ import annotations

import __static__
from __static__ import Array, box, int64


DEFAULT_ARG = 9


def iota(size: int, start: int64) -> Array[int64]:
    arr: Array[int64] = Array[int64](size)
    n: int64 = int64(size)
    i: int64 = 0
    while i < n:
        arr[i] = i + start
        i += 1
    return arr


def count_flips(
    perm1: Array[int64], perm: Array[int64], perm0: Array[int64], n: int64
) -> int64:
    m: int64 = n - 1
    if perm1[0] == 0 or perm1[m] == m:
        return 0
    i: int64 = 0
    while i < n:
        perm[i] = perm1[i]
        i += 1
    flips_count: int64 = 0
    k: int64 = perm[0]
    while k:
        i = k
        while i >= 0:
            perm0[i] = perm[k - i]
            i -= 1
        i = k
        while i >= 0:
            perm[i] = perm0[i]
            i -= 1
        flips_count += 1
        k = perm[0]
    return flips_count


def fannkuch(nb: int) -> int:
    n: int64 = int64(nb)
    count: Array[int64] = iota(nb, 1)
    max_flips: int64 = 0
    r: int64 = n
    perm1: Array[int64] = iota(nb, 0)
    perm: Array[int64] = iota(nb, 0)
    perm0: Array[int64] = iota(nb, 0)

    while 1:
        while r != 1:
            count[r - 1] = r
            r -= 1

        flips_count: int64 = count_flips(perm1, perm, perm0, n)
        if flips_count > max_flips:
            max_flips = flips_count

        while r != n:
            first: int64 = perm1[0]
            i: int64 = 1
            while i <= r:
                perm1[i - 1] = perm1[i]
                i += 1
            perm1[r] = first
            count[r] -= 1
            if count[r] > 0:
                break
            r += 1
        else:
            return box(max_flips)
    return 0
