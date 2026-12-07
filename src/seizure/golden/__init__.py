"""Bit-exact integer golden model: the reference the hardware must match (R8, N1-N10).

NumPy-only (numba optional, with a NumPy fallback). ``make deploy`` copies this package
to ``board/_golden/``; never edit the copies. Import siblings relatively so the copy
still works on the board.
"""
