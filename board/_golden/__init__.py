"""Copies of the golden model for the board; do not edit them here (SPEC.md, Phase 9).

``make board-golden`` (run by ``make deploy``) copies ``arch.py``, ``blob.py``,
``cnn_int.py``, ``filter_fixed.py``, ``fixed.py`` and ``vectors.py`` from
``src/seizure/golden/`` and ``alarms.py`` from ``src/seizure/eval/``, byte for byte;
``tests/board/test_golden_copies.py`` holds them to that. All of them import only the
standard library and NumPy, and each other relatively. Board code runs the filter's NumPy
backend, so numba is never imported here (R11).
"""
