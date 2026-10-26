"""Launcher for the J0 Flower smoke test (see fldp/smoke.py).

Kept separate from the apps on purpose: Ray workers resolve the client
functions by module name, and anything run as __main__ (including via
`python -m`) cannot be found from the workers.

Usage:
    python scripts/flower_smoke.py --clients 3 --rounds 2
"""

from fldp.smoke import main

if __name__ == "__main__":
    main()
