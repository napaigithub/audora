"""PyInstaller entry point. Dispatches like `python -m audora`: no arguments opens the window,
`--selftest` runs the headless check, `master ...` runs the command line."""
from audora.__main__ import main

raise SystemExit(main())
