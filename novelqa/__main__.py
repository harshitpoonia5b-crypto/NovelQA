import sys

from .cli import main

if __name__ == "__main__":                 # guarded: the window's worker processes import this module
    if len(sys.argv) == 1:
        try:                               # no arguments: open the window if Tk is available
            from .gui import main as gui_main
        except ImportError:
            raise SystemExit(main())
        gui_main()
    else:
        raise SystemExit(main())
