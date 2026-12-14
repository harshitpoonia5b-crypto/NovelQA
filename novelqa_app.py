"""Entry point for the packaged app: no arguments opens the window, arguments run the command line."""
import sys

from novelqa.cli import main as cli_main

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()       # the window runs each action in a worker process
    if len(sys.argv) > 1:
        raise SystemExit(cli_main())
    from novelqa.gui import main as gui_main
    gui_main()
