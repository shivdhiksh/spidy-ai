"""Root entry-point / drop-in wrapper for ``spidy.ui.overlay_widget``."""

from spidy.ui.overlay_widget import SpideyOverlay, run_demo

__all__ = ["SpideyOverlay", "run_demo"]

if __name__ == "__main__":
    run_demo()
