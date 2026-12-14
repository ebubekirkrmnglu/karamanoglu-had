"""Application entry point:  python main.py     (solver subprocess: python main.py --run-solver ...)"""
import os
import sys

os.environ.setdefault("QT_API", "pyside6")     # make qtpy (used by pyvistaqt) pick PySide6

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--run-solver":     # used when packaged as an EXE
        from cfd.solver.run import main as solver_main
        sys.exit(solver_main(sys.argv[2:]))
    from cfd.app.main_window import run
    sys.exit(run())
