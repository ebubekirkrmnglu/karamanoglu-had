import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CFD_VIEWER", "matplotlib")
os.environ.setdefault("CFD_NO_CLOSE_PROMPT", "1")   # GUI tests close windows without the "save changes?" dialog
