
import os, sys
if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from project.gui_app import App
if __name__=="__main__":
    App().mainloop()
