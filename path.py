import os

class Path:
    MAIN_PATH = os.path.dirname(os.path.abspath(__file__))
    DOC_PATH = os.path.join(MAIN_PATH, "Document")
    DB_PATH = os.path.join(MAIN_PATH, "DB")