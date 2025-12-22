import os

EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    "data",
    "datasets",
    "venv",
    "swin_tn",
    ".idea",
    ".vscode",
    "checkpoints",
    "results"
}

EXCLUDE_EXTENSIONS = {
    ".zip",
    ".tar"
}

def print_tree(root, prefix=""):
    entries = sorted(os.listdir(root))
    for i, entry in enumerate(entries):
        path = os.path.join(root, entry)
        connector = "└── " if i == len(entries) - 1 else "├── "

        if os.path.isdir(path):
            if entry in EXCLUDE_DIRS:
                continue
            print(prefix + connector + entry + "/")
            extension = "    " if i == len(entries) - 1 else "│   "
            print_tree(path, prefix + extension)

        else:
            if any(entry.endswith(ext) for ext in EXCLUDE_EXTENSIONS):
                continue
            print(prefix + connector + entry)

if __name__ == "__main__":
    print("\n📁 PROJECT DIRECTORY STRUCTURE\n")
    print_tree(".")
