import os

# Base directory
BASE_DIR = r"c:\Users\User\Desktop\aivle\project\bigproject\PKSmart\validation"

# Target files
notebooks = [
    "validation_report.ipynb",
    "validation_report_v2.ipynb",
    "model_validation_visualization.ipynb",
    "external_validation_report_v1.ipynb",
    "external_validation_report_v2.ipynb",
    "analyze_similarity.ipynb"
]

def update_file(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return

    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Replace filenames
        # Priority: Longer strings first
        
        # pksmart_predict.py -> pk_predict.py
        # pksmart_train_ld50.py -> train_ld50.py
        # pksmart_train_tox.py -> train_tox.py
        # pksmart_train.py -> pk_train.py
        
        # pyxidis_predict.py -> pk_predict.py (already done but safe to repeat)
        
        replacements = [
            ("pksmart_predict.py", "pk_predict.py"),
            ("pksmart_predict", "pk_predict"), # variable names?
            ("pksmart_train_ld50.py", "train_ld50.py"),
            ("pksmart_train_ld50", "train_ld50"),
            ("pksmart_train_tox.py", "train_tox.py"),
            ("pksmart_train_tox", "train_tox"),
            ("pksmart_train.py", "pk_train.py"),
            ("pksmart_train", "pk_train"),
            
            ("pyxidis_predict.py", "pk_predict.py"),
            ("pyxidis_train_ld50.py", "train_ld50.py"),
            ("pyxidis_train_tox.py", "train_tox.py"),
            ("pyxidis_train.py", "pk_train.py"),
        ]
        
        new_content = content
        for old, new in replacements:
            new_content = new_content.replace(old, new)
        
        if content != new_content:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"[{filename}] Updated filenames (comprehensive).")
        else:
             print(f"[{filename}] No changes.")

    except Exception as e:
        print(f"[{filename}] Error: {e}")

if __name__ == "__main__":
    for nb in notebooks:
        update_file(nb)
