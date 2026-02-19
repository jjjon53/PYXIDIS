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

        # Replace 'pksmart.' with 'pyxidis.'
        # This covers: from pksmart.models, import pksmart.features, etc.
        # Also 'from pksmart import' -> 'from pyxidis import'
        # 'import pksmart' -> 'import pyxidis'
        
        # We can just do a string replace of "pksmart" with "pyxidis" 
        # BUT we must be careful about "pksmart_train" or other filenames if they were NOT renamed in the notebook text.
        # However, purely for imports, "pksmart" -> "pyxidis" is robust if we target code cells.
        # Since these are JSON files, we are replacing in source strings.
        
        # Safe replacements:
        # "from pksmart" -> "from pyxidis"
        # "import pksmart" -> "import pyxidis"
        # "pksmart." -> "pyxidis."
        
        new_content = content.replace("from pksmart", "from pyxidis")
        new_content = new_content.replace("import pksmart", "import pyxidis")
        # new_content = new_content.replace("pksmart.", "pyxidis.") 
        # ^ This is covered by "import pksmart" if it's "import pksmart.models". 
        # But "import pksmart; pksmart.features..." -> "import pyxidis; pksmart.features" -> Broken.
        # So "pksmart." -> "pyxidis." is needed for usage.
        
        new_content = new_content.replace("pksmart.", "pyxidis.")
        
        # What about "PKSmartPipeline"? Keep it or rename to "PyxidisPipeline"?
        # User said "pksmart folder" and "scripts". Likely package name. Class names often stay.
        # I'll keep "PKSmartPipeline" unless "pksmart" is part of the string in a way I replace.
        # "pksmart." replaces "pksmart." in "pksmart.models". Good.
        # "PKSmartPipeline" has "PKSmart". My replace is lowercase "pksmart". Safe.
        
        if content != new_content:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"[{filename}] Updated successfully.")
        else:
             print(f"[{filename}] No changes made.")

    except Exception as e:
        print(f"[{filename}] Error: {e}")

if __name__ == "__main__":
    for nb in notebooks:
        update_file(nb)
