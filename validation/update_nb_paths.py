import os

# Base directory
BASE_DIR = r"c:\Users\User\Desktop\aivle\project\bigproject\PKSmart\validation"

# Target files
notebooks = [
    "external_validation_report_v1.ipynb",
    "external_validation_report_v2.ipynb",
    "analyze_similarity.ipynb"
]

# The folder name to look for
OLD_FOLDER = "External_Test_ALL_Lombardo_FDA_CL_fu_V2"
# The new relative path segment to replace it with
# We'll try to be smart about it.
# Check if it is inside os.path.join or just a string. 
# Simplest robust fix for these specific files is to replace the string literal.

def update_file(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return

    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Check for the old pattern
        # The notebooks had: os.path.join(PROJECT_ROOT, "External_Test_ALL_Lombardo_FDA_CL_fu_V2", ...)
        # We want: os.path.join(PROJECT_ROOT, "data", "External_Test_ALL_Lombardo_FDA_CL_fu_V2", ...)
        # OR: os.path.join(PROJECT_ROOT, "data/External_Test_ALL_Lombardo_FDA_CL_fu_V2", ...)
        
        # Replacement 1: Simple string replacement for path construction
        # "External_Test_ALL_Lombardo_FDA_CL_fu_V2" -> "data/External_Test_ALL_Lombardo_FDA_CL_fu_V2"
        # This works for both Python code and Markdown usually.
        
        # Only replace if "data/" is not already preceding it (to simulate idempotency)
        # We use a specific lookbehind alternative by checking the content.
        
        # Let's count occurrences
        count = content.count(OLD_FOLDER)
        if count == 0:
            print(f"[{filename}] Keyword not found.")
            return

        # Perform replacement
        # We replace "External_..." with "data/External_..."
        # But we must ensure we don't create "data/data/External..." if I ran this before (unlikely in this session but good practice)
        
        new_content = content.replace(f'"{OLD_FOLDER}"', f'"data/{OLD_FOLDER}"')
        new_content = new_content.replace(f"'{OLD_FOLDER}'", f"'data/{OLD_FOLDER}'")
        
        # Also handle Markdown links or text if not quoted?
        # In Markdown: `External_Test_ALL_Lombardo_FDA_CL_fu_V2/All_external_test_Sets.csv`
        # It might not be quoted.
        new_content = new_content.replace(f' {OLD_FOLDER}/', f' data/{OLD_FOLDER}/')
        
        # Safety check against double replacement
        new_content = new_content.replace(f"data/data/{OLD_FOLDER}", f"data/{OLD_FOLDER}")

        if content != new_content:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"[{filename}] Updated successfully.")
        else:
             print(f"[{filename}] No changes made (patterns might not check out).")

    except Exception as e:
        print(f"[{filename}] Error: {e}")

if __name__ == "__main__":
    for nb in notebooks:
        update_file(nb)
