import os
import io
import tarfile
from datasets import load_dataset
from pathlib import Path

def explore_terminal_bench():
    print("1. Downloading Terminal-Bench metadata...")
    # Load the dataset. We use split="test" as stated in the documentation
    dataset = load_dataset("ia03/terminal-bench", split="test")
    
    print(f"Found {len(dataset)} tasks in total.\n")
    
    # Let's extract and analyze the first task
    task = dataset[0]
    task_id = task["task_id"]
    difficulty = task["difficulty"]
    category = task["category"]
    
    print("=" * 50)
    print(f"ANALYZING task: {task_id}")
    print(f"Category: {category} | Difficulty: {difficulty}")
    print(f"Description: {task['base_description']}")
    print("=" * 50)
    
    # Create a temporary directory to extract the files
    work_dir = Path("./terminal_tasks") / task_id
    work_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n2. Extracting files from the virtual environment...")
    # Extract the tarball (compressed file) from the 'archive' column
    with tarfile.open(fileobj=io.BytesIO(task["archive"]), mode="r:gz") as tar:
        tar.extractall(work_dir)
        
    print(f"Files extracted to: {work_dir}")
    print("\nStructure of the environment the Agent would have to solve:")
    
    # List the files that came inside
    for root, dirs, files in os.walk(work_dir):
        level = root.replace(str(work_dir), '').count(os.sep)
        indent = ' ' * 4 * (level)
        print(f"{indent} {os.path.basename(root)}/")
        subindent = ' ' * 4 * (level + 1)
        for f in files:
            print(f"{subindent}📄 {f}")

if __name__ == "__main__":
    explore_terminal_bench()