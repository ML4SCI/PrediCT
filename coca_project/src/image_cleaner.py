import os
from pathlib import Path
from datetime import datetime, timedelta

def cleanup_pre_yesterday_5pm(target_dir):
    target_path = Path(target_dir)
    
    # 1. Calculate Yesterday at 5:00 PM
    now = datetime.now()
    yesterday_5pm = (now - timedelta(days=1)).replace(hour=17, minute=0, second=0, microsecond=0)
    cutoff_ts = yesterday_5pm.timestamp()
    
    print(f"Target Directory: {target_path}")
    print(f"Cutoff Time: {yesterday_5pm.strftime('%Y-%m-%d %I:%M %p')}")
    print("-" * 40)

    files_deleted = 0
    folders_deleted = 0

    # 2. Walk through directory (topdown=False is critical for deleting folders)
    for root, dirs, files in os.walk(target_path, topdown=False):
        current_dir = Path(root)

        # Handle Files
        for name in files:
            file_path = current_dir / name
            if file_path.stat().st_mtime < cutoff_ts:
                try:
                    file_path.unlink()
                    files_deleted += 1
                except Exception as e:
                    print(f"  [ERROR] Could not delete file {name}: {e}")

        # Handle Folders
        # Handle Folders
        for name in dirs:
            dir_path = current_dir / name
        
            # Delete folders only if they are empty
            try:
                if not any(dir_path.iterdir()):
                    dir_path.rmdir()
                    folders_deleted += 1
            except OSError as e:
                print(f"  [ERROR] Could not remove folder {name}: {e}")

    print(f"\nCleanup complete!")
    print(f"Files removed: {files_deleted}")
    print(f"Folders removed: {folders_deleted}")

if __name__ == "__main__":
    IMAGES_DIR = r"C:\coca_project\data_canonical\images"
    
    if Path(IMAGES_DIR).exists():
        confirm = input(f"Delete files/folders in {IMAGES_DIR} modified BEFORE yesterday 5PM? (y/n): ")
        if confirm.lower() == 'y':
            cleanup_pre_yesterday_5pm(IMAGES_DIR)
        else:
            print("Operation cancelled.")
    else:
        print(f"Directory not found: {IMAGES_DIR}")
