import os
from PIL import Image, UnidentifiedImageError

def check_broken_images(root_dir, extensions=('.png', '.jpg', '.jpeg')):
    broken_files = []
    total_files = 0

    print(f"🔍 Scanning images under: {root_dir}\n")

    for subdir, _, files in os.walk(root_dir):
        for fname in files:
            if fname.lower().endswith(extensions):
                total_files += 1
                path = os.path.join(subdir, fname)
                try:
                    with Image.open(path) as img:
                        img.verify()  # 验证但不完全加载图像
                except (UnidentifiedImageError, OSError) as e:
                    print(f"[BROKEN] {path} ({type(e).__name__})")
                    broken_files.append(path)

    print("\n✅ Scan finished.")
    print(f"Total images checked: {total_files}")
    print(f"Broken images found: {len(broken_files)}")

    return broken_files


if __name__ == "__main__":
    # 修改为你的图像根目录
    target_folder = input("请输入待检查目录")
    
    broken_list = check_broken_images(target_folder)

    if broken_list:
        print("\n=== Broken Images List ===")
        for i, f in enumerate(broken_list, 1):
            print(f"{i:3d}. {f}")

        choice = input("\n❓Delete all broken images? [y/N]: ").strip().lower()
        if choice == 'y':
            for f in broken_list:
                try:
                    os.remove(f)
                    print(f"🗑️ Deleted: {f}")
                except Exception as e:
                    print(f"⚠️ Failed to delete {f}: {e}")
            print("\n✅ Deletion completed.")
        else:
            print("\n❎ No files were deleted.")
    else:
        print("\n🎉 No broken images found.")
