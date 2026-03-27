"""
Label Normalization & Dataset Preprocessing Script

Maps mixed dataset labels to 2 final classes:
- 0: burn_marks
- 1: exposed_wire

Handles inconsistent label names across Kaggle datasets and merges them
into a unified YOLO dataset structure.
"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# Label mapping rules
LABEL_MAPPING = {
    # burn_marks class
    "burn": 0,
    "fire_damage": 0,
    "scorch": 0,
    "black_mark": 0,
    "thermal_damage": 0,
    
    # exposed_wire class
    "open_wire": 1,
    "damaged_wire": 1,
    "cut_wire": 1,
    "bare_wire": 1,
    "loose_wire": 1,
}

CLASS_NAMES = {
    0: "burn_marks",
    1: "exposed_wire"
}


def find_label_file(img_path: Path, dataset_root: Path):
    """
    Find matching label file for an image across common YOLO layouts.

    Supported layouts:
    1) Same folder:            /any/path/image.jpg -> /any/path/image.txt
    2) Roboflow split layout:  /split/images/image.jpg -> /split/labels/image.txt
    3) Flat folders at root:   /images/image.jpg -> /labels/image.txt
    """
    # 1) Same folder as image
    candidate = img_path.with_suffix(".txt")
    if candidate.exists():
        return candidate

    parts = list(img_path.parts)

    # 2) Replace /images/ with /labels/
    if "images" in parts:
        idx = parts.index("images")
        rel_after_images = Path(*parts[idx + 1:]).with_suffix(".txt") if idx + 1 < len(parts) else None
        if rel_after_images is not None:
            labels_root = Path(*parts[:idx], "labels")
            candidate = labels_root / rel_after_images
            if candidate.exists():
                return candidate

    # 3) Fallback from dataset root /labels/<image_name>.txt
    candidate = dataset_root / "labels" / f"{img_path.stem}.txt"
    if candidate.exists():
        return candidate

    return None


def normalize_label_file(label_path, label_format="names"):
    """
    Normalize a single label file to YOLO format.
    
    Args:
        label_path: Path to label file
        label_format: 'names' (class names) or 'ids' (class IDs)
    
    Returns:
        Normalized YOLO format annotations or None if unrelated classes
    """
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        normalized_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if not parts:
                continue
            
            # First element is class ID or name
            class_identifier = parts[0]
            
            # Try to parse as class name
            if class_identifier.lower() in LABEL_MAPPING:
                new_class_id = LABEL_MAPPING[class_identifier.lower()]
                bbox_coords = ' '.join(parts[1:])
                normalized_lines.append(f"{new_class_id} {bbox_coords}\n")
            
            # Try to parse as numeric ID (for already labeled datasets)
            elif class_identifier.isdigit():
                class_id = int(class_identifier)
                bbox_coords = ' '.join(parts[1:])
                # Skip if not in our mapping
                if class_id < 2:  # Assuming IDs 0-1 for our 2 classes
                    normalized_lines.append(f"{class_id} {bbox_coords}\n")
        
        return normalized_lines if normalized_lines else None
    
    except Exception as e:
        print(f"Error processing {label_path}: {e}")
        return None


def merge_datasets(dataset_dirs, output_dir="dataset"):
    """
    Merge multiple datasets with different label formats.
    
    Args:
        dataset_dirs: List of paths to different datasets
        output_dir: Output directory for merged dataset
    """
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    images_dir = output_path / "images"
    labels_dir = output_path / "labels"
    
    train_images = images_dir / "train"
    val_images = images_dir / "val"
    train_labels = labels_dir / "train"
    val_labels = labels_dir / "val"
    
    # Create directories
    for d in [train_images, val_images, train_labels, val_labels]:
        d.mkdir(parents=True, exist_ok=True)
    
    all_image_paths = []
    all_label_paths = []
    
    # Collect all images and labels from multiple datasets
    for dataset_dir in dataset_dirs:
        dataset_path = Path(dataset_dir)
        
        if not dataset_path.exists():
            print(f"⚠️  Skipping {dataset_dir} - directory not found")
            continue
        
        print(f"📂 Processing dataset: {dataset_dir}")
        
        # Find images and labels
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"]:
            for img_path in dataset_path.glob(f"**/{ext}"):
                all_image_paths.append(img_path)
                
                # Find corresponding label file
                label_path = find_label_file(img_path, dataset_path)
                if label_path is not None:
                    all_label_paths.append((img_path, label_path))
    
    print(f"\n✅ Found {len(all_image_paths)} images and {len(all_label_paths)} label files")
    
    if not all_label_paths:
        print("⚠️  No valid image-label pairs found!")
        return
    
    # Normalize and copy files
    processed_count = 0
    for img_path, label_path in all_label_paths:
        normalized_labels = normalize_label_file(str(label_path))
        
        if normalized_labels:
            # Copy image
            new_img_name = f"{processed_count:06d}_{img_path.name}"
            dst_img = train_images / new_img_name
            shutil.copy(img_path, dst_img)
            
            # Write normalized labels
            new_label_name = f"{processed_count:06d}_{img_path.stem}.txt"
            dst_label = train_labels / new_label_name
            with open(dst_label, 'w') as f:
                f.writelines(normalized_labels)
            
            processed_count += 1
    
    print(f"✅ Processed {processed_count} image-label pairs")
    
    # Split into train/val (70/20, saving 10% for test)
    train_files = sorted(os.listdir(str(train_images)))
    train_files = [f for f in train_files if not f.startswith('.')]
    
    # First split: 80% train+val, 20% test
    train_val_files, test_files = train_test_split(
        train_files, test_size=0.1, random_state=42
    )
    
    # Second split: 70% train, 20% val (from 80%)
    train_files, val_files = train_test_split(
        train_val_files, test_size=0.2, random_state=42
    )
    
    print(f"\n📊 Dataset split:")
    print(f"   Train: {len(train_files)} samples")
    print(f"   Val:   {len(val_files)} samples")
    print(f"   Test:  {len(test_files)} samples")
    
    # Move validation files
    for fname in val_files:
        src_img = train_images / fname
        dst_img = val_images / fname
        shutil.move(src_img, dst_img)
        
        label_name = fname.rsplit('.', 1)[0] + '.txt'
        src_label = train_labels / label_name
        dst_label = val_labels / label_name
        shutil.move(src_label, dst_label)
    
    print("\n✅ Dataset preprocessing complete!")
    print(f"📁 Output directory: {output_path.absolute()}")


def create_data_yaml(output_dir="dataset", yaml_path="data.yaml"):
    """Create YOLO data.yaml configuration file"""
    
    dataset_path = Path(output_dir).absolute()
    
    yaml_content = f"""path: {dataset_path}
train: images/train
val: images/val

nc: 2
names:
  0: burn_marks
  1: exposed_wire
"""
    
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"✅ Created {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    # Example usage - modify these paths to point to your datasets
    DATASET_DIRS = [
        r"C:\GKS Files\new projects\frankenstein\dataset\Burnt Socket",
        r"C:\GKS Files\new projects\frankenstein\dataset\Exposed_Wire"
        # Add your Kaggle dataset paths here
        # "path/to/dataset1",
        # "path/to/dataset2",
        # "path/to/dataset3",
    ]
    
    if not DATASET_DIRS:
        print("⚠️  No datasets specified!")
        print("Please update DATASET_DIRS in the script with your dataset paths.")
        print("\nExample:")
        print("    DATASET_DIRS = [")
        print('        "datasets/electrical_faults_1",')
        print('        "datasets/electrical_faults_2",')
        print("    ]")
    else:
        print("🚀 Starting dataset preprocessing...\n")
        
        # Merge datasets
        merge_datasets(DATASET_DIRS, output_dir="dataset")
        
        # Create data.yaml
        create_data_yaml(output_dir="dataset", yaml_path="data.yaml")
        
        print("\n🎉 Preprocessing pipeline complete!")
