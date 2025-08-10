import os
import pandas as pd
import shutil

csv_path = 'archive/full_df.csv'
image_dir = 'archive/ODIR-5K/ODIR-5K/Training Images'
output_dir = 'Sorted_Images'
diseases = ['N', 'D', 'G', 'C', 'A', 'H', 'M', 'O']

df = pd.read_csv(csv_path)
print("CSV Loaded. Columns:", df.columns.tolist())


for disease in diseases:
    os.makedirs(os.path.join(output_dir, disease), exist_ok=True)


available_files = [f.lower() for f in os.listdir(image_dir)]

copied = 0

for _, row in df.iterrows():
    left_img = str(row['Left-Fundus']).strip().lower()
    right_img = str(row['Right-Fundus']).strip().lower()

    for disease in diseases:
        if int(row[disease]) == 1:
            dst_dir = os.path.join(output_dir, disease)

            if left_img in available_files:
                shutil.copy(os.path.join(image_dir, left_img), os.path.join(dst_dir, left_img))
                copied += 1
            else:
                print(f"Missing left image: {left_img}")

            if right_img in available_files:
                shutil.copy(os.path.join(image_dir, right_img), os.path.join(dst_dir, right_img))
                copied += 1
            else:
                print(f"Missing right image: {right_img}")

print(f"Done! Total images copied: {copied}")
