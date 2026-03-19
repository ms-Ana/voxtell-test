import os
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def create_mri_report(mri_dir, mask_dir, output_pdf):
    # 1. Gather and match files (assuming they have matching filenames)
    mri_files = sorted([f for f in os.listdir(mri_dir) if f.endswith(('.nii', '.nii.gz', '.mha'))])
    
    with PdfPages(output_pdf) as pdf:
        for filename in mri_files:
            mri_path = os.path.join(mri_dir, filename)
            mask_path = os.path.join(mask_dir, filename.replace("_0000", ""))  # Adjust if mask filenames differ
            
            if not os.path.exists(mask_path):
                print(f"Skipping {filename}: Mask not found.")
                continue

            print(f"Processing: {filename}")

            # 2. Read images using SimpleITK
            mri_img = sitk.ReadImage(mri_path)
            mask_img = sitk.ReadImage(mask_path)

            # Convert to numpy arrays for visualization
            # SimpleITK order is (z, y, x)
            mri_arr = sitk.GetArrayFromImage(mri_img)
            mask_arr = sitk.GetArrayFromImage(mask_img)
            print(mask_arr.mean(), mask_arr.max())  # Debug: Check mask values
            print(mask_arr.min(), mask_arr.shape)

            # 3. Find slices where mask != 0
            nonzero_slices = np.where(np.any(mask_arr != 0, axis=(1, 2)))[0]
            
            if len(nonzero_slices) == 0:
                print(f"Warning: No segmentation found in {filename}")
                continue
            
            start_slice = nonzero_slices[0]
            # Ensure we don't go out of bounds if the volume is small
            slices_to_show = [start_slice, 
                              min(start_slice + 5, mri_arr.shape[0]-1), 
                              min(start_slice + 10, mri_arr.shape[0]-1)]

            # 4. Visualize 3 scans in a row
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(f"MRI Scan: {filename}\nStarting from slice {start_slice}", fontsize=14)

            for i, slice_idx in enumerate(slices_to_show):
                axes[i].imshow(mri_arr[slice_idx], cmap='gray')
                
                # Overlay mask (masked for transparency where mask == 0)
                mask_slice = mask_arr[slice_idx].astype(float)
                mask_slice[mask_slice == 0] = np.nan 
                
                axes[i].imshow(mask_slice, cmap='autumn', alpha=0.5)
                axes[i].set_title(f"Slice {slice_idx}")
                axes[i].axis('off')

            plt.tight_layout()
            
            # 5. Save to PDF
            pdf.savefig(fig)
            plt.close(fig)

    print(f"\nReport saved successfully to: {output_pdf}")

if __name__ == "__main__":
    # Update these paths to your actual directories
    MRI_INPUT_DIR = "/home/derzhana/MEN1/test-tumor"
    MASK_INPUT_DIR = "/home/derzhana/MEN1/voxtell-test-tumor"
    REPORT_NAME = "MRI_Segmentation_Report.pdf"

    create_mri_report(MRI_INPUT_DIR, MASK_INPUT_DIR, REPORT_NAME)