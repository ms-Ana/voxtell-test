import torch
from voxtell_test.predictor import VoxTellPredictor
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIOWithReorient
import numpy as np 
from pathlib import Path 
import os 

def save_segmentation(
    segmentation: np.ndarray,
    output_folder: Path,
    input_filename: str,
    properties: dict,
    prompt_name: str = None,
    suffix: str = '.nii.gz'
) -> None:
    """
    Save segmentation mask to file.
    
    Args:
        segmentation: Segmentation array to save.
        output_folder: Output folder path.
        input_filename: Original input filename (without extension).
        properties: Image properties from the reader.
        prompt_name: Optional prompt name to include in filename.
        suffix: File extension to use.
    """
    if prompt_name:
        # Clean prompt name for filename
        safe_name = "".join(c if c.isalnum() or c in (' ', '_') else '_' for c in prompt_name)
        safe_name = safe_name.replace(' ', '_')
        output_file = output_folder / f"{input_filename}_{safe_name}{suffix}"
    else:
        output_file = output_folder / f"{input_filename}{suffix}"
    
    # Use NIfTI writer
    reader_writer = SimpleITKIOWithReorient()
    reader_writer.write_seg(segmentation, str(output_file), properties)

    print(f"Saved segmentation to: {output_file}")
if __name__ == "__main__":
    # Select device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
    panther_directory = "/home/anastasiia/MasterThesis/external_data/Imaging/Panther/nnUNet_raw/Dataset090_PantherTask1/imagesTr"
    output_directory = "/home/anastasiia/MasterThesis/voxtell-test/output"
    # Initialize predictor
    predictor = VoxTellPredictor(
    model_dir="/home/anastasiia/MasterThesis/voxtell-web-plugin/models/voxtell_v1.1",
    device=device
    )

    # Define text prompts
    text_prompts = ["Pancreas", "Pancreatic Tumor" ]

    # Load image
    image_paths = [os.path.join(panther_directory, f) for f in os.listdir(panther_directory)]
    for image_path in image_paths:
        print(f"Loading image: {image_path}")
        img, props = SimpleITKIOWithReorient().read_images([image_path])
        voxtell_seg = predictor.predict_single_image(img, text_prompts)
        print(f"Predicted segmentation shape for image:", voxtell_seg.shape)
        save_segmentation(
    segmentation=voxtell_seg[0],  
    output_folder=Path(output_directory),
    input_filename=f"{image_path.split('/')[-1].split('.')[0].replace("_0000", "")}", properties=props)
        print("Predicted segmentation shape:", voxtell_seg.shape)




   

  