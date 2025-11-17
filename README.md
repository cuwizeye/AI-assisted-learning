# AI-Assisted 3D Segmentation of FIB-SEM Images 
*A simple and accessible framework for training and evaluating deep learning models on 3D electron microscopy data.*

This repository provides Python code, pre-trained models and example datasets to help you train and test several neural networks for the 3D segmentation of **Focused Ion Beam–Scanning Electron Microscopy** (FIB-SEM) images.

The aim is to provide a straightforward, transparent and reproducible workflow, even for those with no prior experience of deep learning.
 
 ---
## What this project does
 
This project tests, benchmarks, and applies transfer learning to several deep learning architectures for automatic 3D segmentation of subcellular structures (e.g., vacuoles, chloroplasts) in FIB-SEM datasets of the diatom *P. tricornutum* (strains 1 and 18).  

It serves as a proof-of-concept for evaluating how lightweight 3D models learn ultrastructural features under realistic computational constraints.
 
 It includes:
 
 ### - Baseline models
 - **CNN**
 - **SegNet**
 - **VNet**
 
 ### - State-of-the-Art MONAI models
 - **BasicUNet**
 - **DynUNet**
 
 ### - Hybrid frameworks
 - **Swin-Net + VNet** (Transformer + CNN)
 - **Dual Contrast-Aware VNet** (Low/High contrast dual encoders)
 
 ### - Additional analyses
 - **Transfer learning** to reduce annotation and training time 
 - **Contrast-aware learning** to handle staining variability 
 - **Loss function comparison** (Binary Cross-Entropy vs. Hausdorff Distance)

 Everything is organized so that each model can be run independently.

---

## Project status
The project is **works as published**, but continues to evolve **slowly**.  
I update the code, wiki, and tools progressively and contributions and suggestions are welcome!

---

 ## Repository structure
 
 Each architecture has its own folder with training and evaluation scripts:
 
 - 3DVnet/ 
 - 3DCNN/ 
 - 3DSegNet/ 
 - BasicUnet/ 
 - DynUnet/
 - 3DSwin_Vnet/
 - transfert_learning/
 - ```requirements.txt``` --- Python dependencies
 - LICENSE
 - README.md
 
 Each folder contains: 

 - ```main_*.py``` — the main training script
 - a model definition file
 - dataset loading tools
 - plotting/visualization utilities
 
 **You can run each architecture independently.**
 ## Data and pretrained models
 All datasets (raw FIB-SEM stacks and ground truth masks) and pretrained models are publicly available on [BioImage Archive](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2407)

 ## Setup installation
 ### Create and activate a virtual environment 
 ```bash
 python -m venv venv 
 source venv/bin/activate # Linux/macOS
 venv\Scripts\activate # Windows
```
 ### Install dependencies
 ```bash
 pip install -r requirements.txt
```
 ### Requirements
Use [pip](https://pip.pypa.io/en/stable/) to install all dependencies.
If needed, you may downgrade or upgrade packages depending on your system.
```bash
 numpy==1.26.4
 torch
 torchvision
 monai==1.5.0
 matplotlib==3.8.0
 nibabel==5.2.1
 scikit-image==0.22.0
 scipy==1.11.4
 pandas==2.1.4
 tensorboard==2.15.1
 tqdm==4.66.2
 scikit-learn==1.3.2
 imageio==2.33.1
 nilearn
```
 ### Download datasets + pretrained models
All files and folders can be downloaded [here](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2407).

You will find:

- Full training datasets (z-stacks in .nii format)
- Pretrained model weights (.pth) for
**VNet, DynUNet, BasicUNet, CNN, SegNet, and hybrid Swin-Net + VNet**

#### Folder structure example:
```bash
/FIBSEM_dataset/
    ├── P-tricornutum1/
    │   ├── inputs/
    │   └── labels_chloroplast/
    ├── P-tricornutum18/
    │   ├── inputs/
    │   ├── labels_chloroplast/
    │   └── labels_vacuole/
    ├── Tharassiossira_pseudonana/
    |   ├── inputs/
    |   └── label_chloroplast-mitochondria/
    └── pretrained_model/
        ├──best_model_chloroplast_fullcellpt18_Vnet.pth
        ├── best_model_chloroplast_fullcell_pt1_SwinVnet.pth
        ├── best_model_chloroplast_fullcellpt1_Vnet.pth
        ├── best_model_chloroplast_fullcellpt1_DynUNet_.pth
        ├── ...
```
 ## How to use the code
 ### Train a model (example: VNet)
```bash
python 3DVnet/main_3DVnet.py
```
 
 This script will:
 - load your dataset
 - create training patches
 - train VNet
 - save the model
 - plot training curves
 You can modify paths and settings at the top of each script.
 ### Train other architectures
```bash
 python 3DCNN/main_3DCNN.py
 python 3DSegNet/main_3DSegNet.py
 python BasicUnet/main_BasicUnet.py
 python DynUnet/main_DynUnet.py
 python 3DSwin_Vnet/main_hybridSwinVnet.py
```
 
 ### Run transfer learning
 Scripts are in transfert_learning/:
```bash
 python transfert_learning/TL_VNet_from_VNet.py
 python transfert_learning/TL_VNet_from_SwinVNet_hybrid.py
 ```
 These scripts let you reuse pretrained weights to reduce training time.
 ### Evaluate your model ( Loss, Dice, F1-score)
 Most training scripts automatically evaluate validation metrics.
 
 For cross-validation:
```bash
 python 3DVnet/cross_validation_VNet.py
 ```
 ### Test multiclass loss function (optional, advanced)
```bash
 python 3DVnet/main_hausdorffdistance_Vnet.py
  ```
 Use only if you want to test boundary-aware segmentation.
 


 ## Who is this for?
**Biologists**:

Who want to segment FIB-SEM datasets without writing their own deep learning code.
 
**Students**:

 Who want to learn how to train 3D neural networks.
 
**Developers**:

 Who want to extend models, test new architectures, or reproduce the benchmarks.
 
**Reviewers**:

 Who want transparent access to training code and pretrained models.

---

## Contributing
Contributions are welcome! If you are planning a significant change, please open an issue first to discuss your proposal.

When making any modifications, please ensure that you include updated tests or verification steps where appropriate.

## License
This project is distributed under the [MIT License](https://choosealicense.com/licenses/mit/)
