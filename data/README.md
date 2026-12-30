# Data

952 photos in four classes, split into `train/` (640), `valid/` (122) and
`test/` (190). `manifest.csv` lists the source of each photo.

The photos come from three public datasets:

- Dog Skin Disease Dataset, Roboflow Universe, versions 1 and 2.
  https://universe.roboflow.com/dog-skin-disease-dermatosis/dog-skin-disease-dataset
  (CC BY 4.0)
- Mohamed Y. Dogs Skin Diseases Image Dataset, Kaggle, 2025.
  https://www.kaggle.com/datasets/youssefmohmmed/dogs-skin-diseases-image-dataset
  (Apache 2.0)
- Hwang S, Shin HK, Park JM, Kwon B, Kang MG. Classification of pet dog skin
  diseases using deep learning with images captured from multispectral imaging
  device. Mendeley Data, V1, 2022. https://doi.org/10.17632/5dbht54kw7.1
  (CC BY 4.0)

Duplicate photos were removed, Kaggle "ringworm" was put under fungal
infection, and only the white-light image of each Mendeley dog was kept.
If you use this data, please cite the original datasets.
