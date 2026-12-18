---
title: Projects for ML course
colorlinks: true
numbersections: true
#shift-heading-level-by: -1
#base-header-level: 2
---

## Description

For the last weeks of the semester, you will have to implement a mini-project.

The task of the project is to **do a classification and/or regression task on a dataset, using one of the usual machine learning algorithms**.

Examples:

- image classification with CNN networks
- classification or prediction on other data, using MLP networks or logistic regression
- any other idea, with any other algorithm you may know or want to use (consult with me first)

A list of datasets to choose from is provided at the end of this file.

You can use Matlab or other programming languages you may know (e.g. Python).

### Deliverables

The project should be finalized with a **written report**, consisting of a few pages, which should discuss:

- The dataset used
  - What sort of data it contains;
  - Examples data from each class (sample images, for image datasets; sample rows from csv files, etc.);
  - Is the dataset balanced or unbalanced (roughly same amount of data in each category, or not);
  - Anything else of interest;
- The goal of the task;
- What algorithm is used, and how you used it (parameter values etc.);
- How you evaluated the results:
  - Keep a separate test set, not used for training, and report the results on it;
  - For classification tasks, report the confusion matrix and the accuracy. Pay attention for unbalanced datasets: when 99% of the data belongs to one class, a model which always predicts that class has 99% accuracy but is useless;
- Results: include classification results, training results (if relevant), any other graphical or numerical result relevant for the problem;
- Any personal comments or conclusions.

Two examples of reports from previous years are available in the folder `ProjectSamples`:
[Example 1](ProjectSamples/ML_Project_Example1.pdf) and [Example 2](ProjectSamples/ML_Project_Example2.pdf).

If you use code written by others (e.g. Kaggle notebooks, tutorials, AI tools), mention the source in the report.
You must be able to explain every part of the code you present.

The project must be presented in a 5-10 minute presentation, either in the project sessions of the last week or on some agreed date before the exam.

### Tips'n Tricks and other instructions

- If the dataset is too large, you can use only a smaller part of it (e.g. classify between 2 or 3 classes instead of 100)

- Training a CNN from scratch takes a long time on a normal laptop.
  Prefer **transfer learning**: start from a pretrained network (e.g. AlexNet, GoogLeNet, ResNet)
  and retrain only its last layers on your data

- Images can be resized to the input size of the network
  (e.g. 227 x 227 for AlexNet in Matlab, 224 x 224 for GoogLeNet or ResNet)

- Small MNIST-like images (28 x 28) can be used directly with MLP networks.
  They can also be resized to larger sizes, so that CNNs can be used.
  Since these images are grayscale (1 channel) and pretrained CNNs expect color images (3 channels),
  the gray channel must be replicated 3 times
  (in Matlab, use `augmentedImageDatastore` with the option `'ColorPreprocessing', 'gray2rgb'`)

- Downloading datasets from Kaggle requires a (free) Kaggle account

- The list below contains only **suggested** datasets and tasks.
  You can also use a custom dataset (check with me first, see topic 25).
  It must allow a classification or regression task, be small enough to handle on your computer,
  and be interesting.

## List of Project Topics

1. Brain tumor classification from MRI images with CNN networks

    [Data source](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)

2. Credit card fraud detection with MLP networks

    [Data source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

3. Fruit and vegetables image detection with CNN networks

    [Data source](https://www.kaggle.com/datasets/moltean/fruits)

4. Image detection with MLP networks on the Fashion-MNIST dataset

    [Data source](https://www.kaggle.com/datasets/zalando-research/fashionmnist)

5. Recognize dog vs cat image with CNN networks

    [Data source](https://www.kaggle.com/datasets/vaishnavkapil/feature-detection-cnn)

6. Detect handwritten letters with MLP networks

    [Data source](https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format)

7. Detect heart disease based on health measurements with logistic regression or MLP networks

    [Data source](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci)

8. Gastrointestinal Cancer MSI MSS Prediction with CNN networks

    [Data source](https://www.kaggle.com/datasets/linjustin/train-val-test-tcga-coad-msi-mss)

9. Predict mushroom toxicity with linear regression

    [Data source](https://www.kaggle.com/datasets/uciml/mushroom-classification)

10. Detect pneumonia from chest X-Rays using CNN networks

    [Data source](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

11. Detect diabetes from diagnostic measurements with logistic regression or MLP (csv file)

    [Data source](https://www.kaggle.com/datasets/hasibur013/diabetes-dataset)

12. Detect dog breed from images using CNN networks

    [Data source](https://www.kaggle.com/datasets/venktesh/person-images) (only the dog breed part of the dataset)

13. Recognize sign language using MLP networks on the Sign Language MNIST

    [Data source](https://www.kaggle.com/datasets/datamunge/sign-language-mnist)

14. Recognize Chinese handwritten numbers using MLP networks

    [Data source](https://www.kaggle.com/datasets/gpreda/chinese-mnist)

15. Bird species classification with CNN networks

    [Data source](https://www.kaggle.com/datasets/kedarsai/bird-species-classification-220-categories)

16. Bus vs car image detection with CNN networks

    [Data source](https://www.kaggle.com/datasets/positivepc/object-detection)

### MedMNIST datasets

All data for the next project topics are available here: [https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files)

For a detailed description, see the website [https://medmnist.com/v1](https://medmnist.com/v1) or the paper [https://arxiv.org/pdf/2010.14925.pdf](https://arxiv.org/pdf/2010.14925.pdf)

Most images are resized to size 28x28 from larger images available elsewhere.

17. Cancer patology detection from the PathMNIST dataset with MLP networks

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `pathmnist.mat`

18. Chest Xray classification on ChestMNIST with MLP networks

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `chestmnist.mat`

19. Skin lesion classification on DermaMNIST with MLP networks

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `dermamnist.mat`

20. Retina disease classification on OCTMNIST with MLP networks

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `octmnist.mat`

21. Pneumonia detection on PneumoniaMNIST using MLP networks (or logistic regresison)

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `pneumoniamnist.mat`

22. Diabetic retinopathy severity classification on RetinaMNIST with MLP networks

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `retinamnist.mat`

23. Breast cancer detection on BreastMNIST with MLP networks (or logistic regresison)

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `breastmnist.mat`

24. Organ identification from CT image slices (OrganMNIST_Axial or Coronal or Saggital) with MLP networks

    [Data source](https://www.kaggle.com/datasets/niccleju/medmnist-v10-mat-files), file `organmnist_axial.mat`, or `organmnist_coronal.mat`, or `organmnist_sagittal.mat`

### Other datasets

25. **Or any other** interesting dataset found on the Internet, but only if you contact me first and I agree to it.

    Popular dataset sources:

    - [Kaggle](https://www.kaggle.com/datasets)

    - [Zenodo](https://zenodo.org/search?q=&f=resource_type%3Adataset)

    - [UCI archive](https://archive.ics.uci.edu/datasets)
