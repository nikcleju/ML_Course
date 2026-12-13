# Lab 4 data

The scripts unzip each archive here the first time they run. The image files are used as they are:
nothing is converted or regenerated.

| File | Content | Used in |
|---|---|---|
| `MerchData.zip` | 75 images (227×227, JPG), 15 per class: MathWorks Cap, Cube, Playing Cards, Screwdriver, Torch. MathWorks example dataset (Deep Learning Toolbox examples). | Parts 1 and 2 |
| `AlienVsPredator.zip` | `data/train/{alien,predator}` (347 images per class) and `data/validation/{alien,predator}` (100 per class). Various sizes. Five files are PNG images saved with a `.jpg` name; MATLAB's `imread` reads them by content. Kaggle: "Alien vs. Predator images". | Part 3 |
| `Data_PepsiCola.zip` | `train/{cocacola,pepsi}` (170 per class) and `test/{cocacola,pepsi}` (30 per class), 230×270 JPG. Kaggle: "Pepsi and CocaCola images" (die9origephit). | Optional |

The unzipped folders (`MerchData/`, `AlienVsPredator/`, `PepsiCola/`) are not tracked.
