# Malaria detection from single red blood cell images

## Research question

Can a small convolutional neural network distinguish a parasitized cell from an uninfected cell in a Giemsa-stained thin blood smear from an unseen patient? The unit of prediction is one already-cropped cell. An uninfected cell can come from an infected patient. This educational prototype has no clinical validation and must not be used to diagnose or rule out malaria.

## Material and study design

The NIH collection contains 27,558 RGB cell crops, evenly divided between Uninfected (13,779) and Parasitized (13,779). The source describes smears from 150 infected and 50 uninfected patients in Bangladesh. The PNG files vary in width, height, stain intensity and orientation. NIH provides separate patient mappings for the two folders. [NIH dataset description](https://www.lhncbc.nlm.nih.gov/LHC-downloads/downloads.html) · [NIH archive and patient mappings](https://data.lhncbc.nlm.nih.gov/public/Malaria/index.html)

Decode each PNG to detect unreadable pixels. Hash the dimensions and decoded pixels together to find exact copies even if PNG compression differs. Keep one copy for matching labels and exclude conflicting pixel groups. This audit does not detect all near-duplicates. Save the image path, label, original dimensions, hash and patient in the manifest. Use 0 for Uninfected and 1 for Parasitized so the positive class consistently means infection.

Assign whole patients to target proportions of 70%, 15% and 15%. Among seeded candidate assignments, choose the one closest to those fractions for both classes. Whole patients have different cell counts, so the image percentages can differ slightly from the targets. Both models use the same manifest. The model designs and 0.5 decision threshold are fixed before testing.

## Preparing the input

Convert OpenCV's BGR order to RGB. Resize each image to 128 × 128 so a batch has a consistent shape. Resizing can slightly distort an elongated crop. Divide intensities by 255 inside the saved model so training and uploads use identical scaling. Rotation and flipping represent different cell orientations. Zoom changes apparent size and shifting changes position. Small transformations are applied online only when fitting the optimized CNN.

## How the CNN learns

| Component | What it does |
|---|---|
| Initial average pooling | Averages neighbouring pixels to reduce CPU work. Fine details may be lost. |
| Three 3 × 3 Conv2D layers | Slide learned filters across the image to detect local patterns. Deeper layers combine these responses. |
| Batch normalization | In the optimized network, stabilizes feature scale using batch statistics during training and learned running statistics during inference. |
| ReLU | Passes positive responses through and sets negative responses to zero. |
| MaxPooling2D | Keeps the strongest nearby response and reduces spatial dimensions. |
| GlobalAveragePooling2D | Summarizes each final feature map with one number. |
| Dense, 24 ReLU units | Combines features that help distinguish the classes. |
| Dropout | During optimized training, randomly hides 30% of the dense activations to reduce dependence on individual units. |
| Dense, one unit and sigmoid | Converts the learned evidence into an infection score between zero and one. |

Adam adjusts weights to reduce binary cross-entropy, which penalizes confident wrong answers. A batch contains 32 cells. Train for up to 20 epochs. Both runs restore the weights from the lowest validation loss and stop after four epochs without improvement. The optimized run adds augmentation, batch normalization, dropout and a reduction in learning rate when validation loss stalls. This comparison measures their combined effect. It cannot isolate the contribution of each change.

## Reading the results

The final experimental report includes the measured test table and a fitting assessment. The learning curves use training and validation data. Increasing training accuracy alongside worsening validation loss suggests overfitting. Low accuracy on both sets can indicate underfitting. The restored model may come from an earlier epoch than the final point on the curve. Augmentation and dropout can make training accuracy lower than validation accuracy.

| Quantity | Interpretation |
|---|---|
| Accuracy | Fraction of all cells classified correctly. |
| Precision | Of cells called parasitized, the fraction truly parasitized. |
| Recall or sensitivity | Of parasitized cells, the fraction detected. |
| Specificity | Of uninfected cells, the fraction classified correctly. |
| F1 | Harmonic mean of positive-class precision and recall. |
| ROC and AUC | The curve shows sensitivity against false positive rate over thresholds. AUC summarizes ranking performance. |

A false positive labels an uninfected cell as infected and could trigger unnecessary review. A false negative misses an infected cell. In a screening workflow, missed evidence could delay further investigation. Per-cell sensitivity does not establish patient-level diagnostic sensitivity. Errors from the same patient can be correlated.

## Interpreting one prediction

For a positive prediction, confidence is the sigmoid score. For a negative prediction, confidence is one minus that score. These values are uncalibrated. Grad-CAM uses gradients of the predicted class's signed pre-sigmoid score to weight the final convolutional feature maps. It displays positive contributions as a coarse overlay. Attention on background or stain artifacts is a reason to inspect the prediction. A highlighted area does not establish parasite location. Scanner, stain and population differences limit generalization, and this study provides no external validation.



## Patient split

```text
label       Uninfected  Parasitized  Patients  Cell share (%)
split                                                        
test              2117         2030        30           15.05
train             9600         9642       140           69.82
validation        2062         2107        30           15.13
```

## Measured results

```text
           accuracy  precision  recall  specificity      f1     auc    TN  FP   FN    TP
model                                                                                   
baseline     0.9614     0.9746  0.9458       0.9764  0.9600  0.9889  2067  50  110  1920
optimized    0.9568     0.9517  0.9606       0.9532  0.9561  0.9856  2018  99   80  1950
```

Baseline trained for 20 epochs. Best validation loss occurred at epoch 19. Final train minus validation accuracy was +0.3%. The final accuracies show no clear evidence of severe underfitting or overfitting by this simple check.

Optimized trained for 13 epochs. Best validation loss occurred at epoch 9. Final train minus validation accuracy was +0.0%. The final accuracies show no clear evidence of severe underfitting or overfitting by this simple check.

The cleaned set contains 13,779 uninfected and 13,779 parasitized cells.
These labelled training examples show one crop from each class. Stain intensity alone is insufficient to assign a label.
Widths range from 46 to 394 pixels. Heights range from 40 to 385.
Resizing gives every crop the same shape. Scaling to [0, 1] preserves displayed colours.
Random views change orientation, position and scale while retaining the original cell label.

![classes](classes.png)

![samples](samples.png)

![dimensions](dimensions.png)

![preprocessing](preprocessing.png)

![augmentation](augmentation.png)

![learning](learning.png)

![confusion](confusion.png)

![roc](roc.png)

![correct](correct.png)

![incorrect](incorrect.png)

![gradcam](gradcam.png)