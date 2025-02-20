# Tree Classification Project in PyTorch Using the UHUL Dataset

## Overview

This project classifies tree species using deep learning in PyTorch. Train and evaluate various architectures like CAS‑ViT, MobileNetV2, EfficientNetB0, and ResNet50 on the UHUL dataset. Current experiments use MobileNetV3 with pretrained weights.

These results do not reflect the model's optimal performance. The dataset itself is challenging, with significant class imbalances.

## Dataset

The UHUL dataset contains images for several tree species groups:

1. **Smrk ztepilý**
2. **Jedle bělokorá**
3. **Borovice lesní**
4. **Modřín evropský and other modříny**
5. **Dub (letní, zimní, pýřitý, bahenní, cer), Jilm (habrolistý, horský)**
6. **Buk lesní, Javor mléč, Javor klen, Třešeň ptačí**
7. **Jasan ztepilý, Jasan úzkolistý**
8. **Olše (lepkavá, šedá, zelená)**
9. **Vrba bílá, Vrba křehká, Topol bílý, Topol černý, Osika, Topoly šlechtěné, and other topoly**

## Classification Tasks & Models

### Multi-class Classification

#### 2 Classes ("2 Species and Other")
_Sample Classification Report:_
```
                             Precision    Recall    F1-score   Support
BorovSmrkJedlessPatches128      0.96      0.94      0.95      1200
JedleBelokoraBinary128          0.87      0.89      0.88       127
SmrkZtepilyBinary128            0.89      0.91      0.90       600

Accuracy                                             0.93      1927
Macro avg                        0.90      0.91      0.91      1927
Weighted avg                     0.93      0.93      0.93      1927
```
![Confusion Matrix](resources/Two_Other_confusion_matrix.png)

#### 4 Classes
_Sample Classification Report:_
```
                Precision    Recall    F1-score   Support
BoroviceLesní       0.95      0.95      0.95      1200
Buk                 0.86      0.84      0.85      1200
Dub                 0.79      0.79      0.79       771
SmrkZtepily         0.87      0.93      0.90       600

Accuracy                                0.88      3771
Macro avg           0.87      0.88      0.87      3771
Weighted avg        0.88      0.88      0.88      3771
```
![Confusion Matrix](resources/Four_confusion_matrix.png)

#### 9 Classes
_Sample Classification Report:_
```
                   Precision    Recall    F1-score   Support
BoroviceBinary128       0.86      0.88      0.87      1200
BukBinary128            0.76      0.77      0.76      1200
DubBinary128            0.74      0.78      0.76       882
JasanBinary128          0.84      0.80      0.82       338
JedleBelokoraBinary128  0.56      0.43      0.48       127
ModrinyBinary128        0.79      0.65      0.71       324
NineBinary128           0.65      0.66      0.66       631
OlseBinary128           0.84      0.84      0.84      1200
BinarySmrk128           0.90      0.92      0.91      1200

Accuracy                                    0.81      7102
Macro avg               0.77      0.75      0.76      7102
Weighted avg            0.80      0.81      0.80      7102
```
![Confusion Matrix](resources/Nine_confusion_matrix.png)

### Binary Classification

For tree detection on Smrk Zeptily using bounding box patches, binary classifier.
_Sample Classification Report:_
```
             Precision    Recall    F1-score   Support
bbox_Smrk       0.69      0.81      0.74       196
bbox_not_smrk   0.77      0.64      0.70       200

Accuracy                            0.72       396
Macro avg       0.73      0.72      0.72       396
Weighted avg    0.73      0.72      0.72       396
```
![Confusion Matrix](resources/bbox_precision.png)

### Binary Classifiers

Here are nine binary classifier, one for each "species". Each model learns to detect one species against all others.

## **BoroviceBinary128**
```
Classification Report:
                   precision    recall  f1-score   support

BoroviceLess128       0.97      0.97      0.97      1200
BoroviceBinary128     0.97      0.96      0.97      1200

       accuracy                           0.97      2400
      macro avg       0.97      0.97      0.97      2400
   weighted avg       0.97      0.97      0.97      2400
```

## **BukBinary128**
```
Classification Report:
              precision    recall  f1-score   support

  BukLess128       0.95      0.93      0.94      1200
  BukBinary128     0.93      0.95      0.94      1200

    accuracy                           0.94      2400
   macro avg       0.94      0.94      0.94      2400
weighted avg       0.94      0.94      0.94      2400
```

## **DubBinary128**
```
Classification Report:
              precision    recall  f1-score   support

  DubLess128       0.96      0.94      0.95       560
  DubBinary128     0.94      0.96      0.95       600

    accuracy                           0.95      1160
   macro avg       0.95      0.95      0.95      1160
weighted avg       0.95      0.95      0.95      1160

```

## **JasanBinary128**
```
Classification Report:
              precision    recall  f1-score   support

JasanLess128       0.95      0.98      0.97      1200
JasanBinary128     0.94      0.83      0.88       338

    accuracy                           0.95      1538
   macro avg       0.95      0.91      0.93      1538
weighted avg       0.95      0.95      0.95      1538

```

## **JedleBinary128**
```
Classification Report:
                      precision    recall  f1-score   support

JedleBelokoraBinary128     0.98      0.94      0.96       127
   JedlessPatches128       0.99      1.00      1.00      1200

            accuracy                           0.99      1327
           macro avg       0.98      0.97      0.98      1327
        weighted avg       0.99      0.99      0.99      1327

```

## **ModrinyBinary128**
```
Classification Report:
                precision    recall  f1-score   support

ModrinyLess128       0.98      0.99      0.99      1200
ModrinyBinary128     0.95      0.94      0.95       324

      accuracy                           0.98      1524
     macro avg       0.97      0.96      0.97      1524
  weighted avg       0.98      0.98      0.98      1524
```


## **OlseBinary128**
```
Classification Report:
              precision    recall  f1-score   support

 OlseLess128       0.97      0.96      0.96      1200
 OlseBinary128     0.96      0.97      0.96      1200

    accuracy                           0.96      2400
   macro avg       0.96      0.96      0.96      2400
weighted avg       0.96      0.96      0.96      2400

```

## **SmrkBinary128**
```
Classification Report:
              precision    recall  f1-score   support

 BinarySmrk128     0.96      0.92      0.94      1200
 SmrkLess128       0.93      0.96      0.94      1200

    accuracy                           0.94      2400
   macro avg       0.94      0.94      0.94      2400
weighted avg       0.94      0.94      0.94      2400
```

## **NineBinary128**
```
Classification Report:
              precision    recall  f1-score   support

 NineLess128       0.98      0.98      0.98      1200
 NineBinary128     0.96      0.97      0.97       631

    accuracy                           0.98      1831
   macro avg       0.97      0.98      0.97      1831
weighted avg       0.98      0.98      0.98      1831
```

The plan is to integrate these classifiers into a one-vs-all ensemble and evaluate performance.

## How to Run

### Training
1. **Configuration:**  
   Update `config.ini` with your dataset path, model parameters, and training settings.
   
2. **Run Training:**  
   ```bash
   python train.py --config path/to/config.ini
   ```
   To resume training from a checkpoint:
   ```bash
   python train.py --config path/to/config.ini --load path/to/checkpoint.pth
   ```

### Evaluation
1. **Run Evaluation:**  
   ```bash
   python eval.py --data_dir path/to/dataset --model_path path/to/model.pth --split validation
   ```
   This will generate confusion matrices and metrics in the same folder as the checkpoint's name.
