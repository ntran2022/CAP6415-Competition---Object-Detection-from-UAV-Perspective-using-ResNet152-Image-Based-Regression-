# Object Detection Counting Using ResNet152 Image Based Regression
# Nhat-Huy Tran

Link to Kaggle Competition: https://www.kaggle.com/competitions/cap6415-competition-object-detection-from-uav-perspective/overview

## 1. Project Overview

This notebook comprises the pipeline for loading, preprocessing,
training, and evaluating a pretrained **ResNet152** model to predict the
estimated number of vehicles and people in images sourced from drone
footage.

The dataset consists of JPEG images and associated CSV files that map
each image to the number of vehicles and people present. The solution
should produce a CSV file with the same three columns:

-   `Image`
-   `vehicles`
-   `people`

Each notebook cell includes comments explaining how the data-loading,
preprocessing, training, and evaluation pipelines work.

This pipeline was designed to use Google Drive, but it can also be run
using Colab's local storage (`/content`).

## 2. Dataset Requirements

The following files and folders are required:

-   **`Images.zip`** (1.51 GB): Contains the training and validation
    image folders.
-   **`ObjectDetectionFromUAVPerspective-testset`** (30.5 MB): Contains the test image folder missing from the Images.zip file.
-   **`training.csv`**: Contains the training image filenames and their
    corresponding vehicle and people counts.
-   **`test.csv`**: Contains the test image filenames used to generate
    predictions.

Expected folder structure:

``` text
images/
├── training/
└── validation/

test/
```

### CSV column descriptions

  Column       Description
  ------------ ------------------------------------------
  `Image`      Filename corresponding to an image.
  `Vehicles`   Number of vehicles present in the image.
  `People`     Number of people present in the image.

## 3. Environment Setup

This notebook is designed to run in **Google Colab**.

### Required Python libraries

-   Python
-   PyTorch
-   Torchvision
-   NumPy
-   Pandas
-   Matplotlib
-   tqdm

### Hardware requirements

-   A GPU runtime is recommended to speed up model training and
    validation. A T4 GPU or an equivalent variant is a viable option.
-   A CPU runtime can also be used, but training and validation may take
    longer.

## 4. Loading the Data and Setting Up

1.  Import the training and validation image sets from `Images.zip`,
    along with the CSV files, into Google Drive (`MyDrive`) or Colab's
    local storage (`/content`).
2.  If the training and validation image folders cannot be uploaded to
    Colab's local storage, upload them to Google Drive and access them
    by mounting Google Drive.

## 5. Running the Notebook

1.  Open the notebook in Google Colab.
2.  Configure the dataset paths.
3.  Select a GPU runtime.
4.  Run all cells.

## 6. Model Architecture and Training

### Model architecture and layer fine-tuning

The model uses a pretrained **ResNet152** architecture. Its fully
connected (`fc`) layer is replaced with a regression layer designed to
predict two continuous values: vehicle count and people count.

ResNet152 consists of four main layers (`layer1` through `layer4`). In
this implementation:

-   The `fc`, `layer3`, and `layer4` parameters are unfrozen and
    trained.
-   The `layer1` and `layer2` parameters remain frozen.

Training the deeper layers allows the model to learn spatial features
and high-level context from the drone images while preserving
lower-level features, such as shape. Keeping the earlier layers frozen
is intended to help prevent potential overfitting and bottlenecking.

### Loss function and optimizer

The loss function is **SmoothL1Loss** rather than MSELoss because the
dataset contains noticeable outliers in vehicle and people counts.
SmoothL1Loss is less sensitive to large prediction errors than MSELoss,
reducing the influence of extreme outliers during training.

The optimizer is **AdamW**, with separate learning rates for parameters
in `layer3`, `layer4`, and the `fc` layer:

-   The pretrained `layer3` and `layer4` parameters use lower learning
    rates so they can fine-tune the existing visual representations to
    the drone images.
-   The newly initialized `fc` layer uses a higher learning rate because
    it must learn the patterns and relationships between image features
    and vehicle/people counts.

### Training procedure

During each training epoch:

-   `layer1` and `layer2` are kept in evaluation mode.
-   `layer3`, `layer4`, and `fc` are set to training mode.

This keeps the frozen layers from updating their weights while allowing
the unfrozen layers to learn from the training dataset.

Additional training details:

-   A progress bar implemented with `tqdm` monitors the progress of each
    epoch.
-   A gradient scaler is used to improve computational efficiency and
    help prevent gradients from underflowing to zero during
    backpropagation.
-   Log-scale predictions are used for continuous count estimates to
    accommodate outlying vehicle and people counts. Predictions are
    converted back to the original count scale when calculating training
    MAE.
-   The epoch's training MAE and loss are recorded in the training
    history for graph visualization and performance monitoring.

## 7. Evaluation and Results

### Validation procedure and metrics

The validation loop follows a similar pipeline to the training loop,
except that all parameters---including `layer3`, `layer4`, and
`fc`---are switched to evaluation mode. No model parameters are updated
during validation.

The following validation metrics are calculated for each epoch:

-   **`Epoch_val_loss`**: Average validation loss for the epoch,
    calculated using SmoothL1Loss.
-   **`Epoch_val_mae`**: Average validation MAE between the predicted
    and actual vehicle and people labels.
-   **`Epoch_val_int_mae`**: Average validation MAE using integer-valued
    count predictions.
-   **`Epoch_class_int_err`**: Average validation error using
    integer-valued counts.

### Results and performance analysis

The three graphs for the pretrained ResNet152 model show relatively
consistent performance when estimating vehicle and people counts.

-   The validation error remains below 0.5.
-   The validation MAE is below 8, meaning that predictions differ from
    the actual labels by 8 or fewer on average.
-   Integer-valued count predictions show similar MAE performance.
-   The class MAE values remain below 8, with training and validation
    performing similarly.

The training and validation metrics follow similar trends throughout the
process. Although the error and MAE graphs show signs of overfitting,
the divergence is relatively small. In particular, the validation graphs
do not show a substantial increase in error over the epochs, suggesting
consistent generalization.

## 8. Validation and Testing Data Label CSV Generation

After training and validation, the best-performing ResNet152 model
checkpoint is loaded to generate predictions for the Kaggle validation
and test datasets.

The test prediction pipeline consists of the following steps:

1.  **Load test data:** Read `test.csv`, which contains image filenames
    without vehicle and people count labels.
2.  **Verify images:** Check whether each image listed in the CSV exists
    in the test image directory. If there are missing images, the pipeline will
    switch from the VAL_DIR to the TEST_DIR to fill in the missing images for the competition.
4.  **Preprocess images:** Resize images to `512 × 512` pixels, convert
    them to floating-point tensors, and normalize them using the
    ImageNet mean and standard deviation, as in the validation
    transform.
5.  **Load the trained model:** Re-create the pretrained ResNet152
    architecture with the same regression head used during training,
    then load the weights from the best-performing `.pth` checkpoint.
6.  **Apply test-time augmentation (TTA):** Generate two predictions for
    each image:
    -   The original image.
    -   A horizontally flipped version of the image.

    Average the predictions from both versions to produce the final
    vehicle and people count estimates. Convert predictions from the log
    scale back to the original count scale and round them to integer
    counts.
7.  **Generate the submission CSV:** Combine the predictions with the
    original image filenames and export the results. The notebook
    description also refers to exporting the results to a `.pth` file in
    Google Drive before producing the CSV.

The generated CSV uses the same three columns as the training dataset:

-   `Image`
-   `vehicles`
-   `People`

Upload the generated CSV file to the **CAP6415 Competition - Object
Detection from UAV Perspective** Kaggle competition submission page for
public and private leaderboard evaluation.

## Reproducibility
1. Obtain the required dataset files and arrange the folders as above.
2. Open a Google Colab notebook or import this Colab notebook.
3. Import the required libraries and Mount Google Drive
4. Configure the dataset, image directory, model checkpoint paths, and outputs for the CSV and PTH files
5. Configure the runtime to use a GPU such as a T4 GPU or an equivalent variant. CPU is another option but will result in slower training and validation
6. Click the "Run All" button to train and validate the model.
7. Run test predictions to generate the Kaggle submission CSV. If a pth model is already available, configure the weights_path to read the pth.

Public leaderboard score: 7.59

## AI Usage Acknowledgement
Generative AI, including ChatGPT and Gemini, was used for assistance during the development of the solution for the competition

AI assistance was used for:
- Troubleshooting and debugging Python and PyTorch code
- Understanding model architecture, Training procedures, and Implementation details and potential improvements such as computational resource reduction for implementing ResNet152
- Reviewing project documentation
- Discussion of model training performance and potential improvements such as gradient scaling and use of log1p to help with outliers

AI suggestions were evaluated before being implemented into the project's preprocessing, model training/evaluation, and final prediction pipelines.
