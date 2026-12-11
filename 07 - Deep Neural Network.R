# Deep Neural Network (DNN)

# Preparing the neural network training dataset by retaining
# all 67 predictors to allow the model to learn potentially
# complex nonlinear relationships and interactions.

dnn_data <- train_classification

# Checking the dimensions of the dataset

dim(dnn_data)

# Checking the distribution of the response variable

table(dnn_data$CARAVAN)

# The training dataset contains 5822 observations and
# 67 predictors, comprising 5474 non-owners and 348 owners.
# Class imbalance is retained for consistency across models.

# Loading the package required to fit the deep neural network

library(h2o)

# Initialising the H2O environment for model fitting

h2o.init()

# Converting the training dataset into an H2O data frame
# to enable fitting of the deep neural network

dnn_h2o <- as.h2o(dnn_data)

# Checking the dimensions of the converted dataset

dim(dnn_h2o)

# Checking the structure of the response variable

h2o.isfactor(dnn_h2o$CARAVAN)

# The dataset has been successfully converted into an H2O
# data frame, retaining all 5822 observations and 67 predictors.
# The response variable remains categorical.

# Creating a vector to store the original fold assignments

dnn_folds <- integer(nrow(dnn_data))

# Assigning observations to their original validation folds

for (i in seq_along(cv_folds)) {
  dnn_folds[cv_folds[[i]]] <- i
}

# Checking the number of observations assigned to each fold

table(dnn_folds)

# The five folds retain their original sizes and assignments,
# preserving stratified cross-validation and ensuring a
# fairer comparison with the previous classification models.

# Adding the original cross-validation fold assignments
# to the H2O training dataset

dnn_h2o$fold <- as.h2o(data.frame(fold = dnn_folds))

# Checking the dimensions of the updated H2O dataset

dim(dnn_h2o)

# Checking the distribution of the assigned folds

h2o.table(dnn_h2o$fold)

# The updated dataset contains 67 predictors, the response
# variable and the fold assignment variable, with the
# original cross-validation structure preserved.

# Defining the predictors by excluding the response
# variable and the cross-validation fold variable

dnn_predictors <- setdiff(
  names(dnn_h2o),
  c("CARAVAN", "fold")
)

# Checking the number of predictors

length(dnn_predictors)

# All 67 predictors are retained, with the response and
# fold assignment variables excluded from the input features.

# Defining a tuning grid containing three neural network
# architectures with increasing numbers of hidden neurons

dnn_grid <- list(
  c(16, 8),
  c(32, 16),
  c(64, 32)
)

# Displaying the proposed neural network architectures

dnn_grid

# Three two-hidden-layer architectures with varying neuron
# counts are compared to balance complexity and efficiency.

# Creating a list to store the fitted neural networks

dnn_models <- vector("list", length(dnn_grid))

# Fitting each neural network using the original five folds
# and consistent training parameters, including Rectifier
# activation, cross-entropy loss and standardisation.
# Training is restricted to 20 epochs for computational efficiency.

for (i in seq_along(dnn_grid)) {
  
  print(paste("Fitting architecture", i))
  
  dnn_models[[i]] <- h2o.deeplearning(
    x = dnn_predictors,
    y = "CARAVAN",
    training_frame = dnn_h2o,
    fold_column = "fold",
    hidden = dnn_grid[[i]],
    activation = "Rectifier",
    loss = "CrossEntropy",
    epochs = 20,
    standardize = TRUE,
    stopping_rounds = 0,
    keep_cross_validation_predictions = TRUE,
    seed = 1000
  )
}

# All three architectures have been successfully fitted
# using the original five cross-validation folds.

# Extracting the cross-validation AUC for each architecture

dnn_auc <- sapply(dnn_models, function(model) {
  h2o.auc(model, xval = TRUE)
})

# Constructing a table to compare the three architectures

dnn_results <- data.frame(
  Architecture = c("16-8", "32-16", "64-32"),
  AUC = dnn_auc
)

# Displaying the cross-validation results

dnn_results

# The 32-16 architecture achieves the highest AUC of 0.6560.
# However, the small differences between architectures suggest
# that increasing network complexity offers limited improvement.

# Identifying the architecture with the highest
# cross-validation AUC

dnn_best_index <- which.max(dnn_auc)

# Displaying the selected neural network architecture

dnn_grid[[dnn_best_index]]

# Storing the selected deep neural network

dnn_best <- dnn_models[[dnn_best_index]]

# The architecture containing 32 and 16 hidden neurons
# is selected based on its highest cross-validation AUC.

# Extracting the cross-validation performance
# of the selected deep neural network

dnn_performance <- h2o.performance(dnn_best, xval = TRUE)

# Displaying the confusion matrix using a threshold of
# approximately 0.5

h2o.confusionMatrix(dnn_performance, thresholds = 0.5)

# H2O uses the closest available threshold of approximately
# 0.4998, as an exact threshold of 0.5 is unavailable
# within the stored performance metrics.

# Approximately 98.12% of non-owners and 7.18% of owners
# are correctly classified, indicating continued difficulty
# identifying owners despite improved minority-class detection.

# The neural network outperforms SVM in AUC but trails RF and
# the second refined GLM, whilst identifying the most owners.

# H2O calculates performance using pooled validation predictions,
# whereas caret averages performance across the five folds.
# This difference should be considered when comparing models.