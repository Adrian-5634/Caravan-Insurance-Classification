# Support Vector Machine (SVM)

# Preparing the SVM training dataset by retaining all 67
# predictors, as the estimation difficulties encountered
# during logistic regression do not necessarily apply to SVM.

svm_data <- train_classification

# Checking the dimensions of the dataset

dim(svm_data)

# Checking the distribution of the response variable

table(svm_data$CARAVAN)

# The training dataset contains 5822 observations and
# 67 predictors, with 5474 non-owners and 348 owners.
# The original class imbalance is therefore retained.

# Selecting a radial kernel to accommodate potentially
# nonlinear relationships between the predictors and
# caravan insurance ownership.

# Loading the package required to fit the radial SVM

library(kernlab)

# Defining a restricted tuning grid based on an initial
# search favouring smaller sigma and larger C values.
# This improves efficiency whilst varying both parameters.

svm_grid <- expand.grid(
  sigma = c(0.001, 0.01),
  C = c(1, 10)
)

# Displaying the combinations of tuning parameters

svm_grid

# The tuning grid contains four combinations of C and sigma.
# Each combination is evaluated using five-fold
# cross-validation, requiring a total of 20 validation fits.
# AUC is used to identify the best parameter combination.

# Fitting the radial SVM using five-fold cross-validation.
# Predictors are centred and scaled within cross-validation,
# with AUC used to select the optimal tuning parameters.

# Displaying the progress of cross-validation during model fitting

cv_control$verboseIter <- TRUE

set.seed(1000)

svm_cv <- train(
  CARAVAN ~ .,
  data = svm_data,
  method = "svmRadial",
  preProcess = c("center", "scale"),
  tuneGrid = svm_grid,
  metric = "ROC",
  trControl = cv_control
)

# Displaying the cross-validation results

svm_cv

# The highest cross-validation AUC of approximately 0.6372
# is achieved using sigma = 0.001 and C = 10, suggesting
# relatively limited discrimination between the classes.

# Under the default classification rule, 99.96% of non-owners
# and no owners are correctly classified, highlighting the
# difficulty of minority-class detection and limitations of accuracy.

# The radial SVM achieves a lower cross-validation AUC
# than the second refined logistic regression model.
# This suggests that logistic regression is more effective
# at distinguishing between owners and non-owners.