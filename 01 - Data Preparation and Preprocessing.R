# Importing the training dataset

train_data <- read.table(file.choose(), header = FALSE, sep = "\t")

# Importing the testing dataset

test_data <- read.table(file.choose(), header = FALSE, sep = "\t")

# Importing the testing response variable

test_response <- read.table(file.choose(), header = FALSE, sep = "\t")

# The dataset is provided with separate training and testing files.
# The response values for the testing dataset are stored separately.
# The original data split is retained to allow an independent
# evaluation of the classification models.

#Viewing the datasets

View(train_data)
View(test_data)
View(test_response)

#Checking the dimensions of the datasets

dim(train_data)
dim(test_data)
dim(test_response)

# The training dataset contains 5822 observations and 86 variables,
# consisting of 85 predictors and one binary response variable.
# The testing dataset contains 4000 observations and 85 predictors.
# The corresponding 4000 response values for the testing dataset
# are stored separately in an additional dataset.

# Defining the variable names using the accompanying data dictionary.
# The original datasets do not contain column headings.

variable_names <- c(
  "MOSTYPE", "MAANTHUI", "MGEMOMV", "MGEMLEEF", "MOSHOOFD",
  "MGODRK", "MGODPR", "MGODOV", "MGODGE", "MRELGE",
  "MRELSA", "MRELOV", "MFALLEEN", "MFGEKIND", "MFWEKIND",
  "MOPLHOOG", "MOPLMIDD", "MOPLLAAG", "MBERHOOG", "MBERZELF",
  "MBERBOER", "MBERMIDD", "MBERARBG", "MBERARBO", "MSKA",
  "MSKB1", "MSKB2", "MSKC", "MSKD", "MHHUUR",
  "MHKOOP", "MAUT1", "MAUT2", "MAUT0", "MZFONDS",
  "MZPART", "MINKM30", "MINK3045", "MINK4575", "MINK7512",
  "MINK123M", "MINKGEM", "MKOOPKLA", "PWAPART", "PWABEDR",
  "PWALAND", "PPERSAUT", "PBESAUT", "PMOTSCO", "PVRAAUT",
  "PAANHANG", "PTRACTOR", "PWERKT", "PBROM", "PLEVEN",
  "PPERSONG", "PGEZONG", "PWAOREG", "PBRAND", "PZEILPL",
  "PPLEZIER", "PFIETS", "PINBOED", "PBYSTAND", "AWAPART",
  "AWABEDR", "AWALAND", "APERSAUT", "ABESAUT", "AMOTSCO",
  "AVRAAUT", "AAANHANG", "ATRACTOR", "AWERKT", "ABROM",
  "ALEVEN", "APERSONG", "AGEZONG", "AWAOREG", "ABRAND",
  "AZEILPL", "APLEZIER", "AFIETS", "AINBOED", "ABYSTAND",
  "CARAVAN"
)

length(variable_names)

colnames(train_data) <- variable_names
colnames(test_data) <- variable_names[1:85]
colnames(test_response) <- "CARAVAN"

# Checking the variable names

colnames(train_data)
View(train_data)

# The original variable names have been assigned to improve
# the interpretability of the data and subsequent model outputs.
# CARAVAN is the binary response variable in this analysis.
# A value of 0 indicates no caravan insurance policy,
# whilst a value of 1 indicates caravan insurance ownership.

# Checking for missing values

sum(is.na(train_data))
sum(is.na(test_data))
sum(is.na(test_response))

# No missing values (NA) were identified in any of the three datasets.
# Therefore, no observations need to be removed due to missing values.
# Missing-value imputation is also not required.

# Investigating the distribution of the response variable

table(train_data$CARAVAN)
prop.table(table(train_data$CARAVAN))

# Of the 5822 training observations, 5474 (94.02%) do not
# own caravan insurance and 348 (5.98%) own caravan insurance.
# This indicates a severe class imbalance in the response variable.
# A classifier that predicts every observation as class 0
# would achieve a training accuracy of 94.02%.
# Therefore, accuracy alone may be misleading, and additional
# evaluation metrics will be considered when comparing the models.

# Checking for duplicated observations

sum(duplicated(train_data))
sum(duplicated(test_data))

# There are 602 duplicated rows in the training dataset
# and 307 duplicated predictor rows in the testing dataset.
# These observations are retained because different insurance
# customers may have identical recorded characteristics.
# Without a unique customer identifier, duplicate customers
# cannot be reliably identified. Removing these observations
# could result in data loss and alter the dataset distributions.

# Investigating the structure and variable types

str(train_data)

# All variables are initially stored as integers.
# However, not all variables represent quantitative measurements.
# Some numerical codes are used to represent categorical
# characteristics rather than actual numerical quantities.

# The distinction between nominal, ordinal and numerical variables
# will be considered when preparing the data for classification.

# Checking the possible values of the response variable

unique(train_data$CARAVAN)

# The response variable contains only the expected values of 0 and 1.
# Therefore, no unexpected response categories have been identified.

# Investigating the nominal categorical predictors

unique(train_data$MOSTYPE)
unique(train_data$MOSHOOFD)

unique(test_data$MOSTYPE)
unique(test_data$MOSHOOFD)

# Checking consistency of categorical levels

setequal(train_data$MOSTYPE, test_data$MOSTYPE)
setequal(train_data$MOSHOOFD, test_data$MOSHOOFD)

# Both nominal predictors contain the same categories
# in the training and testing datasets.
# MOSTYPE and MOSHOOFD represent customer categories
# rather than numerical measurements and are converted into factors.

# Converting nominal categorical predictors into factors

train_data$MOSTYPE <- factor(train_data$MOSTYPE)
train_data$MOSHOOFD <- factor(train_data$MOSHOOFD)

test_data$MOSTYPE <- factor(test_data$MOSTYPE,
                            levels = levels(train_data$MOSTYPE))

test_data$MOSHOOFD <- factor(test_data$MOSHOOFD,
                             levels = levels(train_data$MOSHOOFD))

# Checking the conversion of categorical predictors

str(train_data$MOSTYPE)
str(train_data$MOSHOOFD)

# MOSTYPE and MOSHOOFD have been successfully converted
# into factors containing 40 and 10 levels, respectively.
# Consistent factor levels have been used across the training
# and testing datasets to ensure consistent categorical encoding.

# Investigating the relationship between customer subtype
# and customer main type

table(train_data$MOSTYPE, train_data$MOSHOOFD)

# Checking whether each customer subtype belongs
# to exactly one main customer type

all(rowSums(table(train_data$MOSTYPE,
                  train_data$MOSHOOFD) > 0) == 1)

# Each customer subtype belongs to exactly one main
# customer type, so MOSHOOFD can be determined from MOSTYPE.
# Including both predictors would introduce redundant information
# and increase model complexity. Some subtypes also contain
# few observations. Therefore, MOSHOOFD is retained instead
# of MOSTYPE to reduce model complexity and the risk of overfitting.

# Removing the redundant predictor from both datasets

train_data$MOSTYPE <- NULL
test_data$MOSTYPE <- NULL

# Checking the dimensions after predictor removal

dim(train_data)
dim(test_data)

# Following the removal of MOSTYPE, both the training
# and testing datasets now contain 84 predictors.
# No observations have been removed during this process.
# Therefore, the original sample sizes remain unchanged.

# Checking for predictors with no variation

sapply(train_data, function(x) length(unique(x)))

# All predictors in the training dataset contain at least
# two distinct values. Therefore, no zero-variance
# predictors have been identified, and no predictors
# need to be removed on this basis.

# Investigating predictors with near-zero variance

library(caret)

nzv_results <- nearZeroVar(
  train_data[, names(train_data) != "CARAVAN"],
  saveMetrics = TRUE
)

# Counting the number of near-zero variance predictors

sum(nzv_results$nzv)

# Identifying the near-zero variance predictors

rownames(nzv_results)[nzv_results$nzv]

# Of the 84 predictors, 35 (41.67%) have been identified
# as having near-zero variance, whilst none have zero variance.
# Many of these predictors relate to insurance contributions
# or the number of insurance policies held by customers.
# Although these predictors may cause estimation difficulties,
# infrequently occurring values may still provide useful
# information for predicting caravan insurance ownership.
# Therefore, these predictors will not automatically be removed.

# Selecting numerical predictors for correlation analysis

numeric_predictors <- train_data[, sapply(train_data, is.numeric)]

# Excluding the response variable

numeric_predictors$CARAVAN <- NULL

# Constructing the correlation matrix

cor_matrix <- cor(numeric_predictors)

# Identifying highly correlated predictors

high_cor <- findCorrelation(cor_matrix,
                            cutoff = 0.9,
                            names = TRUE)

high_cor

# Using an absolute correlation threshold of 0.9,
# 17 predictors have been identified as candidates for removal.
# Highly correlated predictors may contain similar information,
# making individual regression coefficients difficult to interpret.
# The relationships between these predictors will be investigated
# further before deciding whether their removal is appropriate.

# Identifying pairs of highly correlated predictors

high_cor_pairs <- which(abs(cor_matrix) > 0.9 &
                          upper.tri(cor_matrix),
                        arr.ind = TRUE)

# Displaying the correlated predictor pairs

data.frame(
  Predictor1 = rownames(cor_matrix)[high_cor_pairs[, 1]],
  Predictor2 = colnames(cor_matrix)[high_cor_pairs[, 2]],
  Correlation = cor_matrix[high_cor_pairs]
)

# A total of 17 highly correlated predictor pairs have been
# identified, consisting of two negatively correlated pairs
# and 15 positively correlated pairs.
# MHHUUR and MHKOOP, and MZFONDS and MZPART, exhibit
# almost perfect negative correlations.
# The positively correlated pairs relate to insurance
# contributions and the corresponding number of policies held.
# These findings indicate that certain predictors contain
# similar information, supporting the removal of redundant predictors.

# Storing the names of the near-zero variance predictors

nzv_predictors <- rownames(nzv_results)[nzv_results$nzv]

# Investigating the overlap between near-zero variance
# and highly correlated predictors

overlap_predictors <- intersect(nzv_predictors, high_cor)

overlap_predictors

length(overlap_predictors)

# Of the 35 near-zero variance predictors and the 17
# candidates for removal due to high correlations,
# 12 predictors appear in both groups.
# Therefore, a total of 40 distinct predictors (47.62%)
# have been flagged by at least one of these methods.
# Automatically removing all 40 predictors could result
# in a substantial loss of potentially useful information.
# Predictor removal will therefore be considered carefully,
# taking into account redundancy and predictive ability.

# Removing highly correlated predictors to reduce redundancy
# whilst preserving the existing datasets

train_reduced <- train_data[, !names(train_data) %in% high_cor]

test_reduced <- test_data[, !names(test_data) %in% high_cor]

# Checking the dimensions of the reduced datasets

dim(train_reduced)
dim(test_reduced)

# Checking consistency of the remaining predictors

identical(
  names(train_reduced)[names(train_reduced) != "CARAVAN"],
  names(test_reduced)
)

# The 17 predictors identified due to high correlations
# have been excluded from both datasets.
# The reduced training dataset contains 5822 observations,
# 67 predictors and one response variable.
# The reduced testing dataset contains 4000 observations
# and the same 67 predictors in the same order.
# The remaining 23 near-zero variance predictors are retained
# initially as they may provide useful predictive information.
# The datasets prior to correlation-based removal are retained
# so that this decision can be reconsidered if necessary.

# Checking the variable types in the reduced training dataset

table(sapply(train_reduced, class))

# Checking the variable types in the reduced testing dataset

table(sapply(test_reduced, class))

# Both reduced datasets contain one nominal categorical
# predictor, MOSHOOFD, which is stored as a factor.
# The remaining predictors are retained in their original
# numerical encoding, including ordinal categorical variables
# and discrete numerical variables.
# Treating ordinal predictors numerically assumes that
# a one-unit increase has a constant effect on the log-odds
# in a standard logistic regression model.
# This represents a potential limitation of the analysis.
# Additional preprocessing, including standardisation,
# will be performed where required by individual models.

# Performing final data quality checks

sum(is.na(train_reduced))
sum(is.na(test_reduced))

# Checking the possible values of the testing response

unique(test_response$CARAVAN)

# Checking the number of testing response observations

nrow(test_response) == nrow(test_reduced)

# The final data quality checks confirm that no missing
# values have been introduced during preprocessing.
# The testing response variable contains only the expected
# binary values of 0 and 1, and the number of response
# values matches the number of testing observations.
# The initial preprocessing stage is now complete.
# The reduced datasets contain 67 predictors, compared
# with the original 85 predictors.
# All original observations have been retained.
# Additional model-specific preprocessing will be
# undertaken where necessary.


