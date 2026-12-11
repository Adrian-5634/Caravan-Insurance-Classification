# Exploratory Data Analysis (EDA)

# Visualising the distribution of the response variable
# to investigate the extent of class imbalance within
# the training dataset.

barplot(table(train_reduced$CARAVAN),
        names.arg = c("Non-owners", "Owners"),
        main = "Distribution of Caravan Insurance Ownership",
        xlab = "Caravan Insurance Ownership",
        ylab = "Number of Observations",
        col = c("red", "blue"),
        ylim = c(0, 6000))

# The bar chart confirms the substantial class imbalance,
# with non-owners accounting for 94.02% of observations.
# Therefore, accuracy alone may be misleading when
# evaluating and comparing the classification models.

# Investigating the relationship between average age category
# and caravan insurance ownership within the training dataset.

table(train_reduced$MGEMLEEF, train_reduced$CARAVAN)

age_proportions <- prop.table(table(train_reduced$MGEMLEEF,
                                    train_reduced$CARAVAN),
                              margin = 1)

age_proportions

# Visualising the proportion of caravan insurance owners
# within each average age category.

barplot(age_proportions[, "1"],
        main = "Caravan Insurance Ownership by Age Category",
        xlab = "Average Age Category",
        ylab = "Proportion of Owners",
        col = "orange",
        ylim = c(0, 0.08))

# Age categories 2 to 5 have relatively similar caravan
# insurance ownership rates of approximately 6%.
# Categories 1 and 6 have noticeably lower ownership rates.
# However, these categories contain fewer observations,
# meaning their estimated ownership rates may be less reliable.

# Investigating the relationship between purchasing power
# class and caravan insurance ownership within the
# training dataset.

table(train_reduced$MKOOPKLA, train_reduced$CARAVAN)

power_proportions <- prop.table(table(train_reduced$MKOOPKLA,
                                      train_reduced$CARAVAN),
                                margin = 1)

power_proportions

# Visualising the proportion of caravan insurance owners
# within each purchasing power class.

barplot(power_proportions[, "1"],
        main = "Caravan Insurance Ownership by Purchasing Power",
        xlab = "Purchasing Power Class",
        ylab = "Proportion of Owners",
        col = "green",
        ylim = c(0, 0.16))

# Caravan insurance ownership rates generally increase
# as purchasing power class increases.
# Class 7 has the highest ownership rate of 14.14%,
# although this decreases to 8.22% for class 8.
# These findings suggest a generally positive relationship,
# although the ownership rates do not increase consistently.
# Purchasing power may therefore be a useful predictor
# of caravan insurance ownership.

# Investigating the relationship between the number of
# car insurance policies and caravan insurance ownership
# within the training dataset.

table(train_reduced$APERSAUT, train_reduced$CARAVAN)

car_proportions <- prop.table(table(train_reduced$APERSAUT,
                                    train_reduced$CARAVAN),
                              margin = 1)

car_proportions

# Visualising the proportion of caravan insurance owners
# according to the number of car insurance policies.

barplot(car_proportions[, "1"],
        main = "Caravan Insurance Ownership by Car Insurance Policies",
        xlab = "Number of Car Insurance Policies",
        ylab = "Proportion of Owners",
        col = "red",
        ylim = c(0, 0.20))

# Caravan insurance ownership rates increase substantially
# from 2.53% to 15.45% between customers with zero and two
# car insurance policies, respectively.
# This suggests that existing car insurance holdings may
# be a useful predictor of caravan insurance ownership.
# However, customers with three or more car insurance policies
# account for relatively few observations, meaning their
# estimated ownership rates should be interpreted with caution.

# Investigating the relationship between the proportion
# of rented houses within a customer's neighbourhood
# and caravan insurance ownership.

table(train_reduced$MHHUUR, train_reduced$CARAVAN)

housing_proportions <- prop.table(table(train_reduced$MHHUUR,
                                        train_reduced$CARAVAN),
                                  margin = 1)

housing_proportions

# Visualising the proportion of caravan insurance owners
# within each rented housing category.

barplot(housing_proportions[, "1"],
        main = "Caravan Insurance Ownership by Rented Housing",
        xlab = "Rented Housing Category",
        ylab = "Proportion of Owners",
        col = "blue",
        ylim = c(0, 0.12))

# Caravan insurance ownership rates generally decrease
# as the proportion of rented houses increases.
# Category 0 has the highest ownership rate of 9.91%,
# whilst category 8 has the lowest rate of 3.01%.
# Despite some fluctuations, these findings suggest a
# negative association between the two variables.

# Investigating the relationship between customer main type
# and caravan insurance ownership within the training dataset.

table(train_reduced$MOSHOOFD, train_reduced$CARAVAN)

type_proportions <- prop.table(table(train_reduced$MOSHOOFD,
                                     train_reduced$CARAVAN),
                               margin = 1)

type_proportions

# Visualising the proportion of caravan insurance owners
# within each customer main type.

barplot(type_proportions[, "1"],
        main = "Caravan Insurance Ownership by Customer Main Type",
        xlab = "Customer Main Type",
        ylab = "Proportion of Owners",
        col = "orange",
        ylim = c(0, 0.15))

# Caravan insurance ownership rates vary substantially
# across the ten customer main types.
# Customer main type 2 has the highest ownership rate
# of 13.15%, whilst type 4 contains no caravan insurance owners.
# However, type 4 contains relatively few observations,
# meaning this finding should be interpreted with caution.
# Customer main type may therefore be a useful predictor
# of caravan insurance ownership.

# The exploratory data analysis stage is now complete.
# Several predictors exhibit potential relationships with
# caravan insurance ownership, particularly purchasing power,
# existing car insurance holdings and customer main type.
# These relationships will be investigated further through
# the development and evaluation of the classification models.
# The substantial class imbalance will also be considered
# when selecting appropriate model evaluation metrics.