# Synthetic chapter: Introduction to Data Science and Machine Learning (benchmark placeholder)

Written for ai-mock-evaluator-lite as a stand-in until real course notes are added to data/chapter/.
Not taken from any textbook.

## What data science is used for

Data science turns raw data into decisions. Typical real-world applications are healthcare (predicting
diseases from patient records and medical images), finance (detecting fraudulent card transactions and
scoring credit risk), e-commerce (recommendation systems that suggest products), transport (route planning and
demand forecasting) and social media (ranking feeds and filtering spam).

## Types of data

Structured data is organised in a fixed schema of rows and columns, such as a table in a SQL database or an
Excel sheet; every record has the same fields. Semi-structured data does not sit in a rigid table but carries
tags or markers that separate its elements, for example JSON, XML and HTML documents. Unstructured data has no
predefined organisation at all: free text, images, audio and video.

## Data pre-processing

Data pre-processing is the set of steps that clean and transform raw data into a form a machine learning
model can use. It includes handling missing values, removing duplicates, correcting errors, encoding
categorical variables, scaling or normalising features, and splitting the data into training and test sets.
Good pre-processing often matters more than the choice of algorithm.

## Outliers

An outlier is a value far away from the rest of the data. Outliers can be detected with the Z-score (values
more than about three standard deviations from the mean), with the interquartile range rule (values below
Q1 - 1.5 IQR or above Q3 + 1.5 IQR), and visually with box plots and scatter plots. They can be handled by
trimming (removing them), capping (replacing extreme values with a chosen percentile, also called
winsorising) or imputation (replacing them with the mean or median), or by using models that are robust to
outliers.

## Discretisation of continuous attributes

A continuous attribute can be discretised by dividing its range into bins or intervals and replacing each
value with the label of its bin. Equal-width binning uses intervals of the same size; equal-frequency binning
puts the same number of records in each bin. Example: ages from 1 to 100 can be grouped into child (0-12),
teenager (13-19), adult (20-59) and senior (60 and above).

## Normalisation and distance-based algorithms

Normalisation rescales features to a common range, for example 0 to 1 with min-max scaling, or to zero mean
and unit variance with standardisation. It is required for K-Nearest Neighbours because K-NN classifies a
point by its distance to its neighbours: a feature measured on a large scale (such as income in rupees) would
dominate the distance over a feature on a small scale (such as age in years), and the result would depend on
the units rather than on the information in the data.

## Supervised learning

Supervised learning is a type of machine learning in which a model is trained on labelled data: every
training example has input features and a known output (the label). The model learns a mapping from inputs to
outputs and then predicts the output for new inputs. Supervised learning is divided into classification
(predicting a category, such as spam or not spam) and regression (predicting a number, such as a house price).

## Regression analysis

Regression analysis is a statistical method for estimating the relationship between a dependent variable and
one or more independent variables. Linear regression fits a straight line y = b0 + b1 x that minimises the sum
of squared errors. It is used to predict values and to measure how strongly each independent variable affects
the dependent variable.

## Unsupervised learning and K-Means

In unsupervised learning the data has no labels and the algorithm looks for structure on its own. K-Means
clustering divides the data into K clusters, where K is the number of clusters chosen by the user before
training. Each point is assigned to the nearest cluster centre (centroid), the centroids are recomputed as the
mean of their points, and the two steps repeat until the assignments stop changing.

## Overfitting and underfitting

A model overfits when it learns the training data too closely, including its noise, and fails to generalise to
new data. The sign is a large gap between performance on the training set and on the test set, for example 99%
training accuracy but only 30% test accuracy: the model has memorised the training examples. Underfitting is
the opposite: the model is too simple and performs poorly on both sets. Remedies for overfitting include more
data, regularisation, a simpler model, early stopping and cross-validation.

## Challenges in machine learning

Major challenges in machine learning include poor data quality (missing, noisy or inconsistent values),
insufficient or unrepresentative training data, overfitting and underfitting, the time and cost of collecting
and labelling data, slow training on large datasets, and models that are hard to interpret.

## Hyperparameters

Hyperparameters are settings chosen before training rather than learned from the data. Common examples are
the number of neighbours K in K-NN, the learning rate in gradient-based training, the number of trees
(estimators) in a random forest, the maximum depth of a decision tree, the batch size and the number of
epochs. They are usually tuned with grid search or random search on a validation set.

## Gradient descent

Gradient descent is an iterative optimisation algorithm used to minimise a cost (loss) function. At each step
it computes the gradient of the cost with respect to the model parameters and moves the parameters a small
amount, set by the learning rate, in the direction of steepest descent (the negative gradient). A learning rate
that is too large can overshoot the minimum; one that is too small makes training slow.

## Support vector machines and margins

A support vector machine (SVM) separates classes with a decision boundary (a hyperplane) chosen to maximise the
margin: the distance between the boundary and the nearest training points of each class, called support
vectors. Comparing classifiers, a boundary with a small margin that passes close to the points generalises
poorly, while the maximum-margin boundary leaves the widest gap (the "street" or gutter) with no points inside
it. A soft-margin SVM allows a few points inside the margin or misclassified, controlled by the parameter C.

## Kernels and the RBF kernel

When the classes cannot be separated by a straight line, an SVM uses a kernel. The kernel computes similarities
as if the data were mapped into a higher-dimensional space, where a linear boundary exists, without computing
the mapping explicitly (the kernel trick). The radial basis function (RBF or Gaussian) kernel measures
similarity as exp(-gamma * ||x - x'||^2), so nearby points are very similar and distant points are not; in the
original space this gives a flexible, non-linear decision boundary. The parameter gamma controls how far the
influence of one training point reaches.

## Data visualisation

Charts help explore data and communicate results. Histograms show the distribution of one variable, scatter
plots show the relationship between two variables, bar charts compare categories and line charts show trends
over time.
