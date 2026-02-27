# Mars Terrain Intelligence for Autonomous Rover Navigation

**CS 7641 - Machine Learning | Group 6 | Spring 2026**

---

## 1. Introduction / Background

<!-- Literature review: cite 3-5 relevant papers on Mars terrain classification, ML for rover navigation, etc. -->
<!-- Dataset description: AI4Mars, 35K images, 326K labels, from Curiosity/Opportunity/Spirit -->
<!-- Dataset link -->
<!-- Motivation: Spirit rover getting stuck, need for autonomous terrain assessment -->

Safely operating and effectively operating a planetary rover is an extremely challenging, but incredibly valuable task allowing scientists to answer key questions about our solar system. Any successful rover must operate with a high degree of autonomy, accurately sensing and reasoning about the world around it. In fact, the communication delay caused by the shear distance between earth and other planetary bodies ensures human-in-the-loop is impractical. As such, robust and reliable computer vision algorithms are critical for these missions. To date even our most advanced rovers have relied purely on classical computer vision techniques to access the traversability of the terrain around them. These systems are powerful but still lack the ability to give the rover semantic information which may help them avoid hazards.
A lack of semantic understanding effectively ended the Spirit mission as it became lodged in a sand trap. Curiosity nearly suffered the same fate and has retained several punctures in its wheel due to jagged rocks. The next generation of planetary rovers will want to be equipped with deep learning based approaches which can use semantic segmentation to generate traverseability maps of the environment. There now exist a few extensive, well-labeled datasets [[1](https://huggingface.co/datasets/hassanjbara/AI4MARS?utm_source=chatgpt.com)] [[2](https://jhang2020.github.io/S5Mars.github.io/)] [[3](https://github.com/InRobots/MarsScapes)] which provide the imagery necessary to train deep networks to robustly perform semantic segmentation on martian terrain.



## 2. Problem Definition

<!-- What problem are you solving? -->
<!-- Problem 1: Terrain classification (soil, bedrock, sand, big rocks) -->
<!-- Problem 2: Traversability regression (continuous safety score 0-1) -->
<!-- Why does this matter? Real-world impact for future Mars missions -->

How can we train a model to robustly perform semantic segmentation for the exploration of an unexplored planet? While semantic segmentation is a well explored task in modern computer vision, how can it be leveraged in the absence of training data from the target terrain? One approach is to simulate the expected surface of the extraterrestrial world on Earth, and use data from field tests in these environments to prepare the deep network for the true environment. 
We intend to simulate the task of preparing a computer vision module for a hypothetical first mission to Mars (ie assuming there is no previous data to train on). Instead we will use solely earth-based dataset to train our model and subsequently test our model on Mars imagery from the datasets listed above.
This remains a challenge for two main reasons:
First, we must ensure our model is robust, yet generalized enough to adapt to a slightly new environment at test time.
Earth-based datasets from Mars-analog environments are not unlabeled with the semantic categories we want for Mars exploration. [4](https://roboshare.esa.int/datasets/index.php/baseprod/)

We intend to explore and solve these challenges using a mixture of data pre-processing, supervised and unsupervised learning.





## 3. Methods

### 3.1 Preprocessing
<!-- Method 1: Feature extraction (HOG) -->
<!-- Method 2: Label aggregation from multiple annotators -->
<!-- Method 3: Normalization / StandardScaler -->
<!-- Method 4: PCA dimensionality reduction -->

### 3.2 Unsupervised Learning
<!-- Method 1: KMeans clustering on feature vectors -->
<!-- Method 2: DBSCAN -->
<!-- Method 3: t-SNE / UMAP visualization -->
<!-- Purpose: discover natural terrain groupings, then train per-cluster models -->

### 3.3 Supervised Learning
<!-- Classification models: SVM, Random Forest, MLP -->
<!-- Regression models: SVR, Gradient Boosting, MLPRegressor -->
<!-- Comparison: global models vs. cluster-specific models -->

## 4. Potential Results and Discussion

### 4.1 Quantitative Metrics
<!-- Classification: Accuracy, F1-Score, Precision, Recall, Confusion Matrix -->
<!-- Regression: MSE, MAE, R² -->
<!-- Unsupervised: Silhouette Score, Adjusted Rand Index -->

### 4.2 Expected Results / Goals
<!-- What do you expect to find? -->
<!-- Do clusters align with terrain labels? -->
<!-- Do per-cluster models outperform global models? -->
<!-- Which terrain types are hardest to classify? -->

## 5. References

<!-- [1] Citation -->
<!-- [2] Citation -->
<!-- [3] Citation -->

## 6. Gantt Chart

<!-- Insert Gantt chart image here -->
<!-- ![Gantt Chart](assets/gantt_chart.png) -->

## 7. Contribution Table

| Name | Proposed Contributions |
|------|----------------------|
| Harrison | |
| Trisha | |
| Noah | |
| Steven | |
| Sameer | |

## 8. Checkpoint Discussion

<!-- Brief timeline for midterm and final deliverables -->
<!-- What will be completed by midterm checkpoint? -->
<!-- What will be completed by final report? -->
