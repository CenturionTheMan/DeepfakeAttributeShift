# Introduction

Deepfake detection models reach high accuracy on standard benchmarks, but they are usually trained on data that reflects the population it was easiest to collect, not the population the model will meet after deployment. The main motivation for the project was to measure how much detection accuracy drops when the distribution of a facial attribute in the test data differs from the one in the training data, and whether that drop depends on the attribute.

To this end, a controlled experimental framework was built. Three convolutional architectures are trained under fixed attribute distributions and then evaluated on test sets whose attribute composition is progressively shifted. The quantitative analysis is complemented by Grad-CAM++ heatmaps, which show not only whether the model fails but also where it looks when it does.

For implementation purposes, Python with TensorFlow/Keras was chosen. The training was run on Kaggle, and the analysis was performed locally in Jupyter notebooks.

# Table of contents

- [Introduction](#introduction)
- [Table of contents](#table-of-contents)
- [Dataset](#dataset)
- [Experimental design](#experimental-design)
- [Results](#results)
  - [Ethnicity](#ethnicity)
  - [Eyeglasses](#eyeglasses)
  - [Makeup](#makeup)
  - [Sex](#sex)
  - [Architecture comparison](#architecture-comparison)
  - [Explainability analysis](#explainability-analysis)
- [Conclusions](#conclusions)
- [Repository structure](#repository-structure)
- [Developer guide](#developer-guide)

# Dataset

The experiments use the [FaceForensics++ (C23)](https://www.kaggle.com/datasets/xdxd003/ff-c23) dataset, specifically the subset manipulated with the DeepFake method. Its autoencoder-based pipeline introduces neural synthesis and blending artefacts, which makes it a more relevant testbed for deep learning detectors than purely graphics-based methods such as FaceSwap.

Individual frames were extracted from the videos, resized to 224 × 224 pixels and stored as JPEG images, giving 59 552 frames from 200 unique videos. Demographic and appearance labels were taken from the [DeepFakeAnnotations](https://github.com/xuyingzhongguo/DeepFakeAnnotations) (MAD) dataset, which provides per-frame annotations for 41 attributes. Four binary attributes were selected:

- **Ethnicity** - White / Asian,
- **Sex** - male / female,
- **Eyeglasses** - present / absent,
- **Heavy makeup** - present / absent.

These range from visually salient structural features to subtler demographic characteristics, which allows us to compare how sensitive the models are to each of them.

# Experimental design

Three architectures were used, each initialised with ImageNet weights:

- **Xception** - depthwise separable convolutions, widely adopted in forgery detection,
- **InceptionV3** - multi-scale spatial hierarchies through factorised convolution modules,
- **EfficientNetV2-S** - compound scaling of depth, width and resolution with progressive learning.

Each backbone is extended with a `GlobalAveragePooling2D` layer, a `Dropout` layer (rate 0.3) and a single-neuron dense layer with sigmoid activation. The models are trained with the Adam optimiser (learning rate 1e-4) and binary cross-entropy loss, with a batch size of 32, for up to 15 epochs. Early stopping monitors validation accuracy with a patience of 2. During loading, images are lightly augmented with random rotation and zoom.

The experiment follows a controlled distributional shift protocol:

- For each attribute, the training set composition is fixed at one of three ratios: **2:8**, **5:5** or **8:2**,
- Each trained model is evaluated on nine test sets with ratios **1:9, 2:8, …, 9:1**,
- Every set is balanced with respect to the real / fake label, so only the attribute distribution changes,
- Samples are drawn with Monte Carlo sampling, and each configuration is repeated **10 times**.

A ratio `a:b` gives the share of the first group listed above. For example, ethnicity `2:8` means 20% White and 80% Asian subjects. For makeup and sex the training set contains 5 000 samples. For ethnicity and eyeglasses it contains 2 500 samples, because fewer annotated frames are available. Validation and test sets contain 250 samples each. The full grid (4 attributes × 3 training ratios × 9 test ratios × 3 architectures × 10 repetitions) gives **3 240 evaluation runs**.

Model performance is measured with accuracy and F1-score. To compare the architectures, normality is checked with the Shapiro–Wilk test and homogeneity of variances with Levene's test. Depending on the outcome, one of the following is applied (α = 0.05):

- one-way ANOVA with Tukey's post-hoc test,
- Welch's ANOVA with the Games–Howell post-hoc test,
- the Kruskal–Wallis test with Dunn's post-hoc procedure.

# Results

The figures below show EfficientNetV2-S accuracy across the nine test ratios for each training configuration. The shaded areas mark the spread over the 10 repetitions, and the red squares mark the test ratio equal to the training ratio.

## Ethnicity

![](experiment_concept_drift/analysis/concept_drift/graphs/trend_comp_metrics_ethnicity_EfficientNetV2S.png?raw=true)

The ethnicity attribute produces some of the most pronounced effects. Under the 2:8 (Asian-dominant) training ratio, all three models perform best on the most Asian-dominant test set and decline sharply and monotonically as the share of White subjects grows (an 18.0% drop for EfficientNetV2-S). Balanced training reduces that decline to 8.3%. Under the 8:2 (White-dominant) ratio, the curve becomes almost flat (a 1.4% band), but it sits below the peak values reached under the other two configurations.

![](experiment_concept_drift/analysis/concept_drift/graphs/metrics_ethnicity_train2-8.png?raw=true)

The same trend can be observed for all three architectures, with EfficientNetV2-S consistently on top.

## Eyeglasses

![](experiment_concept_drift/analysis/concept_drift/graphs/trend_comp_metrics_eyeglasses_EfficientNetV2S.png?raw=true)

The eyeglasses attribute shows the opposite pattern. Under every training configuration, accuracy increases as the share of subjects wearing glasses in the test set grows. This suggests that eyeglass frames, with their hard edges, reflections and occlusion boundaries, make deepfake artefacts easier to detect. The effect is the strongest under 8:2 training, where accuracy at the 1:9 test ratio drops to .683 (EfficientNetV2-S), .658 (InceptionV3) and .628 (Xception), the lowest values in the entire experiment. The resulting swing exceeds 30% for all three architectures, which makes eyeglasses the most volatile attribute examined.

## Makeup

![](experiment_concept_drift/analysis/concept_drift/graphs/trend_comp_metrics_makeup_EfficientNetV2S.png?raw=true)

The makeup attribute leaves detection almost unchanged. Under 2:8 training, EfficientNetV2-S stays between .963 and .979 across the whole test range, a span of only 1.6%. The 8:2 configuration introduces a visible positive slope and a lower starting point, but the swing is still much smaller than for ethnicity or eyeglasses.

## Sex

![](experiment_concept_drift/analysis/concept_drift/graphs/trend_comp_metrics_sex_EfficientNetV2S.png?raw=true)

The sex attribute shows the most nuanced behaviour. Under balanced training, the curve is practically flat (a 1.9% band). Under 2:8 (male-minority) training, a mild downward slope appears as the share of male subjects grows (4.0%). Under 8:2, the direction reverses and the slope becomes positive (6.4%). The three curves cross near the middle of the test axis. This means that which sex is easier to detect is not intrinsic to either group but depends on which group dominated the training.

## Architecture comparison

| Attribute  | Train ratio | EfficientNetV2-S | InceptionV3 | Xception    |
| ---------- | ----------- | ---------------- | ----------- | ----------- |
| Ethnicity  | 2:8         | .774 → .954      | .717 → .950 | .708 → .948 |
|            | 5:5         | .877 → .960      | .832 → .946 | .821 → .947 |
|            | 8:2         | .888 → .902      | .836 → .856 | .842 → .859 |
| Eyeglasses | 2:8         | .839 → .937      | .804 → .929 | .769 → .887 |
|            | 5:5         | .800 → .972      | .743 → .955 | .735 → .951 |
|            | 8:2         | .683 → .963      | .658 → .955 | .628 → .940 |
| Makeup     | 2:8         | .963 → .979      | .923 → .955 | .925 → .964 |
|            | 5:5         | .933 → .987      | .895 → .980 | .891 → .976 |
|            | 8:2         | .845 → .980      | .798 → .967 | .763 → .960 |
| Sex        | 2:8         | .896 → .936      | .856 → .911 | .836 → .886 |
|            | 5:5         | .931 → .950      | .889 → .904 | .909 → .928 |
|            | 8:2         | .886 → .950      | .842 → .921 | .835 → .905 |

The table shows the accuracy range (minimum → maximum over the nine test ratios). A larger range means greater sensitivity to distributional shift. EfficientNetV2-S achieves the highest mean accuracy in all 12 attribute / training-ratio configurations and the lowest standard deviation in most of them. Inter-model differences are statistically significant at the majority of test ratios, and at every test ratio for makeup and sex. However, the advantage is quantitative rather than qualitative: all three architectures follow the same trends.

## Explainability analysis

![](experiment_xai/xai_res/selected_heatmaps/004_frame261_heatmap.png?raw=true)

Accuracy alone cannot tell apart a model that is slightly less confident about the right facial cues from one that has stopped looking at the face. For that reason, Grad-CAM++ heatmaps were generated for EfficientNetV2-S across all training configurations.

The analysis reveals a consistent pattern: distributional mismatch redirects the model's attention away from the face toward irrelevant regions. In particular, we can observe that:

- for ethnicity, a model trained on Asian-dominant data spreads its attention into the background on White subjects, and the heatmap contracts onto the face as the share of White subjects in training increases (the reverse holds for Asian subjects),
- for sex, female-dominant training makes the model focus on the torso of male subjects, while male-dominant training makes its attention on female subjects diffuse across the whole image,
- for makeup, the heatmaps stay broadly centred on the face in every configuration, which matches the flat accuracy curves.

# Conclusions

The experiments show that sensitivity to distributional shift in deepfake detection is not a single problem but depends strongly on the attribute:

- **Eyeglasses** induce accuracy swings above 30 percentage points under extreme imbalance,
- **Ethnicity** causes steep, monotonic degradation under skewed training,
- **Sex** shows a reversible crossing pattern governed by the training composition,
- **Makeup** leaves detection nearly invariant.

A uniform diversity requirement for every attribute would therefore be wasteful for some (makeup) and insufficient for others (eyeglasses). The ranking gives an empirical basis for deciding which dimensions of diversity need strict attention when the annotation budget is limited.

**Balanced (5:5) training** narrowed the gap between best-case and worst-case test performance for every attribute and every architecture. It requires no architectural changes, no debiasing algorithm and no annotations beyond the attribute labels, which makes it the most accessible mitigation. Note, however, that it is not always optimal: under White-dominant ethnicity training it trades peak accuracy for a flat, lower plateau.

Finally, aggregate and even per-subgroup accuracy can hide whether a model is right for the right reasons. A model that reaches 85% accuracy by looking at the torso is a riskier system than one that reaches the same accuracy by looking at the face less precisely. Spatial explainability should therefore be a routine part of fairness audits.

# Repository structure

```
experiment_concept_drift/
  prepare_data.ipynb                     # extracts annotated frames from FF++ videos
  concept_drift_experiment_kaggle.ipynb  # trains and evaluates all models (Kaggle)
  concept_drift_data_analysis.ipynb      # aggregates results, runs statistical tests, plots
  analysis/concept_drift/
    tables/                              # accuracy / F1 tables, post-hoc test results
    graphs/                              # accuracy and F1 plots
experiment_xai/
  xai-training-kaggle.ipynb              # trains EfficientNetV2-S models for XAI (Kaggle)
  xai_on_images_performing.ipynb         # generates Grad-CAM++ heatmaps
  xai_res/                               # heatmaps and predictions
results/experiment_concept_drift/        # raw per-run results (res_*.csv) and ROC data (roc_*.csv)
```

# Developer guide

The first step is to install the dependencies. The `requirements_all.txt` file covers the whole pipeline, while `requirements.txt` is enough for the analysis notebook only.

```bash
pip install -r requirements_all.txt
```

Next, download [FaceForensics++ (C23)](https://www.kaggle.com/datasets/xdxd003/ff-c23) and the `A-FF++.csv` file from [DeepFakeAnnotations](https://github.com/xuyingzhongguo/DeepFakeAnnotations). Place them in `experiment_concept_drift/original_data/` like this:

```
original_data/
  A-FF++.csv
  original/*.mp4
  Deepfakes/*.mp4
```

Then run `prepare_data.ipynb`. It extracts the annotated frames into `data/original/` and `data/deepfake/` and writes `data/metadata.csv`, which contains the labels used by all experiments.

The training notebooks are prepared for Kaggle. Upload the `data/` folder as a Kaggle dataset named `deepfakedataset`, so that it is available under `/kaggle/input/deepfakedataset/data/`, and run `concept_drift_experiment_kaggle.ipynb`. The generated `res_*.csv` and `roc_*.csv` files should be placed in `results/experiment_concept_drift/<attribute>/`. The results of the runs described above are already included, so this step can be skipped.

To reproduce the tables, statistical tests and plots, run `concept_drift_data_analysis.ipynb`. It reads the `results/` folder and writes its output to `analysis/concept_drift/`.

Finally, for the explainability analysis, run `xai-training-kaggle.ipynb` on Kaggle and place the saved `.keras` models in `results/experiment_xai/models/`. Then run `xai_on_images_performing.ipynb` locally. Note that this notebook expects the dataset in the `data/` folder at the repository root.
