# Sentiment Analysis of Product Reviews for E-commerce

A natural language processing pipeline that classifies 568,454 Amazon Fine Food reviews as positive, neutral or negative, and compares two classification models. Group project for ADTA 5320 (Big Data Analytics), University of North Texas, Fall 2025.

[Portfolio case study](https://kiran-portfolio.vercel.app/#sentiment)

**Tools:** Python, pandas, NLTK (stop words, lemmatization), scikit-learn (TF-IDF, Logistic Regression, Multinomial Naive Bayes, pipelines), matplotlib, seaborn, WordCloud
**Data:** [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Stanford SNAP), 568,454 reviews, 1999 to 2012

## Approach

1. **Labeling:** star ratings mapped to sentiment (4-5 positive, 3 neutral, 1-2 negative).
2. **Text cleaning:** lowercasing, removal of URLs, HTML, punctuation and numbers, contraction handling, stop-word removal and lemmatization.
3. **Features:** TF-IDF on unigrams and bigrams (15,000 features), plus review word count and review recency, scaled.
4. **Modeling:** stratified 80/20 train/test split (454,763 / 113,691 reviews); Logistic Regression and Multinomial Naive Bayes.
5. **Evaluation:** accuracy, per-class precision, recall and F1, and macro and weighted F1.

## Results

![Rating distribution](images/sentiment_02_rating_distribution.png)

The classes are heavily imbalanced: 78% of reviews are positive, so a model that always predicts "positive" would already score about 78% accuracy.

![Recall by class](images/sentiment_01_recall_by_class.png)

| Model | Accuracy | Weighted F1 | Macro F1 | Negative recall | Neutral recall |
|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 87.9% | 0.86 | 0.66 | 71% | 19% |
| Multinomial Naive Bayes | 83.9% | 0.80 | 0.52 | 44% | 4% |

**Logistic Regression was selected.** It beats Naive Bayes on every metric that matters for finding unhappy customers: negative recall of 71% versus 44%.

## What the data shows

- The most frequent words in both positive and negative reviews are product words (taste, flavor, coffee, tea, food, dog). Sentiment depends on context, which is why bigrams improve the model.
- Review helpfulness votes have almost no relationship with star rating (correlation of -0.03 to -0.10).

## Limitations and next steps

- **Neutral reviews are poorly detected (19% recall).** Next step: class weighting or resampling, and reporting macro F1 as the headline metric.
- **Duplicate reviews:** the dataset contains identical reviews posted across product variants (several top products share identical average scores). Deduplicating before the split would prevent the same review from appearing in both training and test sets.
- **Dataset path:** the notebook reads `Reviews.csv` from a local path. Download the dataset from Kaggle and update the path to reproduce.

*Group project. Kiran Kuchekar, MS Health Data Analytics, University of North Texas.*
