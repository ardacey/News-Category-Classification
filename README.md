# News Category Classification

This project focuses on multi-class text classification using a dataset of over 200,000 news articles. The goal is to accurately categorize news based on its headline and short description. Two distinct modeling approaches are implemented and compared:

1.  A traditional machine learning model using **TF-IDF** vectorization with **Logistic Regression**.
2.  A deep learning model using pre-trained **GloVe** word embeddings with a **Long Short-Term Memory (LSTM)** network.

The results demonstrate that the LSTM model, which captures sequential context in the text, significantly outperforms the TF-IDF baseline.

## 📊 Dataset

The project uses the **News Category Dataset** available on Kaggle.

-   **Link**: [Kaggle News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
-   **Content**: The dataset contains news headlines and their corresponding categories from the HuffPost, spanning from 2012 to 2022.
-   **Size**: 209,527 articles.
-   **Features Used**: `headline`, `short_description`, and `category`.

## ⚙️ Methodology

The project follows a standard NLP pipeline, from data preparation to model evaluation.

### 1. Data Preparation & Preprocessing

-   **Feature Combination**: The `headline` and `short_description` fields are concatenated into a single text feature.
-   **Text Cleaning**: The text is standardized for modeling through:
    -   Lowercasing all text.
    -   Removing punctuation and non-alphabetic characters.
    -   Tokenizing the text into individual words.
    -   Removing common English stop words.
    -   **Lemmatization**: Reducing words to their base or dictionary form (e.g., "running" becomes "run").
-   **Data Splitting**: The dataset is split into training (80%) and testing (20%) sets, with stratification to maintain the original distribution of categories in both sets.

### 2. Modeling Approaches

Two models were built to compare a classical approach with a deep learning approach.

#### Model 1: TF-IDF with Logistic Regression

A strong baseline model was established using Term Frequency-Inverse Document Frequency (TF-IDF) to represent the text data numerically.
-   **Vectorization**: `TfidfVectorizer` was used to convert the processed text into a matrix of TF-IDF features, considering both unigrams and bigrams (`ngram_range=(1, 2)`) and limiting features to the top 5000.
-   **Classification**: A `LogisticRegression` model was trained on these features.
-   **Hyperparameter Tuning**: `GridSearchCV` was used to find the optimal `C` parameter for the logistic regression model, optimizing for accuracy.

#### Model 2: LSTM with GloVe Embeddings

A more sophisticated deep learning model was built to capture the sequential nature and context of the text.
-   **Tokenization**: A `Tokenizer` from Keras was used to convert text sequences into integer sequences.
-   **Padding**: All sequences were padded to a uniform length (`MAX_SEQUENCE_LENGTH = 40`) to be used as input for the LSTM network.
-   **Word Embeddings**: Pre-trained **GloVe.6B.100d** embeddings were used to initialize the weights of the Keras `Embedding` layer. This allows the model to leverage rich, pre-learned semantic relationships between words. The embedding layer was set to be non-trainable to retain the GloVe knowledge.
-   **Model Architecture**: The neural network consists of:
    1.  An `Embedding` layer (initialized with GloVe).
    2.  `Dropout` layers to prevent overfitting.
    3.  An `LSTM` layer with 128 units to process the sequence.
    4.  `Dense` layers for classification, with a final `softmax` layer for multi-class output.

## 📈 Results

The performance of both models was evaluated on the test set. The LSTM model demonstrated a significant improvement in accuracy and overall F1-score compared to the Logistic Regression baseline.

| Model                         | Test Accuracy | F1-Score (Weighted) |
| ----------------------------- | :-----------: | :-----------------: |
| Logistic Regression (TF-IDF)  |     50%       |        0.53         |
| **LSTM (GloVe)**              |   **63%**     |      **0.61**       |

The training history for the LSTM model shows steady learning and convergence.

![LSTM Training History](https://github.com/user-attachments/assets/53a8c177-3e19-4598-a836-9b16ac6f5b9d)

## 🛠️ Technology Stack

-   **Data Manipulation**: Pandas, NumPy
-   **Text Processing**: NLTK, Scikit-learn
-   **Machine Learning**: Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `GridSearchCV`)
-   **Deep Learning**: TensorFlow, Keras
-   **Plotting**: Matplotlib

## 🚀 How to Run

This project is designed to be run in a Google Colab environment.

1.  **Clone the Repository (Optional)**: You can clone this repository or simply upload the `news.ipynb` notebook to your Colab environment.
2.  **Download the Dataset**:
    -   Download the dataset from the [Kaggle link](https://www.kaggle.com/datasets/rmisra/news-category-dataset).
    -   You will get a file named `News_Category_Dataset_v3.json`. Rename it to `news.json` for convenience.
3.  **Upload to Google Drive**:
    -   Upload the `news.json` file to your Google Drive.
    -   The notebook expects the file to be located at `/content/drive/My Drive/nlp/news.json`. You may need to create the `nlp` folder.
4.  **Open in Colab**: Open the `news.ipynb` notebook in Google Colab.
5.  **Run the Cells**:
    -   When prompted, mount your Google Drive to allow the notebook to access the dataset.
    -   Run all the cells sequentially from top to bottom. The model training steps, especially for the LSTM, will take a significant amount of time.
