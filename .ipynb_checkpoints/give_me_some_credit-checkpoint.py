import pandas as pd

# Прямая ссылка на сырой CSV-файл на GitHub
url = "https://raw.githubusercontent.com/JLZml/Credit-Scoring-Data-Sets/master/3.%20Kaggle/Give%20Me%20Some%20Credit/cs-training.csv"

# Загружаем сразу в DataFrame, отсекая первый ненужный столбец-индекс
train_df = pd.read_csv(url, index_col=0)
print(train_df.shape)  # Должно быть (150000, 11)