import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix,balanced_accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Преобразование TotalCharges в числовой формат и удаление невалидных строк
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# Преобразование бинарных категориальных признаков
binary_mapping = {'No': 0, 'Yes': 1}
df['gender'] = df['gender'].map({'Male': 0, 'Female': 1})
df['Partner'] = df['Partner'].map(binary_mapping)
df['Dependents'] = df['Dependents'].map(binary_mapping)
df['PhoneService'] = df['PhoneService'].map(binary_mapping)
df['PaperlessBilling'] = df['PaperlessBilling'].map(binary_mapping)
df['Churn'] = df['Churn'].map(binary_mapping)

# Применение one-hot encoding для остальных категориальных признаков
categorical_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                    'Contract', 'PaymentMethod']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Удаление столбца с идентификатором клиента
df.drop(['customerID'], axis=1, inplace=True)

# 2. Разделение данных на признаки и целевую переменную
X = df.drop('Churn', axis=1)
y = df['Churn']

# Разделение на обучающую и тестовую выборки (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Построение и обучение модели решающих деревьев
dtree = DecisionTreeClassifier(random_state=42)
dtree.fit(X_train, y_train)

# 4. Предсказание и оценка модели
y_pred = dtree.predict(X_test)

# Рассчёт метрик
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
feature_importances = pd.Series(dtree.feature_importances_, index=X.columns)
print("Ключевые факторы:\n",feature_importances.sort_values(ascending=False))

# Визуализация матрицы ошибок
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.xlabel('Предсказанные значения')
plt.ylabel('Истинные значения')
plt.title('Матрица ошибок')
plt.show()

#5. Визуализация дерева (опционально)
plt.figure(figsize=(20,10), dpi=500)
tree.plot_tree(dtree,
feature_names=X.columns,
class_names=['No Churn', 'Churn'],
filled=True)
plt.savefig("./pics/tree.png",dpi=500)
