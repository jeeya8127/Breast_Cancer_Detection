#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 


# In[2]:


from sklearn.datasets import load_breast_cancer
cancer_dataset = load_breast_cancer()


# In[3]:


cancer_dataset


# In[4]:


type(cancer_dataset)


# In[5]:


cancer_dataset.keys()


# In[6]:


cancer_dataset['data']


# In[7]:


type(cancer_dataset['data'])


# In[8]:


cancer_dataset['target']


# In[9]:


cancer_dataset['target_names']


# In[21]:


print(cancer_dataset['DESCR'])


# In[22]:


print(cancer_dataset['feature_names'])


# In[23]:


print(cancer_dataset['filename'])


# In[24]:


cancer_df = pd.DataFrame(np.c_[cancer_dataset['data'],cancer_dataset['target']],
             columns = np.append(cancer_dataset['feature_names'], ['target']))


# In[25]:


cancer_df.to_csv('breast_cancer_dataframe.csv')


# In[26]:


cancer_df.head(6) 


# In[27]:


cancer_df.tail(6) 


# In[28]:


cancer_df.info()


# In[29]:


cancer_df.describe() 


# In[30]:


cancer_df.isnull().sum()


# In[31]:


sns.pairplot(cancer_df, hue = 'target') 


# In[32]:


sns.pairplot(cancer_df, hue = 'target', 
             vars = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness'] ) 


# In[33]:


sns.countplot(cancer_df['target']) 


# In[34]:


plt.figure(figsize = (20,8))
sns.countplot(cancer_df['mean radius']) 


# In[35]:


plt.figure(figsize=(16,9))
sns.heatmap(cancer_df) 


# In[36]:


cancer_df.corr()


# In[37]:


plt.figure(figsize=(20,20))
sns.heatmap(cancer_df.corr(), annot = True, cmap ='coolwarm', linewidths=2)


# In[38]:


cancer_df2 = cancer_df.drop(['target'], axis = 1)
print("The shape of 'cancer_df2' is : ", cancer_df2.shape)


# In[43]:


plt.figure(figsize = (16,5))
ax = sns.barplot(x=cancer_df2.corrwith(cancer_df.target).index, y=cancer_df2.corrwith(cancer_df.target))
ax.tick_params(labelrotation = 90) 


# In[44]:


cancer_df2.corrwith(cancer_df.target).index


# In[45]:


y1 = cancer_df['target'] 
y1.head(6)


# In[48]:


from sklearn.model_selection import train_test_split
X = cancer_df.drop('target', axis=1)  
y = cancer_df['target']                
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state= 5)


# In[49]:


from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train)
X_test_sc = sc.transform(X_test)


# In[50]:


from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


# In[51]:


from sklearn.svm import SVC
svc_classifier = SVC()
svc_classifier.fit(X_train, y_train)
y_pred_scv = svc_classifier.predict(X_test)
accuracy_score(y_test, y_pred_scv)


# In[52]:


svc_classifier2 = SVC()
svc_classifier2.fit(X_train_sc, y_train)
y_pred_svc_sc = svc_classifier2.predict(X_test_sc)
accuracy_score(y_test, y_pred_svc_sc)


# In[54]:


from sklearn.linear_model import LogisticRegression
lr_classifier = LogisticRegression(random_state = 51, penalty = 'l1',solver='liblinear')
lr_classifier.fit(X_train, y_train)
y_pred_lr = lr_classifier.predict(X_test)
accuracy_score(y_test, y_pred_lr)


# In[56]:


lr_classifier2 = LogisticRegression(random_state = 51, penalty = 'l1',solver='liblinear')
lr_classifier2.fit(X_train_sc, y_train)
y_pred_lr_sc = lr_classifier.predict(X_test_sc)
accuracy_score(y_test, y_pred_lr_sc)


# In[57]:


from sklearn.neighbors import KNeighborsClassifier
knn_classifier = KNeighborsClassifier(n_neighbors = 5, metric = 'minkowski', p = 2)
knn_classifier.fit(X_train, y_train)
y_pred_knn = knn_classifier.predict(X_test)
accuracy_score(y_test, y_pred_knn)


# In[58]:


knn_classifier2 = KNeighborsClassifier(n_neighbors = 5, metric = 'minkowski', p = 2)
knn_classifier2.fit(X_train_sc, y_train)
y_pred_knn_sc = knn_classifier.predict(X_test_sc)
accuracy_score(y_test, y_pred_knn_sc)


# In[59]:


from sklearn.naive_bayes import GaussianNB
nb_classifier = GaussianNB()
nb_classifier.fit(X_train, y_train)
y_pred_nb = nb_classifier.predict(X_test)
accuracy_score(y_test, y_pred_nb)


# In[60]:


nb_classifier2 = GaussianNB()
nb_classifier2.fit(X_train_sc, y_train)
y_pred_nb_sc = nb_classifier2.predict(X_test_sc)
accuracy_score(y_test, y_pred_nb_sc)


# In[61]:


from sklearn.tree import DecisionTreeClassifier
dt_classifier = DecisionTreeClassifier(criterion = 'entropy', random_state = 51)
dt_classifier.fit(X_train, y_train)
y_pred_dt = dt_classifier.predict(X_test)
accuracy_score(y_test, y_pred_dt)


# In[62]:


dt_classifier2 = DecisionTreeClassifier(criterion = 'entropy', random_state = 51)
dt_classifier2.fit(X_train_sc, y_train)
y_pred_dt_sc = dt_classifier.predict(X_test_sc)
accuracy_score(y_test, y_pred_dt_sc)


# In[63]:


from sklearn.ensemble import RandomForestClassifier
rf_classifier = RandomForestClassifier(n_estimators = 20, criterion = 'entropy', random_state = 51)
rf_classifier.fit(X_train, y_train)
y_pred_rf = rf_classifier.predict(X_test)
accuracy_score(y_test, y_pred_rf)


# In[64]:


rf_classifier2 = RandomForestClassifier(n_estimators = 20, criterion = 'entropy', random_state = 51)
rf_classifier2.fit(X_train_sc, y_train)
y_pred_rf_sc = rf_classifier.predict(X_test_sc)
accuracy_score(y_test, y_pred_rf_sc)


# In[66]:


from sklearn.ensemble import AdaBoostClassifier
adb_classifier = AdaBoostClassifier(DecisionTreeClassifier(criterion = 'entropy', random_state = 200),
                                    n_estimators=2000,
                                    learning_rate=0.1,
                                    algorithm='SAMME',
                                    random_state=1,)
adb_classifier.fit(X_train, y_train)
y_pred_adb = adb_classifier.predict(X_test)
accuracy_score(y_test, y_pred_adb)


# In[68]:


adb_classifier2 = AdaBoostClassifier(DecisionTreeClassifier(criterion = 'entropy', random_state = 200),
                                    n_estimators=2000,
                                    learning_rate=0.1,
                                    algorithm='SAMME',
                                    random_state=1,)
adb_classifier2.fit(X_train_sc, y_train)
y_pred_adb_sc = adb_classifier2.predict(X_test_sc)
accuracy_score(y_test, y_pred_adb_sc)


# In[74]:


get_ipython().system('pip install xgboost')

from xgboost import XGBClassifier
xgb_classifier = XGBClassifier()
xgb_classifier.fit(X_train, y_train)
y_pred_xgb = xgb_classifier.predict(X_test)
accuracy_score(y_test, y_pred_xgb)


# In[78]:


xgb_classifier2 = XGBClassifier()
xgb_classifier2.fit(X_train_sc, y_train)
y_pred_xgb_sc = xgb_classifier2.predict(X_test_sc)
accuracy_score(y_test, y_pred_xgb_sc)


# In[79]:


params={
 "learning_rate"    : [0.05, 0.10, 0.15, 0.20, 0.25, 0.30 ] ,
 "max_depth"        : [ 3, 4, 5, 6, 8, 10, 12, 15],
 "min_child_weight" : [ 1, 3, 5, 7 ],
 "gamma"            : [ 0.0, 0.1, 0.2 , 0.3, 0.4 ],
 "colsample_bytree" : [ 0.3, 0.4, 0.5 , 0.7 ] 
}


# In[80]:


from sklearn.model_selection import RandomizedSearchCV
random_search = RandomizedSearchCV(xgb_classifier, param_distributions=params, scoring= 'roc_auc', n_jobs= -1, verbose= 3)
random_search.fit(X_train, y_train)


# In[81]:


random_search.best_params_


# In[82]:


random_search.best_estimator_


# In[86]:


# print(X_test.info())  
print(X_test.isnull().sum().sum())


# In[87]:


print(X_test.dtypes)


# In[96]:


xgb_classifier_pt = XGBClassifier(
    n_estimators=100,
    max_depth=15,
    learning_rate=0.1,
    gamma=0.2,
    colsample_bytree=0.4,
    subsample=1,
    verbosity=1,
    use_label_encoder=False,   
    eval_metric='logloss'      
)

xgb_classifier_pt.fit(X_train, y_train)
y_pred_xgb_pt = xgb_classifier_pt.predict(X_test)


# In[90]:


accuracy_score(y_test, y_pred_xgb_pt)


# In[91]:


from sklearn.model_selection import GridSearchCV 
grid_search = GridSearchCV(xgb_classifier, param_grid=params, scoring= 'roc_auc', n_jobs= -1, verbose= 3)
grid_search.fit(X_train, y_train)


# In[92]:


grid_search.best_estimator_


# In[95]:


from xgboost import XGBClassifier

xgb_classifier_pt_gs = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.3,
    gamma=0.0,
    colsample_bytree=0.3,
    subsample=1,
    verbosity=1,
    use_label_encoder=False,   
    eval_metric='logloss'      
)


# In[97]:


cm = confusion_matrix(y_test, y_pred_xgb_pt)
plt.title('Heatmap of Confusion Matrix', fontsize = 15)
sns.heatmap(cm, annot = True)
plt.show()


# In[98]:


print(classification_report(y_test, y_pred_xgb_pt))


# In[99]:


from sklearn.model_selection import cross_val_score
cross_validation = cross_val_score(estimator = xgb_classifier_pt, X = X_train_sc,y = y_train, cv = 10)
print("Cross validation accuracy of XGBoost model = ", cross_validation)
print("\nCross validation mean accuracy of XGBoost model = ", cross_validation.mean())


# In[100]:


import pickle

pickle.dump(xgb_classifier_pt, open('breast_cancer_detector.pickle', 'wb'))

breast_cancer_detector_model = pickle.load(open('breast_cancer_detector.pickle', 'rb'))

y_pred = breast_cancer_detector_model.predict(X_test)

print('Confusion matrix of XGBoost model: \n',confusion_matrix(y_test, y_pred),'\n')

print('Accuracy of XGBoost model = ',accuracy_score(y_test, y_pred))


# In[1]:


get_ipython().system('jupyter nbconvert --to script breast_cancer_detection.ipynb')


# In[ ]:




