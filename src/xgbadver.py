import jsonlines
import matplotlib.pyplot as plt
import json
import pandas as pd
from tqdm import tqdm
import numpy as np
from sklearn import preprocessing
import random
# from sklearn.impute import SimpleImputer
from tqdm import tqdm
import random
from copy import deepcopy
import numpy as np
import json
import catboost as cb
from datetime import datetime
import re
import copy
import pandas as pd
import random
import shap

from DeepHole.code import lgb


def svm(X_train, y_train, X_test, y_test):
    from sklearn.svm import SVC

    params = {
        'C': [64, 128, 256],
        'gamma': [1e-3, 1e-2, 1e-1]
    }
    estimator = SVC(
        C=256,
        gamma=0.1
    )

    clf, best_param1 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)


def LR(X_train, y_train, X_test, y_test):
    from sklearn.linear_model import LogisticRegression as LR
    params = {
        'C': [64, 128, 256],
        'penalty': ['l1', 'l2']
        # 'l2_leaf_reg':range(1,10,2),
        # 'border_count':range(10,100,5)
        # 'ctr_border_count':[50,5,10,20,100,200]
    }
    estimator = LR(C=128, penalty='l1')
    clf, best_param1 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)


def lgboost(train_x, train_y, test_x, test_y):
    objective = "binary"
    metric = "auc"
    num_class = 1
    boost_from_average = True
    '''
    params = {
        'task': 'train',
        'boosting_type': 'gbdt',
        'num_class': num_class,
        'objective': objective,
        'metric': metric,
        'num_leaves': 128,
        'min_data': 40,
        'boost_from_average': boost_from_average,
        'num_threads': 6,
        'feature_fraction': 0.8,
        'bagging_freq': 3,
        'bagging_fraction': 0.9,
        'learning_rate': 0.15,
    }
    print(train_x.shape)
    lgb_train_y = train_y.reshape(-1)
    lgb_test_y = test_y.reshape(-1)
    lgb_train = lgb.Dataset(train_x, lgb_train_y, params=params)
    lgb_eval = lgb.Dataset(test_x, lgb_test_y, reference=lgb_train)
    gbm = lgb.train(params,
                    lgb_train,
                    num_boost_round=100,
                    early_stopping_rounds=20,
                    valid_sets=lgb_eval)

    params = {
        'learning_rate': [0.1,0.12,0.15,0.2,0.3,0.4],
    }


    '''
    params = {  # 'n_estimators': range(50, 200, 10)
        # 'num_leaves' : range(20, 150, 5),
        # 'max_depth': range(3, 8, 1)
        # 'bagging_fraction': [i / 100.0 for i in range(20, 40)],
        # 'bagging_freq': range(1, 10, 1),
        # 'feature_fraction': [i / 100.0 for i in range(40, 60)],
        # 'gamma': [i / 10.0 for i in range(0, 5)]
        # 'seed': range(0,50)
    }
    estimator = lgb.LGBMClassifier(
        objective='binary',
        metric='binary_logloss,auc',
        learning_rate=0.1,
        n_estimators=100,
        num_leaves=128,
        max_depth=6,
        bagging_fraction=0.9,
        bagging_freq=3,
        min_data=40,
        feature_fraction=0.8,
        #        early_stopping_rounds=20,
        num_thread=6
    )

    clf, best_param1 = grid_search_cv(train_x, train_y, estimator, params)
    print("Training Results:")
    predict(train_x, train_y, clf)
    print("Testing Results:")
    predict(test_x, test_y, clf)
    params = {  # 'n_estimators': range(50, 200, 10)
        'num_leaves': range(20, 150, 10),
        # 'max_depth': range(3, 8, 1)
        # 'bagging_fraction': [i / 100.0 for i in range(20, 40)],
        # 'bagging_freq': range(1, 10, 1),
        # 'feature_fraction': [i / 100.0 for i in range(40, 60)],
        # 'gamma': [i / 10.0 for i in range(0, 5)]
        # 'seed': range(0,50)
    }
    estimator = lgb.LGBMClassifier(
        objective='binary',
        metric='binary_logloss,auc',
        learning_rate=0.05,
        # n_estimators=222,
        num_leaves=55,
        max_depth=7,
        bagging_fraction=0.37,
        bagging_freq=2,
        feature_fraction=0.44,
        gamma=0,
        seed=11,
        n_estimators=best_param1['n_estimators']
    )

    clf, best_param2 = grid_search_cv(train_x, train_y, estimator, params)
    print("Training Results:")
    predict(train_x, train_y, clf)
    print("Testing Results:")
    predict(test_x, test_y, clf)

    params = {  # 'n_estimators': range(50, 200, 10)
        # 'num_leaves' : range(20, 150, 10),
        'max_depth': range(3, 8, 1)
        # 'bagging_fraction': [i / 100.0 for i in range(20, 40)],
        # 'bagging_freq': range(1, 10, 1),
        # 'feature_fraction': [i / 100.0 for i in range(40, 60)],
        # 'gamma': [i / 10.0 for i in range(0, 5)]
        # 'seed': range(0,50)
    }
    estimator = lgb.LGBMClassifier(
        objective='binary',
        metric='binary_logloss,auc',
        learning_rate=0.05,
        # n_estimators=222,
        num_leaves=55,
        # max_depth=7,
        bagging_fraction=0.37,
        bagging_freq=2,
        feature_fraction=0.44,
        gamma=0,
        seed=11,
        n_estimators=best_param1['n_estimators'],
        max_depth=best_param2['num_leaves']
    )

    clf, best_param3 = grid_search_cv(train_x, train_y, estimator, params)
    print("Training Results:")
    predict(train_x, train_y, clf)
    print("Testing Results:")
    predict(test_x, test_y, clf)

    '''
    params = {'depth': range(6, 12, 1)}
    print("Round 2:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        learning_rate=best_param1['learning_rate'],
        verbose=False)
    clf,best_param2 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)


    params = {'iterations': range(100, 200, 25),}
    print("Round 3:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        verbose=False
    )
    clf,best_param3 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)


    params = {'one_hot_max_size': range(1,8,1)}
    print("Round4 :---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        iterations=best_param3['iterations'],
        verbose=False
    )
    clf,best_param4 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)

    params = {'l2_leaf_reg': range(0,20,1)}
    print("Round 5:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        iterations=best_param3['iterations'],
        one_hot_max_size=best_param4['one_hot_max_size'],
        verbose=False
    )
    clf,best_param5 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)

    params = {'border_count':range(100,130,5)}
    print("Round 6:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        iterations=best_param3['iterations'],
        one_hot_max_size=best_param4['one_hot_max_size'],
        l2_leaf_reg=best_param5['l2_leaf_reg'],
        verbose=False
    )
    clf,best_param6 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)

    params = {'ctr_border_count':range(10,100,10)}
    print("Round 7:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        iterations=best_param3['iterations'],
        one_hot_max_size=best_param4['one_hot_max_size'],
        l2_leaf_reg=best_param5['l2_leaf_reg'],
        border_count=best_param6['border_count'],
        verbose=False
    )
    clf,best_param7 = grid_search_cv(X_train, y_train, estimator, params)

    print (best_param1,best_param2,best_param3,best_param4,best_param5,best_param6,best_param7)
    '''
    # print (best_param1)
    # feature_importance(clf.feature_importances_)
    # save_model(clf, 'cat_model')
    # print("Training Results:")
    # predict(X_train, y_train, clf)
    # print("Testing Results:")
    # predict(X_test, y_test, clf)


# def RF(X_train, y_train, X_test, y_test,  feature_names):
#     from sklearn.ensemble import RandomForestClassifier
#     params = {
#         'max_depth':range(2,8,1),
#         #'min_samples_split':range(2,5,1),
#         'n_estimators':range(10, 200, 20),
#         #'min_samples_leaf':range(1,5,2),
#         'criterion': ['entropy','gini'],
#         'random_state':[1]
#     }
#     print ("---------- RandomForest ---------")
#     estimator = RandomForestClassifier()
#     clf,best_param1 = grid_search_cv(X_train, y_train,  estimator, params)
#     print_feature_importance(clf.feature_importances_, feature_names)
#     # save_model(clf, 'cat_model')
#     print(best_param1)
#     print("Training Results:")
#     y_pred = clf.predict_proba(X_test).transpose()[1]
#     evaluation(y_test, y_pred)
#
# def DT(X_train, y_train, X_test, y_test,  feature_names):
#     from sklearn import tree
#
#     params = {
#     'max_depth' : range(2,8),
#     'min_samples_split' : [i/100.0 for i in range(1,20,2)],
#     #'min_samples_leaf' : [i/100.0 for i in range(1,5)],
#     #'max_features' : ['auto'], #If “auto”, then max_features=sqrt(n_features).
#     'random_state' : [1]
#     }
#     estimator = tree.DecisionTreeClassifier()
#     print ("---------- Decision Tree ---------")
#     clf,best_param1 = grid_search_cv(X_train, y_train,  estimator, params)
#     print(best_param1)
#     print_feature_importance(clf.feature_importances_, feature_names)
#     # save_model(clf, 'cat_model')
#     print("Training Results:")
#     y_pred = clf.predict_proba(X_test).transpose()[1]
#     evaluation(y_test, y_pred)
# import matplotlib as mpl


def RF(X_train, y_train, X_test, y_test, feature_names, depth):
    from sklearn.ensemble import RandomForestClassifier
    params = {
        'max_depth': [depth],
        # 'min_samples_split':range(2,5,1),
        'n_estimators': [170],
        # 'min_samples_leaf':range(1,5,2),
        'criterion': ['entropy', 'gini'],
        'random_state': [1]
    }
    print("---------- RandomForest ---------")
    estimator = RandomForestClassifier()
    clf, best_param1 = grid_search_cv(X_train, y_train, estimator, params)
    print_feature_importance(clf.feature_importances_, feature_names)
    # save_model(clf, 'cat_model')
    print(best_param1)
    print("Training Results:")
    y_pred = clf.predict_proba(X_test).transpose()[1]
    evaluation(y_test, y_pred)


def DT(X_train, y_train, X_test, y_test, feature_names, depth):
    from sklearn import tree

    params = {
        'max_depth': [depth],
        'min_samples_split': [0.03],
        # 'min_samples_leaf' : [i/100.0 for i in range(1,5)],
        # 'max_features' : ['auto'], #If “auto”, then max_features=sqrt(n_features).
        'random_state': [1]
    }
    estimator = tree.DecisionTreeClassifier()
    print("---------- Decision Tree ---------")
    clf, best_param1 = grid_search_cv(X_train, y_train, estimator, params)
    print(best_param1)
    # print_feature_importance(clf.feature_importances_, feature_names)
    # save_model(clf, 'cat_model')
    print("Training Results:")
    y_pred = clf.predict_proba(X_test).transpose()[1]
    evaluation(y_test, y_pred)


import matplotlib as mpl

# 设置全局字体为Times New Roman
mpl.rcParams['font.family'] = 'Times New Roman'


def plot_shap_values(features, shap_values):
    # 将特征和SHAP值一起排序
    # features, shap_values = zip(*sorted(zip(features, shap_values), key=lambda x: x[1], reverse=True))
    sorted_pairs = sorted(zip(features, shap_values), key=lambda x: x[1], reverse=True)

    # 只取排序后的前15个特征和SHAP值
    features, shap_values = zip(*sorted_pairs[:15])
    # 创建图表
    plt.figure(figsize=(12, 8))  # 设置图表大小
    bars = plt.bar(features, shap_values, color='brown')  # 创建条形图

    # 设置横坐标标签倾斜
    plt.xticks(rotation=45, ha="right", fontsize=20)  # 倾斜45度，右对齐
    plt.ylabel('Mean SHAP Value', fontsize=20)
    plt.tick_params(axis='y', labelsize=20)
    # 添加文本标签
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval, round(yval, 2), va='bottom', fontsize=16)  # va: 垂直对齐

    plt.tight_layout()
    plt.savefig("shap_values_chart.eps", format='eps', bbox_inches='tight')  # 自动调整子图参数, 使之填充整个图表区域
    plt.show()


# def catboost(X_train, y_train, X_test, y_test,  feature_names, learningrate):
#     #params={}
#     #estimator=cb.CatBoostClassifier(iterations=125, learning_rate=0.1,depth= 6,l2_leaf_reg= 2, border_count=50)
#
#     #clf,best_param1 = grid_search_cv(X_train, y_train,  estimator, params)
#     #print("Training Results:")
#     #predict(X_train, y_train, clf)
#     #print("Testing Results:")
#     #predict(X_test, y_test, clf)
#
#     params = {
#         'iterations': range(100,135,5),
#         'learning_rate': [ 1e-3, 1e-2, 1e-1,2e-1],
#         # 'l2_leaf_reg': range(0,20,1),
#         # 'border_count':range(100,130,5),
#         # 'ctr_border_count':range(10,100,10)
#         # 'one_hot_max_size': range(1,6,1)
#
#     }
#     print("---------------catboost----------------")
#     estimator = cb.CatBoostClassifier(
#         #  depth=6,
#         #  iterations=125,
#         #  learning_rate=0.1,
#         #  l2_leaf_reg=3,
#         #  border_count=128,
#         #  one_hot_max_size=3,
#         # # custom_metric='AUC',
#         # # n_jobs=-1,
#         # verbose=False,
#         # random_state=42
#         depth=6,
#         iterations=900,
#         learning_rate=learningrate,
#         l2_leaf_reg=8,
#         border_count=122,
#         one_hot_max_size=3,
#         custom_metric='AUC',
#         # n_jobs=-1,
#         verbose=False
#     )
#
#     clf,best_param1 = grid_search_cv(X_train, y_train,  estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#     print_feature_importance(clf.feature_importances_, feature_names)
#     explainer = shap.Explainer(clf)
#     shap_values = explainer(X_train)
#     shap_values.feature_names=['Number of reviews','Age of the account','useful','funny','cool','if "elite" user','Avg. stars of published reivews','compliment_hot','compliment_more','compliment_profile','compliment_cute','compliment_list','compliment_note','compliment_thank you',"compliment_you're cool","compliment_you're funny",'compliment_write',
#               'compliment_great photo','Entropy of reviewed venues','Sequential analysis output']
#     # shap.plots.bar(shap_values, show=True, max_display=20)
#     # plt.tight_layout()
#     print('+++++++++++++++++++++++')
#     plot_shap_values(shap_values.feature_names, np.abs(shap_values.values).mean(axis=0))
#     print('+++++++++++++++++++++++')
#     for i in range(len(shap_values.feature_names)):
#         print(shap_values.feature_names[i],np.abs(shap_values.values.T[i]).mean())
#     plt.savefig('catboost.png')
#     plt.clf()
#     return
#
#     '''
#     params = {'depth': range(3, 10, 1)}
#     print("Round 2:---------------catboost----------------")
#     estimator = cb.CatBoostClassifier(
#         learning_rate=best_param1['learning_rate'],
#         iterations=best_param1['iterations'],
#         verbose=False)
#     clf,best_param2 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#
#
#     params = {'iterations': range(900, 1100, 25),}
#     print("Round 3:---------------catboost----------------")
#     estimator = cb.CatBoostClassifier(
#         depth=best_param2['depth'],
#         learning_rate=best_param1['learning_rate'],
#         verbose=False
#     )
#     clf,best_param3 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#
#
#     params = {'one_hot_max_size': range(1,8,1)}
#     print("Round4 :---------------catboost----------------")
#     estimator = cb.CatBoostClassifier(
#         depth=best_param2['depth'],
#         learning_rate=best_param1['learning_rate'],
#         iterations=best_param3['iterations'],
#         verbose=False
#     )
#     clf,best_param4 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#     '''
#     params = {'l2_leaf_reg': range(0,10,1),'border_count':range(45,70,5)}
#     print("Round 5:---------------catboost----------------")
#     estimator = cb.CatBoostClassifier(
#         depth=best_param1['depth'],
#         learning_rate=best_param1['learning_rate'],
#         iterations=best_param1['iterations'],
#         #one_hot_max_size=best_param4['one_hot_max_size'],
#         verbose=False
#     )
#     clf,best_param5 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#     '''
#     params = {'border_count':range(85,115,5)}
#     print("Round 6:---------------catboost----------------")
#     estimator = cb.CatBoostClassifier(
#         depth=best_param2['depth'],
#         learning_rate=best_param1['learning_rate'],
#         iterations=best_param3['iterations'],
#         one_hot_max_size=best_param4['one_hot_max_size'],
#         l2_leaf_reg=best_param5['l2_leaf_reg'],
#         verbose=False
#     )
#     clf,best_param6 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#
#     params = {'ctr_border_count':range(10,100,10)}
#     print("Round 7:---------------catboost----------------")
#     estimator = cb.CatBoostClassifier(
#         depth=best_param2['depth'],
#         learning_rate=best_param1['learning_rate'],
#         iterations=best_param3['iterations'],
#         one_hot_max_size=best_param4['one_hot_max_size'],
#         l2_leaf_reg=best_param5['l2_leaf_reg'],
#         border_count=best_param6['border_count'],
#         verbose=False
#     )
#     clf,best_param7 = grid_search_cv(X_train, y_train, estimator, params)
#     '''
#     print (best_param1,best_param5)
#
#     print_feature_importance(clf.feature_importances_, feature_names)
#     # save_model(clf, 'cat_model')
#     print("Training Results:")
#     y_pred = clf.predict(X_test)
#     evaluation(y_test, y_pred)

def catboost(X_train, y_train, X_test, y_test, feature_names, learningrate):
    # params={}
    # estimator=cb.CatBoostClassifier(iterations=125, learning_rate=0.1,depth= 6,l2_leaf_reg= 2, border_count=50)

    # clf,best_param1 = grid_search_cv(X_train, y_train,  estimator, params)
    # print("Training Results:")
    # predict(X_train, y_train, clf)
    # print("Testing Results:")
    # predict(X_test, y_test, clf)

    params = {
        'iterations': [900],
        'learning_rate': [0.01],

        # 'l2_leaf_reg': range(0,20,1),
        # 'border_count':range(100,130,5),
        # 'ctr_border_count':range(10,100,10)
        # 'one_hot_max_size': range(1,6,1)

    }
    print("---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        #  depth=6,
        #  iterations=125,
        #  learning_rate=0.1,
        #  l2_leaf_reg=3,
        #  border_count=128,
        #  one_hot_max_size=3,
        # # custom_metric='AUC',
        # # n_jobs=-1,
        # verbose=False,
        # random_state=42
        depth=9,
        # iterations=900,
        l2_leaf_reg=8,
        border_count=128,
        one_hot_max_size=3,
        custom_metric='AUC',
        # n_jobs=-1,
        verbose=False
    )

    clf, best_param1 = grid_search_cv(X_train, y_train, estimator, params)
    # print("Training Results:")
    # predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)
    # print_feature_importance(clf.feature_importances_, feature_names)
    # explainer = shap.Explainer(clf)
    # shap_values = explainer(X_train)
    # shap_values.feature_names = ['Number of reviews', 'Age of the account', 'useful', 'funny', 'cool',
    #                              'if "elite" user', 'Avg. stars of published reivews', 'compliment_hot',
    #                              'compliment_more', 'compliment_profile', 'compliment_cute', 'compliment_list',
    #                              'compliment_note', 'compliment_thank you', "compliment_you're cool",
    #                              "compliment_you're funny", 'compliment_write',
    #                              'compliment_great photo', 'Entropy of reviewed venues', 'Sequential analysis output']
    # # shap.plots.bar(shap_values, show=True, max_display=20)
    # # plt.tight_layout()
    # print('+++++++++++++++++++++++')
    # plot_shap_values(shap_values.feature_names, np.abs(shap_values.values).mean(axis=0))
    # print('+++++++++++++++++++++++')
    # for i in range(len(shap_values.feature_names)):
    #     print(shap_values.feature_names[i], np.abs(shap_values.values.T[i]).mean())
    # plt.savefig('catboost.png')
    # plt.clf()
    # return

    '''
    params = {'depth': range(3, 10, 1)}
    print("Round 2:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        learning_rate=best_param1['learning_rate'],
        iterations=best_param1['iterations'],
        verbose=False)
    clf,best_param2 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)


    params = {'iterations': range(900, 1100, 25),}
    print("Round 3:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        verbose=False
    )
    clf,best_param3 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)


    params = {'one_hot_max_size': range(1,8,1)}
    print("Round4 :---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        iterations=best_param3['iterations'],
        verbose=False
    )
    clf,best_param4 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)
    '''
    # params = {'l2_leaf_reg': range(0, 10, 1), 'border_count': range(45, 70, 5)}
    # print("Round 5:---------------catboost----------------")
    # estimator = cb.CatBoostClassifier(
    #     depth=best_param1['depth'],
    #     learning_rate=best_param1['learning_rate'],
    #     iterations=best_param1['iterations'],
    #     # one_hot_max_size=best_param4['one_hot_max_size'],
    #     verbose=False
    # )
    # clf, best_param5 = grid_search_cv(X_train, y_train, estimator, params)
    # print("Training Results:")
    # predict(X_train, y_train, clf)
    # print("Testing Results:")
    # predict(X_test, y_test, clf)
    '''
    params = {'border_count':range(85,115,5)}
    print("Round 6:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        iterations=best_param3['iterations'],
        one_hot_max_size=best_param4['one_hot_max_size'],
        l2_leaf_reg=best_param5['l2_leaf_reg'],
        verbose=False
    )
    clf,best_param6 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)

    params = {'ctr_border_count':range(10,100,10)}
    print("Round 7:---------------catboost----------------")
    estimator = cb.CatBoostClassifier(
        depth=best_param2['depth'],
        learning_rate=best_param1['learning_rate'],
        iterations=best_param3['iterations'],
        one_hot_max_size=best_param4['one_hot_max_size'],
        l2_leaf_reg=best_param5['l2_leaf_reg'],
        border_count=best_param6['border_count'],
        verbose=False
    )
    clf,best_param7 = grid_search_cv(X_train, y_train, estimator, params)
    '''
    # print(best_param1, best_param5)
    #
    # print_feature_importance(clf.feature_importances_, feature_names)
    # save_model(clf, 'cat_model')
    # print("Training Results:")
    # y_pred = clf.predict(X_test)
    # evaluation(y_test, y_pred)


def XGBoost(X_train, y_train, X_test, y_test, feature_names, learningrate):
    from xgboost.sklearn import XGBClassifier
    params = {
        'learning_rate': [0.03],
        'depth': [learningrate]
        # 'n_estimators': range(50, 200, 10),
        # 'max_depth': range(3,11,1),
        # 'min_child_weight': range(1,20,1),
        # 'gamma': [i/10.0 for i in range(0,10)]
        # 'subsample': [i / 10.0 for i in range(1, 10)],
        # 'colsample_bytree': [i / 10.0 for i in range(1, 10)]
        # 'seed': [0,50]
    }

    print("------------- XGBoost ------------")
    estimator = XGBClassifier(
        # learning_rate=0.01,
        # n_estimators=130,
        max_depth=learningrate,
        min_child_weight=5,
        # gamma=0.7,
        subsample=0.8,
        colsample_bytree=0.9,
        random_state=0
        # scale_pos_weight=1,
        # objective='binary:logistic',
        # seed=0
    )
    clf, best_param1 = grid_search_cv(X_train, y_train, estimator, params)
    print("Training Results:")
    predict(X_train, y_train, clf)
    print("Testing Results:")
    predict(X_test, y_test, clf)
    # print_feature_importance(clf.feature_importances_, feature_names)
    # explainer = shap.Explainer(clf)
    # shap_values = explainer(X_train)
    # shap_values.feature_names=['Number of reviews','Age of the account','useful','funny','cool','if "elite" user','Avg. stars of published reivews','compliment_hot','compliment_more','compliment_profile','compliment_cute','compliment_list','compliment_note','compliment_thank you',"compliment_you're cool","compliment_you're funny",'compliment_write',
    #           'compliment_great photo','Entropy of reviewed venues','Sequential analysis output']
    # shap.plots.bar(shap_values,show=False)
    # plt.tight_layout()
    # for i in range(len(shap_values.feature_names)):
    #     print(shap_values.feature_names[i],np.abs(shap_values.values.T[i]).mean())
    # plt.savefig('xgboost.png')
    # return
    # params = {
    #     # 'learning_rate': [0.1, 0.03, 0.02, 0.01]
    #     # 'n_estimators': range(50, 200, 10),
    #      'max_depth': range(3,11,1),
    #      'min_child_weight': range(1,20,1),
    #     # 'gamma': [i/10.0 for i in range(0,10)]
    #     # 'subsample': [i / 10.0 for i in range(1, 10)],
    #     # 'colsample_bytree': [i / 10.0 for i in range(1, 10)]
    #     # 'seed': [0,50]
    # }
    #
    # print("Round 2:------------- XGBoost ------------")
    # estimator = XGBClassifier(
    #     learning_rate=best_param1['learning_rate'],
    #     #n_estimators=best_param1['n_estimators'],
    #     #max_depth=best_param1['max_depth'],
    #     #min_child_weight=best_params['min_child_weight'],
    #     #gamma=0.7,
    #     #subsample=0.6,
    #     #colsample_bytree=0.4,
    #     # scale_pos_weight=1,
    #     #objective='binary:logistic',
    #     #seed=0
    # )
    # clf,best_param2 = grid_search_cv(X_train, y_train, estimator, params)
    # print("Training Results:")
    # predict(X_train, y_train, clf)
    # print("Testing Results:")
    # predict(X_test, y_test, clf)
    #
    # params = {
    #     # 'learning_rate': [0.1, 0.03, 0.02, 0.01]
    #     # 'n_estimators': range(50, 200, 10),
    #     # 'max_depth': range(3,11,1),
    #     # 'min_child_weight': range(1,20,1),
    #     # 'gamma': [i/10.0 for i in range(0,10)]
    #      'subsample': [i / 10.0 for i in range(1, 10)],
    #      'colsample_bytree': [i / 10.0 for i in range(1, 10)]
    #     # 'seed': [0,50]
    # }
    #
    # print("Round 3:------------- XGBoost ------------")
    # estimator = XGBClassifier(
    #     learning_rate=best_param1['learning_rate'],
    #     #n_estimators=best_param1['n_estimators'],
    #     max_depth=best_param2['max_depth'],
    #     min_child_weight=best_param2['min_child_weight'],
    #     #gamma=0.7,
    #     #subsample=0.6,
    #     #colsample_bytree=0.4,
    #     # scale_pos_weight=1,
    #     #objective='binary:logistic',
    #     #seed=0
    # )
    # clf,best_param3 = grid_search_cv(X_train, y_train, estimator, params)
    # print("Training Results:")
    # predict(X_train, y_train, clf)
    # print("Testing Results:")
    # predict(X_test, y_test, clf)
    #
    # print(best_param1,best_param2,best_param3)
    # print_feature_importance(clf.feature_importances_, feature_names)
    # y_pred = clf.predict(X_test)
    # evaluation(y_test, y_pred)


# def XGBoost(X_train, y_train, X_test, y_test, feature_names):
#     from xgboost.sklearn import XGBClassifier
#     params = {
#          'learning_rate': [ 0.03, 0.02, 0.01],
#         # 'n_estimators': range(50, 200, 10),
#         # 'max_depth': range(3,11,1),
#         # 'min_child_weight': range(1,20,1),
#         # 'gamma': [i/10.0 for i in range(0,10)]
#         # 'subsample': [i / 10.0 for i in range(1, 10)],
#         # 'colsample_bytree': [i / 10.0 for i in range(1, 10)]
#         # 'seed': [0,50]
#     }
#
#     print("------------- XGBoost ------------")
#     estimator = XGBClassifier(
#         #learning_rate=0.01,
#         #n_estimators=130,
#         max_depth=9,
#         min_child_weight=5,
#         #gamma=0.7,
#         subsample=0.8,
#         colsample_bytree=0.9,
#         random_state=0
#         # scale_pos_weight=1,
#         #objective='binary:logistic',
#         #seed=0
#     )
#     clf,best_param1 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#     print_feature_importance(clf.feature_importances_, feature_names)
#     explainer = shap.Explainer(clf)
#     shap_values = explainer(X_train)
#     shap_values.feature_names=['Number of reviews','Age of the account','useful','funny','cool','if "elite" user','Avg. stars of published reivews','compliment_hot','compliment_more','compliment_profile','compliment_cute','compliment_list','compliment_note','compliment_thank you',"compliment_you're cool","compliment_you're funny",'compliment_write',
#               'compliment_great photo','Entropy of reviewed venues','Sequential analysis output']
#     shap.plots.bar(shap_values,show=False)
#     plt.tight_layout()
#     for i in range(len(shap_values.feature_names)):
#         print(shap_values.feature_names[i],np.abs(shap_values.values.T[i]).mean())
#     plt.savefig('xgboost.png')
#     return
#     params = {
#         # 'learning_rate': [0.1, 0.03, 0.02, 0.01]
#         # 'n_estimators': range(50, 200, 10),
#          'max_depth': range(3,11,1),
#          'min_child_weight': range(1,20,1),
#         # 'gamma': [i/10.0 for i in range(0,10)]
#         # 'subsample': [i / 10.0 for i in range(1, 10)],
#         # 'colsample_bytree': [i / 10.0 for i in range(1, 10)]
#         # 'seed': [0,50]
#     }
#
#     print("Round 2:------------- XGBoost ------------")
#     estimator = XGBClassifier(
#         learning_rate=best_param1['learning_rate'],
#         #n_estimators=best_param1['n_estimators'],
#         #max_depth=best_param1['max_depth'],
#         #min_child_weight=best_params['min_child_weight'],
#         #gamma=0.7,
#         #subsample=0.6,
#         #colsample_bytree=0.4,
#         # scale_pos_weight=1,
#         #objective='binary:logistic',
#         #seed=0
#     )
#     clf,best_param2 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#
#     params = {
#         # 'learning_rate': [0.1, 0.03, 0.02, 0.01]
#         # 'n_estimators': range(50, 200, 10),
#         # 'max_depth': range(3,11,1),
#         # 'min_child_weight': range(1,20,1),
#         # 'gamma': [i/10.0 for i in range(0,10)]
#          'subsample': [i / 10.0 for i in range(1, 10)],
#          'colsample_bytree': [i / 10.0 for i in range(1, 10)]
#         # 'seed': [0,50]
#     }
#
#     print("Round 3:------------- XGBoost ------------")
#     estimator = XGBClassifier(
#         learning_rate=best_param1['learning_rate'],
#         #n_estimators=best_param1['n_estimators'],
#         max_depth=best_param2['max_depth'],
#         min_child_weight=best_param2['min_child_weight'],
#         #gamma=0.7,
#         #subsample=0.6,
#         #colsample_bytree=0.4,
#         # scale_pos_weight=1,
#         #objective='binary:logistic',
#         #seed=0
#     )
#     clf,best_param3 = grid_search_cv(X_train, y_train, estimator, params)
#     print("Training Results:")
#     predict(X_train, y_train, clf)
#     print("Testing Results:")
#     predict(X_test, y_test, clf)
#
#     print(best_param1,best_param2,best_param3)
#     print_feature_importance(clf.feature_importances_, feature_names)
#     y_pred = clf.predict(X_test)
#     evaluation(y_test, y_pred)

# def feature_importance(importance):
#     feature = {}
#     feature_name = training_users.get_feature_name()
#     for i in range(len(feature_name)):
#         feature[feature_name[i]] = importance[i]
#
#     feature = sorted(feature.items(), key=lambda x: x[1], reverse=True)
#
#     for i in range(len(feature)):
#         if feature[i][1] > 0:
#             print(feature[i][0], '->', feature[i][1])
#         else:
#             break
import matplotlib.pyplot as plt


# def plot_shap_values(features, shap_values):
#     # 创建一个条形图
#     features, shap_values = zip(*sorted(zip(features, shap_values), key=lambda x: x[1], reverse=True))
#
#     # 创建图表
#     plt.figure(figsize=(12, 8))  # 设置图表大小
#     bars = plt.bar(features, shap_values, color='brown')  # 创建条形图
#
#     # 设置横坐标标签倾斜
#     plt.xticks(rotation=45, ha="right")  # 倾斜45度，右对齐
#     plt.ylabel('Mean SHAP Value')
#
#     # 添加文本标签
#     for bar in bars:
#         yval = bar.get_height()
#         plt.text(bar.get_x() + bar.get_width() / 2, yval, round(yval, 2), va='bottom')  # va: 垂直对齐
#
#     plt.tight_layout()  # 自动调整子图参数, 使之填充整个图表区域
#     plt.show()


def print_feature_importance(importance, feature_names):
    feature = {}
    for i in range(len(feature_names)):
        feature[feature_names[i]] = importance[i]

    feature = sorted(feature.items(), key=lambda x: x[1], reverse=True)
    # normalized_importances = importance / importance.sum()
    # plot_shap_values(feature_names, normalized_importances)

    for i in range(len(feature)):
        if feature[i][1] > 0:
            print(feature[i][0], '->', feature[i][1])
        else:
            break


import shap


def grid_search_cv(X_train, y_train, estimator, params, cv=3, scoring='roc_auc'):
    from sklearn.model_selection import GridSearchCV
    grid = GridSearchCV(estimator, params, cv=cv, scoring=scoring, n_jobs=-1)
    grid.fit(X_train, y_train)
    # explainer = shap.TreeExplainer(grid.best_estimator_)
    # shap_values = explainer.shap_values(X_train)
    print('The parameters of the best model are: ')
    print("best parameters:", grid.best_params_, "best score:", grid.best_score_)
    return grid.best_estimator_, grid.best_params_


def evaluation(y_true, y_pred):
    from sklearn import metrics
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_pred)
    print(metrics.auc(fpr, tpr))
    y_pred = y_pred.round()
    print("ACC:", metrics.accuracy_score(y_true, y_pred))
    print("AUC:", metrics.roc_auc_score(y_true, y_pred))
    print(metrics.classification_report(y_true, y_pred, digits=4))


def predict(X, y, clf):
    pred = clf.predict_proba(X).transpose()[1]
    evaluation(y, pred)
def modify_labels(train_x, train_y, platform, modify_ratio=0.1):
    """
    Modify labels for specific features in Yelp and Foursquare datasets.

    Args:
    train_x: list of input features
    train_y: list of labels (0 or 1)
    platform: platform type ('Yelp' or 'Foursquare')
    modify_ratio: ratio of labels to modify (default is 0.1)

    Returns:
    Modified train_x with adjusted features
    """
    # Convert to numpy arrays for easier manipulation
    train_x = np.array(train_x)
    train_y = np.array(train_y)

    # Identify the indices of the users with label 1
    label_1_indices = np.where(train_y == 1)[0]

    # If no label 1 users, return the data unchanged
    if len(label_1_indices) == 0:
        return train_x, train_y

    # Calculate the mean values for the features we want to modify
    if platform == 'Yelp':
        # Yelp-specific features to modify: 'review_count' and 'average_stars'
        feature_indices = [0, 6]  # Last two features
    elif platform == 'Foursquare':
        # Foursquare-specific features to modify: 'tipsCount' and 'checkinCount'
        feature_indices = [5, 9]  # 4th and 3rd last features
    else:
        raise ValueError("Platform must be 'Yelp' or 'Foursquare'")

    # Calculate the mean of the selected features for label 1 users
    mean_values = np.mean(train_x[label_1_indices][:, feature_indices], axis=0)

    # Shuffle the data
    data = list(zip(train_x, train_y))
    random.shuffle(data)
    train_x[:], train_y[:] = zip(*data)

    # Determine how many users to modify
    num_to_modify = int(len(train_x) * modify_ratio)

    # Select random indices to modify
    modify_indices = random.sample(range(len(train_x)), num_to_modify)

    # Modify the selected features for the chosen users
    for idx in modify_indices:
        if platform == 'Yelp':
            train_x[idx, feature_indices[0]] = mean_values[0]  # Modify 'review_count'
            train_x[idx, feature_indices[1]] = mean_values[1]  # Modify 'average_stars'
        elif platform == 'Foursquare':
            train_x[idx, feature_indices[0]] = mean_values[0]  # Modify 'tipsCount'
            train_x[idx, feature_indices[1]] = mean_values[1]  # Modify 'checkinCount'

    return train_x.tolist(), train_y.tolist()

def main():
    random.seed(42)
    train_x = []
    test_x = []
    train_y = []
    test_y = []
    train = []
    test = []
    rawid2pooling = {}
    # with open(
    #         'D:\DeepHole\DeepHole\DeepHole\yelp_data\\res\\res_constraint\LSTMn32.use_attTrue.max_grad_norm20.0_num_heads8\\res.txt',
    #         'r') as rf:
    #     pool = json.load(rf)
    #     for i in range(len(pool['y_pred'])):
    #         rawid2pooling[pool['raw_id_list'][i]] = pool['y_pred'][i]
    # print(len(rawid2pooling))
    # all_p = {}
    # all_t = {}
    # with open('train_wordlevel_constraint.json', 'r') as rf:
    #     for user in jsonlines.Reader(rf):
    #         train_y.append(user['label'])
    #         train_x.append(np.concatenate(
    #             [np.array([user['basic_feature'][k] for k in range(len(user['basic_feature'])) if (k != 2 and k != 6)]),
    #              np.array([rawid2pooling[user['raw_id']]]).reshape(-1, )]))
    #         all_p[user['raw_id']] = rawid2pooling[user['raw_id']]
    #         all_t[user['raw_id']] = user['label']
    # with open('test_wordlevel_constraint.json', 'r') as rf:
    #     for user in jsonlines.Reader(rf):
    #         test_y.append(user['label'])
    #         test_x.append(np.concatenate(
    #             [np.array([user['basic_feature'][k] for k in range(len(user['basic_feature'])) if (k != 2 and k != 6)]),
    #              np.array([rawid2pooling[user['raw_id']]]).reshape(-1, )]))
    #         all_p[user['raw_id']] = rawid2pooling[user['raw_id']]
    #         all_t[user['raw_id']] = user['label']
    with open(
            'D:\DeepHole\\new_Yelp\\fsq_constraint\deep\\res_constraint\LSTMn32.use_attTrue.max_grad_norm20.0_num_heads8\\res.txt',
            'r') as rf:
        pool = json.load(rf)
        for i in range(len(pool['y_pred'])):
            rawid2pooling[pool['raw_id_list'][i]] = pool['y_pred'][i]
    print(len(rawid2pooling))
    with open('D:\DeepHole\\new_Yelp\\fsq_constraint\\train_word_level.json', 'r') as rf:
        for user in jsonlines.Reader(rf):
            train_y.append(user['label'])
            train_x.append(np.concatenate(
                [np.array([user['basic_feature'][k] for k in range(len(user['basic_feature'])) if k != 11]),
                 np.array([rawid2pooling[user['raw_id']]]).reshape(-1, )]))
            # train_x.append(
            #     np.array([user['basic_feature'][k] for k in range(len(user['basic_feature'])) if k != 11]))

    with open('D:\DeepHole\\new_Yelp\\fsq_constraint\\test_word_level.json', 'r') as rf:
        for user in jsonlines.Reader(rf):
            test_y.append(user['label'])
            test_x.append(np.concatenate(
                [np.array([user['basic_feature'][k] for k in range(len(user['basic_feature'])) if k != 11]),
                 np.array([rawid2pooling[user['raw_id']]]).reshape(-1, )]))
            # test_x.append(
            #     np.array([user['basic_feature'][k] for k in range(len(user['basic_feature'])) if k != 11]))

    data = list(zip(train_x, train_y))
    # random.shuffle(data)
    train_x[:], train_y[:] = zip(*data)

    train_x, train_y = modify_labels(train_x, train_y, 'Foursquare', modify_ratio=0.30)
    data = list(zip(test_x, test_y))
    # random.shuffle(data)
    test_x[:], test_y[:] = zip(*data)

    test_x = np.array(test_x)
    train_x = np.array(train_x)
    feature_name = ['review_count', 'yelping_since', 'useful', 'funny', 'cool', 'elite', 'average_stars',
                    'compliment_hot', 'compliment_more', 'compliment_profile', 'compliment_cute', 'compliment_list',
                    'compliment_note', 'compliment_plain', 'compliment_cool', 'compliment_funny', 'compliment_write',
                    'compliment_photos', 'category_entropy', 'y_pred']
    from sklearn.feature_selection import SelectKBest
    from sklearn.feature_selection import chi2
    # model1 = SelectKBest(chi2, k=2)  # 选择k个最佳特征
    # model1.fit_transform(train_x, train_y)
    # print(model1.scores_)
    # for i in range(len(feature_name)):
    #     print(feature_name[i], model1.scores_[i], model1.pvalues_[i])

    # print(train_x.shape, test_x.shape)
    scaler = preprocessing.MinMaxScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    test_x = scaler.transform(test_x)

    test_x = np.array(test_x).astype(np.float32)
    train_x = np.array(train_x).astype(np.float32)

    # lgboost(train_x,train_y, test_x, test_y)
    # svm(train_x,train_y, test_x, test_y)
    # LR(train_x,train_y, test_x, test_y)
    feature_name = ['Number of reviews', 'Age of the account', 'useful', 'funny', 'cool', 'if "elite" user',
                    'Avg. stars of published reivews', 'compliment_hot', 'compliment_more', 'compliment_profile',
                    'compliment_cute', 'compliment_list', 'compliment_note', 'compliment_thank you',
                    "compliment_you're cool", "compliment_you're funny", 'compliment_write',
                    'compliment_great photo', 'Entropy of reviewed venues',
                    'Sequential analysis output']  # from sklearn.feature_selection import SelectKBest
    # from sklearn.feature_selection import chi2
    # model1 = SelectKBest(chi2, k=2)#选择k个最佳特征
    # model1.fit_transform(train_x, train_y)
    # print(model1.scores_)
    # for i in range(len(feature_name)):
    #    print(feature_name[i],model1.scores_[i],model1.pvalues_[i])
    catboost(train_x,train_y,test_x,test_y,feature_name, 5)
    # import time
    # learningrate = [1, 0.1, 0.01, 0.001, 0.0001]
    # for lrate in learningrate:
    #     a = time.time()
    #     XGBoost(train_x,train_y,test_x,test_y,feature_name,lrate)
    #     b = time.time()
    #     print(b-a)
    # import time
    # depth = [8]
    # for lrate in depth:
    #     a = time.time()
    #     RF(train_x, train_y, test_x, test_y, feature_name, lrate)
    #     b = time.time()
    #     print(b - a)
    # XGBoost(train_x, train_y, test_x, test_y, feature_name)
    # #train_DEEPGBM_textcnn(args, num_data, bert_data, plot_title, key,train_seqlen,test_seqlen,scaler,trained_gbdt_model=None)
    # RF(train_x,train_y,test_x,test_y,feature_name)
    # DT(train_x,train_y,test_x,test_y,feature_name)


if __name__ == '__main__':
    main()


