import lightgbm as lgb
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


def train_and_predict(X_train, y_df, X_test, n_folds=5):
    groups = y_df['Sampling_Date']
    sgkf = StratifiedGroupKFold(n_splits=n_folds)

    test_total = np.zeros(len(X_test))
    test_ratios = {k: np.zeros(len(X_test)) for k in ['Ratio_Dead','Ratio_Green','Ratio_Clover']}
    test_wa = np.zeros(len(X_test))

    for tr, val in sgkf.split(X_train, y_df['State'], groups):
        X_tr, X_val = X_train[tr], X_train[val]

        wa_clf = LogisticRegression(class_weight='balanced', max_iter=1000)
        wa_clf.fit(X_tr, y_df.iloc[tr]['Is_WA'])
        test_wa += wa_clf.predict_proba(X_test)[:,1] / n_folds

        y_tr = np.log1p(y_df.iloc[tr]['Dry_Total_g'])
        y_val = np.log1p(y_df.iloc[val]['Dry_Total_g'])

        lgbm = lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.02,
            num_leaves=25,
            verbosity=-1
        )
        lgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50)])
        test_total += np.expm1(lgbm.predict(X_test)) / n_folds

        for r in test_ratios:
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_tr, y_df.iloc[tr][r])
            test_ratios[r] += ridge.predict(X_test) / n_folds

    return test_total, test_ratios, test_wa