from house_prediction.lists import comparison_operators, ops, cols_to_drop
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
import numpy as np
import pandas as pd


class FillOtherValues(BaseEstimator, TransformerMixin, OneToOneFeatureMixin):

    def __init__(self, column_name, threshold=0.02):
        self.column_name = column_name
        self.threshold = threshold
        self.NUM_ = None

    def fit(self, X, y=None):

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        self.dict_rare_values_ = {}
        self.NUM_ = int(self.threshold * len(X))

        for col in self.column_name:
            ser = X[col].value_counts()
            rare_list = ser[ser <= self.NUM_].index.tolist()
            if 'Missing' in rare_list:
                rare_list.remove('Missing')

            self.dict_rare_values_[col] = rare_list

        return self


    def transform(self, X, y=None):

        x = X.copy()
        for col in self.column_name:
            x.loc[x[col].isin(self.dict_rare_values_[col]), col] = 'Other'
        return x


class SumColumns(BaseEstimator, TransformerMixin):

    def __init__(self, name_new_column, cols_for_create_new=None, k=None):
        self.name_new_column = name_new_column
        self.cols_for_create_new = cols_for_create_new
        self.k = k

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X, y=None):

        x = X.copy()
        if self.k is None:
            x[self.name_new_column] = x[self.cols_for_create_new].sum(axis=1, numeric_only=True)
        else:
            x[self.name_new_column] = (
                x[self.cols_for_create_new]
                .mul(self.k)
                .sum(axis=1)
            )
        return x

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_

        return np.asarray(
            list(input_features) + [self.name_new_column],
            dtype=object
        )


class BinarizationColumns(BaseEstimator, TransformerMixin):

    def __init__(self, condition, value, name_new_columns=None):
        self.name_new_columns = name_new_columns
        self.condition = condition
        self.feature_names_ = None
        self.value = value

    def fit(self, X, y=None):

        n_cols = X.shape[1]

        if isinstance(self.condition, str):
            self.conditions_ = [self.condition] * n_cols
        else:
            self.conditions_ = list(self.condition)

        if not all(c in comparison_operators for c in self.conditions_):
            raise ValueError(f"Недопустимое условие в {self.conditions_}. Ожидаются: {comparison_operators}")

        if isinstance(self.condition, str) and self.condition in ("in", "not in"):
            self.values_ = [self.value] * n_cols
        elif isinstance(self.value, list):
            self.values_ = self.value
        else:
            self.values_ = [self.value] * n_cols

        if len(self.conditions_) != n_cols or len(self.values_) != n_cols:
            raise ValueError("Длина списков condition и value должна совпадать с числом столбцов в X")

        if self.name_new_columns is not None:
            self.feature_names_ = [self.name_new_columns] if isinstance(self.name_new_columns, str) else self.name_new_columns
            if len(self.feature_names_) != n_cols:
                raise ValueError(
                    f"Количество новых имён ({len(self.feature_names_)}) не совпадает с числом столбцов ({n_cols})"
                )
        else:
            self.feature_names_ = list(X.columns)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X, y=None):
        x = X.copy()

        for col, out_col, cond, val in zip(X.columns, self.feature_names_, self.conditions_, self.values_):
            x[out_col] = ops[cond](x[col], val).astype(int)

            if col != out_col:
                x = x.drop(columns=col)

        return x

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_

        return np.asarray(input_features, dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):

    def __init__(self, old_categories, new_category, column_name):
        self.old_categories = old_categories
        self.new_category = new_category
        self.column_name = column_name

    def fit(self, X, y=None):

        if self.column_name not in X.columns:
            raise ValueError(
                f"Column '{self.column_name}' not found in X"
            )
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        return self

    def transform(self, X):

        x = X.copy()

        old_categories = (
            [self.old_categories]
            if isinstance(self.old_categories, str)
            else self.old_categories
        )

        mapping = {
            category: self.new_category
            for category in old_categories
        }

        x[self.column_name] = x[self.column_name].replace(mapping)

        return x

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return self.feature_names_in_.copy()
        return np.asarray(input_features, dtype=object)


class RareNeighborhoodGrouper(BaseEstimator, TransformerMixin):

    def __init__(
            self,
            name_groups,
            column_name='Neighborhood',
            min_count=70,
    ):
        self.min_count = min_count
        self.name_groups = name_groups
        self.column_name = column_name
        self.mapping = None

    def fit(self, X, y):

        if y is None:
            raise ValueError("Для RareNeighborhoodGrouper необходимо передать y")

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        data = pd.DataFrame({
            self.column_name: X[self.column_name],
            'target': y
        })
        counts_ = X[self.column_name].value_counts()
        rare_neighborhoods_ = counts_[counts_ < self.min_count].index.tolist()
        if not self.name_groups:
            raise ValueError("name_groups не должен быть пустым")
        if len(rare_neighborhoods_) < len(self.name_groups):
            raise ValueError("Редких значений меньше чем количество групп")
        group_x_ = (
            data[data[self.column_name].isin(rare_neighborhoods_)]
            .groupby(self.column_name)['target']
            .median()
        )

        self.mapping = dict(
            zip(group_x_.index, pd.qcut(group_x_, q=len(self.name_groups), labels=self.name_groups).tolist())
        )

        return self

    def transform(self, X, y=None):

        x = X.copy()
        x[self.column_name] = x[self.column_name].replace(self.mapping)
        return x

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return self.feature_names_in_.copy()
        return np.asarray(input_features, dtype=object)


class AgeTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, name_columns_sold_year, name_columns_build_year, name_new_columns):
        self.name_columns_sold_year = name_columns_sold_year
        self.name_columns_build_year = name_columns_build_year
        self.name_new_columns = name_new_columns

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        if not (
            len(self.name_columns_sold_year)
            == len(self.name_columns_build_year)
            == len(self.name_new_columns)
        ):
            raise ValueError("Размерности списков не совпадают")

        return self

    def transform(self, X, y=None):
        x = X.copy()

        for sold_year, build_year, new_column in zip(
                self.name_columns_sold_year,
                self.name_columns_build_year,
                self.name_new_columns
        ):
            list_values = x[build_year].unique().tolist()

            index_zero_values = None
            if 0 in list_values:
                index_zero_values = x[x[build_year] == 0].index.tolist()
            x[new_column] = x[sold_year] - x[build_year]
            if index_zero_values is not None:
                x.loc[index_zero_values, new_column] = 0
        return x

    def get_feature_names_out(self, input_features=None):

        if input_features is None:
            input_features =  self.feature_names_in_
        return np.append(input_features, self.name_new_columns)


def was_renovated(df):

    df = df.copy()
    df['HasRenovation'] = (df['RepairsAge'] < df['HouseAge']).astype(int)
    return df


def have_garage(df):
    df = df.copy()

    df['HasGarage'] = df['GarageType'].notna().astype(int)
    return df


def encode_cyclical_feature(df, column_name, max_number_of_features=12):
    df = df.copy()

    df[f'{column_name}Sin'] = np.sin(2 * np.pi * df[column_name] / max_number_of_features)
    df[f'{column_name}Cos'] = np.cos(2 * np.pi * df[column_name] / max_number_of_features)

    return df


def drop_cols(df):
    return df.drop(columns=cols_to_drop, errors="ignore")





