import torch
import pandas as pd
import numpy as np
import pytorch_lightning as pl
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import yaml

import statsmodels.api as sm
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter

from scipy.stats import spearmanr, ttest_ind, mannwhitneyu, f_oneway, kruskal
import plotly.graph_objects as go
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from scipy.stats import chi2_contingency, fisher_exact

import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM
import statsmodels.formula.api as smf

import pickle
from sklearn.model_selection import KFold
from sklearn.model_selection import GroupKFold

import plotly.graph_objects as go
import matplotlib.colors as mcolors

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test


#import kaleido  # never used

import plotly.io as pio

import operator
import os
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

from pathlib import Path



''' depricated
class ProteoDataset(Dataset):
    def __init__(self, features, target, age, event, tte):
        self.features = features
        self.target = target
        self.age = age

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'target': torch.tensor(self.target[idx], dtype=torch.float32),
            'age': torch.tensor(self.age[idx], dtype=torch.float32)
        }
'''

class InnerFoldDataModule(pl.LightningDataModule): # for a nested Kfold split
    def __init__(self, train_dataset_outer, train_patient_ID_outer, batch_size, train_dataset_df, train_dataset_feature_cols, num_workers=12,  n_splits=10 , fold=0):
        '''
            train_dataset_outer: entire train set from the outer loop -> will be split in train and val for the inner loop
            train_patient_ID_outer: all patient IDs in the traindataset -> to perform groupedKFold for the inner loop
            batch_size
            n_splits: number of splits for the inner tuning
            fold: the fold in the inner loop that the traindata from the outer loop is supsetted to
        '''
        super().__init__()
        features, target_col, indices = train_dataset_outer.tensors # this is the entire trainset from the outer loop
        self.features = features
        self.target_col = target_col
        
        self.df = train_dataset_df 
        #self.indices = indices # TODO: what do I need indices ?
        self.indices = np.arange(len(self.df)) # new clean index
        self.feature_cols = train_dataset_feature_cols
        
        self.fold = fold
        self.n_splits = n_splits
        self.batch_size = batch_size
        self.patient_ID = train_patient_ID_outer

        self.num_workers = num_workers 


    def prepare_data(self): # nothing to preprare
        self.input_dim = self.features.shape[1]
    
    def setup(self, stage=None):
        if hasattr(self, 'train_dataset') and hasattr(self, 'val_dataset'): 
            return

        #patient_ids = self.patients
        #
        gkf = GroupKFold(n_splits=self.n_splits) # is deterministic


        all_splits = list(gkf.split(self.features, self.target_col, groups=self.patient_ID))
        train_idx, val_idx = all_splits[self.fold] 

        self.train_dataset = torch.utils.data.TensorDataset(
            self.features[train_idx].float(),
            self.target_col[train_idx].float(),
            torch.tensor(self.indices[train_idx], dtype=torch.long) # is not yet tensor
        )
        self.val_dataset = torch.utils.data.TensorDataset(
            self.features[val_idx].float(),
            self.target_col[val_idx].float(),
            torch.tensor(self.indices[val_idx], dtype=torch.long) #is not yet tensor
        )
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

class ProteoDataModule(pl.LightningDataModule):
    def __init__(self, config, n_splits=10, fold=0, limit_rows = None):
        #print(super)
        # config is dictionary
        super().__init__()
        self.config = config
        self.input_dim = None  # Will be set after data preparation

        # read datasets_config
        with open(self.config.get("datasets_config_file"), 'r') as file:
            both_datasets_config  = yaml.safe_load(file)

        self.dataset_name =  self.config.get("dataset_name")
        self.dataset_config =  both_datasets_config.get(self.dataset_name) # extract dictionary from datasets_config which corresponds to the given dataset name.

        data_path   = self.dataset_config.get("file_path") # read dataset file path from datasets_config
        
        resage_path = self.config.get("resage_path") # if resage is already calculculated, it can be loaded here and further downstream anlyses can be performed
        self.df_newresage = None

        if resage_path:
            self.df_newresage = pd.read_csv(resage_path) # TODO how to maneuvre this? do I need this?

        # Check if path is valid 
        if resage_path:
            if os.path.exists(resage_path):
                self.df_newresage = pd.read_csv(resage_path)
            else:
                print(f"Warning: The path '{resage_path}' was provided but the file does not exist.")

        # Adapt configured prediction columns before downstream preparation.
        if self.df_newresage is not None:
            self.df_newresage = self.df_newresage.rename(
                columns=self.config.get("prediction_column_mapping") or {}
            )

        # Load the main data matrix
        self.df = pd.read_csv(data_path)
        self.n_splits = n_splits
        self.fold = fold

        # Apply row limits if specified
        limit_rows = self.config.get("limit_rows")
        if limit_rows:   # Handles None, 0, or False by skipping this block
            self.df = self.df.iloc[:limit_rows]
            
            # Keep the two dataframes synchronized if resage was loaded
            if self.df_newresage is not None:
                self.df_newresage = self.df_newresage.iloc[:limit_rows]

        self.num_workers = self.config.get("num_workers" , 12)

    def classify_columns_catVScont(self, df, exclude_cols=None, max_unique=10, verbose=False):
        
        if exclude_cols is None:
            exclude_cols = []
        
        col_types = {}

        #print(df)
        
        for col in df.columns:
            if col in exclude_cols:
                continue

            if col in ['c008']: #hard coded categorical
                col_types[col] = 'categorical'
                continue
            
            unique_vals = df[col].dropna().unique()
            num_unique = len(unique_vals)
            dtype = df[col].dtype

            if num_unique <= max_unique:
                col_types[col] = 'categorical'
            else:
                col_types[col] = 'continuous'
    
            if verbose:
                print(f"{col}: {col_types[col]} (unique: {num_unique}, dtype: {dtype})")

        return col_types

    def get_clean_variable_lists(self,  classified_vars = {}, excluded = []):
        # Set for fast substraction
        
        continuous_vars = []
        categorical_vars = []
        
        for var, var_type in classified_vars.items():
            if var in excluded:
                continue
            if var_type == 'continuous':
                continuous_vars.append(var)
            elif var_type == 'categorical':
                categorical_vars.append(var)
        
        return continuous_vars, categorical_vars

    def prepare_data(self):
        # original-Index safe before each filtering
        self.orig_index = self.df.index.to_numpy()
        
        cohort_filter = self.config.get('cohort_filter', None)
        cohort_column = self.dataset_config.get('cohort_column', None) # cohort column name defined in datasets_config
        #cohort_column = self.config.get('cohort_column', None)

        if cohort_filter and cohort_column:
            if cohort_column in self.df.columns:
                original_len = len(self.df)
                self.df = self.df[self.df[cohort_column] == cohort_filter] # only keep specified cohort
                print(f"Filtered dataset from {original_len} to {len(self.df)} rows "
                    f"where {cohort_column} == '{cohort_filter}'.")
            else:
                raise ValueError(
                    f"Cohort column '{cohort_column}' not found in data."
                )
        if self.config.get("age_cutoff"):
            old_sample_count = self.df.shape[0]
            age_threshold = self.config.get("age_cutoff")
            age_column = self.dataset_config.get("age_in_years") # talteru or Age_in_years
            self.df = self.df[self.df[age_column] >= age_threshold]
            print(f"filter age in dataset. Keeping ages >={age_threshold}. Keeping {self.df.shape[0]} from {old_sample_count}.")

        # reset index for numpy-Arrays zo 0..N-1
        self.df.reset_index(drop=True, inplace=True)

        # Zielvariable und zugehörige Original-Indices ---
        target_column_name = self.dataset_config.get(self.config.get("target_column"))
        self.target_col = self.df[target_column_name]
        #self.target_col = self.df[self.config['target_column']]
        self.indices    = self.orig_index      # <- define only one time here!
        
        # drop NaN columns if contained in target col and if flag is set in data config
        drop_target_nan = self.dataset_config.get("drop_target_nan", False)
        if drop_target_nan:
            mask_valid = self.target_col.notna()
            old_size = len(self.df)
            self.df = self.df[mask_valid].reset_index(drop=True)
            self.target_col = self.df[target_column_name]
            self.indices = self.indices[mask_valid.values]
            print(f"Dropped {old_size - len(self.df)} rows with NaN in target column '{target_column_name}'. "
                f"Keeping {len(self.df)} samples.")


        #  Feature-Auswahl
        if self.dataset_name != "KORA":
            raise ValueError(f"Unknown publication dataset: {self.dataset_name}")
        feature_cols = [c for c in self.df.columns if c.startswith("tr__") or c.startswith("sp__")]

        rest_cols = self.df.columns.difference(feature_cols).tolist()
        # filter proteins here, because now, features only contains wanted proteins, but rest still does not contain any proteins
        if self.config.get("protein_selection"):
            sel = self.config.get("protein_selection")
            feature_cols = sel
            missing = [p for p in sel if p not in self.df.columns]
            print(f"{len(missing)}/{len(sel)} missing")
            for elem in missing:
                print(elem)
                

        self.rest = self.df[rest_cols] # rest contains all but the protein columns

        # proteomics-matrix
        if self.dataset_name == "KORA":
            prefix_list = ['Index__', 'Omicera']
            suffix_list = ['__DO_NOT_USE', 'S4', 'F4','DO_NOT_USE_LONGITUDINAL']
            remove_cols = [c for c in self.df.columns
                        if any(c.startswith(p) for p in prefix_list)
                        or any(c.endswith(s) for s in suffix_list)]
            remove_cols += [
                'Index_Pre_cleaned','zz_nr_DigiMed_Bayern','cuntdat','talteru','talter',
                'Inventar_ID','Rack_Barcode','Tube_Barcode','Merge_Verweisliste_ID__JA',
                'Verweisliste__Plate_Number__JA','Verweisliste__Position__JA',
                'Verweisliste__Position'
            ]
        else:
            remove_cols = []
        
        features_df = self.df[feature_cols]
        
        self.features = features_df.to_numpy(dtype=float)
        self.feature_cols = feature_cols.copy()

        if self.dataset_name == "KORA":
            # TODO: all_three_df must reflect the filtered features, right?
            # all_three_df contains samples that are in all three cohorts
            zz_ID_long = self.dataset_config.get("patient_ID") # this is "zz_nr_DigiMed_Bayern"
            zz_ID = "zz"
            time_point_column = "Timepoint"


            

            #cohort_column  = self.dataset_config.get("cohort_column") #already set
            all_three_df = self.df[self.df.groupby(zz_ID_long)
                                        [zz_ID_long].transform('count') == 3] # only keep samples, when the participant is in all three Cohorts
            self.all_three_df = (all_three_df.rename(columns={zz_ID_long: zz_ID})
                                                .astype(object))
            self.all_three_df[zz_ID] = self.all_three_df[zz_ID].astype(str)


            if self.df_newresage is not None:

                df_newresage = self.df_newresage.rename(
                    columns={zz_ID_long: zz_ID,cohort_column: time_point_column}
                )
                df_newresage[zz_ID] = df_newresage[zz_ID].astype(str)
                df_newresage['new_resage'] = (
                    df_newresage['prediction'] - df_newresage['target']
                )

            mapping = {'1': 'S4', '2': 'F4', '3': 'FF4'} # map cohort names to 1,2,3
            self.all_three_df[time_point_column] = (
                self.all_three_df[time_point_column].astype(str).map(mapping)
            )

            exclu_cols = pd.Series([zz_ID, cohort_column] + list(self.rest.columns))
            classified = self.classify_columns_catVScont(self.df, exclu_cols)
            self.cont_vars, self.cat_vars = self.get_clean_variable_lists(
                classified, list(feature_cols + remove_cols)
            )

            if self.df_newresage is not None:
                self.all_three_newresage = self.all_three_df.merge(
                    df_newresage[["zz", time_point_column, "new_resage"]],
                    on=["zz", time_point_column],
                    how="left"
                )
                # self.all_three_newresage = self.all_three_df.merge(
                    # df_newresage[["zz", "Timepoint", "new_resage"]],
                    # on=["zz", "Timepoint"],
                    # how="left"
                # )

                self.df_newresage = df_newresage

        # applies to all datasets
        self.input_dim = self.features.shape[1]

            #
        
        id_col = self.df[self.dataset_config.get("patient_ID")].values # id order befor sorting
        time_col = self.df[cohort_column].values 
        sort_idx = np.lexsort((time_col, id_col))

        # Sort data: first by time, then by id
        self.df = self.df.iloc[sort_idx].reset_index(drop=True) # pd
        self.features = self.features[sort_idx] # np
        self.rest = self.rest.iloc[sort_idx].reset_index(drop=True) # pd
        self.target_col = self.target_col.iloc[sort_idx].reset_index(drop=True)
        self.indices = np.arange(len(self.df))  # clean index
        self.patient_ID = self.df[self.dataset_config.get("patient_ID")].values # new properly sorted patient_ID


        # how many samples do we have finally?
        print(f"df shape {self.df.shape}")


    def subset_datamodule_to_cohorts(self, cohort_column_name = "cohort_column"):
        
        cohort_column = self.dataset_config[cohort_column_name]

        subset_to_cohorts = self.config.get("subset_to_cohorts")
        print(f"subset datamodule to {subset_to_cohorts}.")
        self.subsetted_dataset_to = subset_to_cohorts


        # Select rows from the configured examination waves.
        temp_df = self.df[self.df[cohort_column].isin(subset_to_cohorts)]  
        subset_idx = temp_df.index

        # subset all df and arrays
        self.df = self.df.iloc[subset_idx].reset_index(drop=True) # pd
        self.features = self.features[subset_idx] # np
        self.rest = self.rest.iloc[subset_idx].reset_index(drop=True) # pd
        self.target_col = self.target_col.iloc[subset_idx].reset_index(drop=True)
        self.indices = np.arange(len(self.df))  # clean index
        self.patient_ID = self.df[self.dataset_config.get("patient_ID")].values # new properly sorted patient_ID

        print(f"df shape {self.df.shape}")
        print(f"features shape {self.features.shape}")
        print(f"rest shape {self.rest.shape}")
        print(f"target_col shape {self.target_col.shape}")
        print(f"indices shape {self.indices.shape}")
        print(f"patient_ID shape {self.patient_ID.shape}")

    def setup(self, stage=None):
        if hasattr(self, 'train_dataset') and hasattr(self, 'val_dataset'): # TODO: trainset is never set -> change to train_dataset ?
            print("Already has trainset and validation_set")
        #if hasattr(self, 'train_set') and hasattr(self, 'val_set'): # TODO: trainset is never set -> change to train_dataset ?
            return

        patient_ids = self.df[self.dataset_config.get("patient_ID")].values
        #patient_ids = self.df[self.config['zz_column']].values  # pro Zeile der Patient
        #
        gkf = GroupKFold(n_splits=self.n_splits) # is deterministic


        all_splits = list(gkf.split(self.features, self.target_col, groups=patient_ids))
        train_idx, val_idx = all_splits[self.fold]



        self.batch_size = self.config['batch_size']

        self.train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(self.features[train_idx], dtype=torch.float32),
        torch.tensor(self.target_col.values[train_idx], dtype=torch.float32),
        torch.tensor(self.indices[train_idx], dtype=torch.long)
        )
        self.train_idx = train_idx # this is necessary to subset the data further in the inne K-fold loop
        self.train_patient_ID =  [self.patient_ID[i] for i in train_idx]
        self.val_dataset = torch.utils.data.TensorDataset(
        torch.tensor(self.features[val_idx], dtype=torch.float32),
        torch.tensor(self.target_col.values[val_idx], dtype=torch.float32),
        torch.tensor(self.indices[val_idx], dtype=torch.long)
        )


    def set_data_splits(self, train_idx, val_idx, features, targets, indices): 

        targets = targets.to_numpy()
        indices = indices.to_numpy()


        # Save for later access if needed
        self.input_dim = features.shape[1]

        self.train_dataset = torch.utils.data.TensorDataset(
            torch.tensor(features[train_idx], dtype=torch.float32),
            torch.tensor(targets[train_idx], dtype=torch.float32),
            torch.tensor(indices[train_idx], dtype=torch.long) 
        )
        #self.train_idx = train_idx # this is necessary to subset the data further in the inne K-fold loop
        self.train_patient_ID =  [self.patient_ID[i] for i in train_idx]
        self.val_dataset = torch.utils.data.TensorDataset(
            torch.tensor(features[val_idx], dtype=torch.float32),
            torch.tensor(targets[val_idx], dtype=torch.float32),
            torch.tensor(indices[val_idx], dtype=torch.long)    
        )
        self.input_dim = features.shape[1]  # Important for model

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers # default is 12
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers # default is 12
        )
    
    def complete_dm_dataloader_and_dataset(self):
        # Return the complete target wave for the KORA transfer.
        complete_dataset = torch.utils.data.TensorDataset(
            torch.tensor(self.features, dtype=torch.float32),
            torch.tensor(self.target_col.values, dtype=torch.float32),
            torch.tensor(self.indices, dtype=torch.long)    
        )

        dataloader = DataLoader(
            complete_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers # default is 12
        )
        return complete_dataset, dataloader

    #df_KORA, pd.Series(dfGWAS_semci[taltername]), dfGWAS_semci['Residual Age']
    def create_dataframe4RFs(self, df, resage_df, df_KORA_newPV, df_additional = None, classes2labels = None, additional_labels = None, variables_to_drop = []):
        
        #merge df with pred on=['ID', 'Name'], how='inner'
        df = pd.merge(df, resage_df[['target', 'prediction' ,'zz_nr_DigiMed_Bayern', 'Cohort']] ,  on=['zz_nr_DigiMed_Bayern','Cohort'], how = 'inner')

        df["LDL > 130"] = np.where(
            df["l_ldla"].isna(),
            np.nan,
            (df["l_ldla"] > 130).astype(float),
            )           


        df["Diabetes"] = np.where(
            df["l_hbavn"].isna(),
            np.nan,
            (df["l_hbavn"] > 48).astype(float),
        )

        df["HbA1c > 48"] = np.where(
            df["l_hbavn"].isna(),
            np.nan,
            (df["l_hbavn"] > 48).astype(float),
        )

       # df = pd.merge(df, df_additional, on=['zz_nr_DigiMed_Bayern'], how = 'inner')
        if classes2labels == None:
            classes2labels = {
            'Sex (male)': [[1], 'csex' ],
            'Chron. Age': [['k'],'talteru'],
            'Timepoint': [['k'],'Timepoint'],
            'eGFR': [['k'],'tgfr_ckd_crcc', 'ml/min/1.73 m2'],
            'Ever smoking': [[1,2,3],'tcigreg_sf'],
            'BMI': [['k'],'tbmi'],
            'Hypertension': [[1],'thyact'],
             
            'Physical activity': [[1],'tphys'],
            'zz': [['k'], 'zz_nr_DigiMed_Bayern'],

            'LDL > 130': [[1], 'LDL > 130'],
            'HbA1c > 48': [[1], 'HbA1c > 48'],
            'Diabetes': [[1], 'Diabetes'],
            'MI_time': [['k'], 'mi_time_16__Only_S4'],
            'MI': [[1], 'inz_mi_16__Only_S4'],
            'Diabetes_time': [['k'], 'dm_time_16__Only_S4'],
            'Diabetes_mellitus': [[1], 'inz_dm_16__Only_S4'],
            'Stroke_time': [['k'], 'apo_time_16__Only_S4'],
            'Stroke': [[1], 'inz_apo_16__Only_S4'],
            }

        df_alter = df.copy()
        classes4model = {}

        print(variables_to_drop)
        classes2labels = {key: value for key, value in classes2labels.items() if key not in variables_to_drop}
        print(classes2labels.keys())


        resage = df_alter['prediction'] - df_alter['target']
        #resage = replace_list_by_content(res_ages)
        
        #test
        test = df_alter['talteru'] - df_alter['target']
   #     print(test.value_counts())
        
        #get the indices for every class of the variable
        
        for key in classes2labels:

            selected_categories = classes2labels[key][0]
            source_column = classes2labels[key][1]

            if isinstance(selected_categories[0], str):
                values = df_alter.loc[
                    resage.index,
                    source_column,
                ]

                classes4model[key] = values.fillna(
                    values.median()
                )


        # Create binary variables while preserving missing source values.
        for key in classes2labels:

            selected_categories = classes2labels[key][0]
            source_column = classes2labels[key][1]

            # Continuous variables are handled in the previous loop.
            if isinstance(selected_categories[0], str):
                continue
            
            source_values = df_alter[source_column]

            # Start with NA so missing source values remain missing.
            result_series = pd.Series(
                np.nan,
                index=df_alter.index,
                dtype=float,
            )

            # Observed values that are not part of the selected categories
            # belong to the reference group.
            observed_mask = source_values.notna()
            result_series.loc[observed_mask] = 0.0

            # Selected categories define the positive group.
            positive_mask = source_values.isin(
                selected_categories
            )
            result_series.loc[positive_mask] = 1.0

            classes4model[key] = result_series


        
        self.classes2labels = classes2labels
        
        KORA_01 = pd.DataFrame(classes4model).copy()
        KORA_01['res_age'] = resage#res_ages.copy()
        
        self.surv_surv = KORA_01.merge(
        df_KORA_newPV[[
        't_all_21',        # event indicator: 1 if died before 21-year follow-up (all-cause), 0 if censored/alive
        't_time_s4_21',
        't_time_f4_21',
        't_time_ff4_21'
            ]],
        left_on='zz',
        right_index=True,
        how='left'
        )
        
        #surv_surv[].rename(columns={'Chron. Age': "Chron Age"})
        
        # 2) map Timepoint → the correct time-column
        time_map = {
        1: 't_time_s4_21',
        2: 't_time_f4_21',
        3: 't_time_ff4_21'
        }
        
        self.surv_surv['time_to_event'] = self.surv_surv.apply(
        lambda row: row[time_map[row['Timepoint']]],
        axis=1
        )
        
        # 3) pull in the event indicator
        self.surv_surv['event'] = self.surv_surv['t_all_21']
        
        # 4) (optional) drop rows where we still have no follow-up info
        self.surv_surv = self.surv_surv.dropna(subset=['time_to_event', 'event'])
        
        # inspect result
    #    print(self.surv_surv[['zz','Timepoint','time_to_event','event']].head())
        df = self.surv_surv.copy()
        # in all_three_newresage Cohort is called Timepoint
        all_three_newresage = self.all_three_newresage.copy()
        #all_three_newresage = all_three_newresage.rename(columns={'Timepoint':'Cohort'})

        df["zz"] = df["zz"].astype(str)
        all_three_newresage["zz"] = all_three_newresage["zz"].astype(str)

        #mapping S4, F4, FF4 to 1,2,3
        reverse_mapping = {'S4': '1', 'F4': '2', 'FF4': '3'}
        mapping = {'1': 'S4', '2': 'F4', '3': 'FF4'}

        df["Timepoint"] = df["Timepoint"].astype(str).map(mapping)

        print(df["Timepoint"].head())
        print(all_three_newresage["Timepoint"].head())
        
        #df["Timepoint"] = df["Timepoint"].astype(str)
        all_three_newresage["Timepoint"] = all_three_newresage["Timepoint"].astype(str)

        df = df.merge(
            all_three_newresage,
            on=["zz", "Timepoint"],
            how="left",
        )
        self.all_variables_longitudinal = df.copy()
        
        return KORA_01

    
    def endpoint_survival_analysis(
        self,
        time_col,
        event_col,
        prevalent_event_col=None,
        data=None,
        timepoint=1,
        time_unit="days",
        output_path=None,
        endpoint_name="Event"
        ):

        """Compare endpoint-free survival by AA and fit Cox models for incident first endpoint.

        Parameters
        ----------
        time_col : str
            Time from baseline to first endpoint if event=1; otherwise to last valid
            ascertainment of endpoint (censoring). Not the age at endpoint.
        event_col : str
            Binary indicator: 1=incident first endpoint during follow-up, 0=censored.
        prevalent_event_col : str or None
            Optional baseline history of endpoint: 1=prevalent endpoint, 0=no prior endpoint.
            If provided, prevalent cases are excluded.
        data : DataFrame or None
            One-baseline-row-per-participant data; default: self.surv_surv.
        time_unit : {'days', 'years'}
            Time unit of time_col. All plot times are converted to days.
        endpoint_name : str
            Display name, e.g. "MI", "Stroke" or "Diabetes".
        output_path : str or None
            Save figure as PDF, or set None to skip saving.

        Returns
        -------
        dict
            Data, KM fitters, log-rank test/p-value, figure, two Cox models,
            coefficient table (HR, 95% CI, p), training C-indices and AA p-value.
            Both Cox models use exactly the same complete-case cohort.

        Notes
        -----
        * The censoring time must be the end of *endpoint observation*, not necessarily
        mortality follow-up; do not substitute an unrelated survival time.
        * An endpoint before baseline must not be counted as a new event.
        * C-index is in-sample; assess out-of-sample discrimination separately.
        * Death without endpoint is censored in cause-specific Cox/KM here; cumulative
        incidence with death as competing risk needs a different estimator.
        """
        if time_unit not in {"days", "years"}:
            raise ValueError("time_unit must be either 'days' or 'years'.")
        if time_col == event_col:
            raise ValueError("time_col and event_col must be different.")

        source = self.surv_surv if data is None else data
        reserved = {"zz", "res_age", "Chron. Age", "followup_days", "event_observed", "age_decile"}
        if time_col in reserved or event_col in reserved:
            raise ValueError("Endpoint source columns must differ from predictor/internal columns.")
        if prevalent_event_col in reserved or prevalent_event_col in {time_col, event_col}:
            raise ValueError("Prevalence, event and time columns must be distinct.")

        # Filter by timepoint (1=S4, 2=F4, 3=FF4)
        if timepoint is not None:
            if "Timepoint" not in source.columns:
                raise KeyError("Missing Timepoint column; use timepoint=None for preselected data.")
            source = source[source["Timepoint"] == timepoint].copy()


        cols = ["zz", "res_age", "Chron. Age", time_col, event_col]
        if prevalent_event_col is not None:
            cols.append(prevalent_event_col)
        cols = list(dict.fromkeys(cols))
        missing_cols = [c for c in cols if c not in source.columns]
        if missing_cols:
            raise KeyError(f"Missing columns in input DataFrame: {missing_cols}")
        df = source[cols].copy()

        df = df.dropna(subset=["zz"])
        if df["zz"].duplicated().any():
            raise ValueError(
                "More than one row per participant ('zz'). Choose one baseline "
                "timepoint (e.g., S4) before running this analysis."
            )

        for col in ["res_age", "Chron. Age", time_col, event_col]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["zz", "res_age", "Chron. Age", time_col, event_col])

        if not df[event_col].isin([0, 1]).all():
            raise ValueError(f"{event_col} must be coded 0/1 (censored/incident endpoint).")
        if prevalent_event_col is not None:
            df[prevalent_event_col] = pd.to_numeric(df[prevalent_event_col], errors="coerce")
            df = df.dropna(subset=[prevalent_event_col])
            if not df[prevalent_event_col].isin([0, 1]).all():
                raise ValueError("prevalent_event_col must be coded 0/1.")
            df = df[df[prevalent_event_col].eq(0)].copy()

        df["followup_days"] = df[time_col] * (365.25 if time_unit == "years" else 1)
        df["event_observed"] = df[event_col].astype(int)
        if not np.isfinite(df["followup_days"]).all() or (df["followup_days"] <= 0).any():
            raise ValueError("endpoint event/censoring time must be finite and > 0 for all rows.")
        if not np.isfinite(df[["res_age", "Chron. Age"]].to_numpy()).all():
            raise ValueError("AA and chronological age must be finite.")
        if df.empty or df["event_observed"].sum() == 0:
            raise ValueError("No eligible participants with observed incident endpoint events.")

        print(f"Participants: {len(df)}")
        print(f"Incident {endpoint_name}: {int(df['event_observed'].sum())}")
        print(f"Censored: {int((df['event_observed'] == 0).sum())}")

        if df["Chron. Age"].nunique() < 2:
            raise ValueError("Chronological age must vary for Cox adjustment and KM age strata.")
        # Age-stratify and pool the 10% most negative and positive AA values.
        df["age_decile"] = pd.qcut(
            df["Chron. Age"], q=10, labels=False, duplicates="drop"
        )
        low_groups, high_groups = [], []
        for decile, group in df.groupby("age_decile"):
            group = group.sort_values("res_age")
            n = max(1, int(np.floor(len(group) * 0.10)))
            if 2 * n >= len(group):
                raise ValueError(f"Age decile {decile} is too small for two distinct groups.")
            low_groups.append(group.iloc[:n])
            high_groups.append(group.iloc[-n:])
        if not low_groups:
            raise ValueError("No age strata available for KM groups.")
        low, high = pd.concat(low_groups), pd.concat(high_groups)

        km_low = KaplanMeierFitter()
        km_high = KaplanMeierFitter()
        km_low.fit(low["followup_days"], event_observed=low["event_observed"],
                label=f"Lowest 10% AA (n={len(low)})")
        km_high.fit(high["followup_days"], event_observed=high["event_observed"],
                    label=f"Highest 10% AA (n={len(high)})")
        test = logrank_test(
            low["followup_days"], high["followup_days"],
            event_observed_A=low["event_observed"], event_observed_B=high["event_observed"]
        )
        fig, ax = plt.subplots(figsize=(7, 4.5))
        km_low.plot_survival_function(ax=ax, ci_show=True, color="orange")
        km_high.plot_survival_function(ax=ax, ci_show=True, color="blue")
        ax.text(0.03, 0.05, f"Log-rank p = {test.p_value:.3g}",
                transform=ax.transAxes, fontsize=10)
        ax.set(title=f"{endpoint_name} by age acceleration", xlabel="Time since baseline [days]",
            ylabel=f"{endpoint_name}-free survival probability")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, bbox_inches="tight", transparent=True)
        plt.show()

        print(f"\nKM log-rank p = {test.p_value:.4g}")
        # Fit all Cox models on the full eligible cohort using continuous AA and age.
        model_definitions = {
            "Chronological age": ["Chron. Age"],
            "Chronological age + AA": ["Chron. Age", "res_age"],
        }
        models = {}
        coefficient_tables = []
        c_indices = {}
        for name, predictors in model_definitions.items():
            model_df = df[["followup_days", "event_observed"] + predictors].copy()
            cph = CoxPHFitter()
            cph.fit(model_df, duration_col="followup_days", event_col="event_observed")
            models[name] = cph
            c_indices[name] = float(cph.concordance_index_)
            table = cph.summary[[
                "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"
            ]].copy()
            table.index.name = "predictor"
            table = table.reset_index()
            table.insert(0, "model", name)
            coefficient_tables.append(table)
            print(f"\n{name} — training C-index: {cph.concordance_index_:.3f}")
            print(cph.summary[[
                "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"
            ]].to_string(float_format=lambda value: f"{value:.6g}"))

        coefficients = pd.concat(coefficient_tables, ignore_index=True)
        model_metrics = pd.DataFrame({
            "C-index (training)": pd.Series(c_indices),
            "n": len(df),
            "events": int(df["event_observed"].sum()),
        })
        print("\nModel comparison (same participants):")
        print(model_metrics)

        return {
            "data": df, "km_low": km_low, "km_high": km_high,
            "logrank": test, "logrank_p": float(test.p_value),
            "cox_models": models, "figure": fig,
            "cox_coefficients": coefficients, "model_metrics": model_metrics,
            "c_indices": c_indices,
            "aa_p_value": float(models["Chronological age + AA"].summary.loc["res_age", "p"]),
        }

    
    def forrest_plot_lmm(
        self,
        resage_df,
        df_KORA_newPV,
        col_name='res_age',
        fontsize=12,
        features=None,
        cutoff=0
        ):
        """
        Forest plot for linear models accounting for longitudinal data using Linear Mixed Models.

        Also performs a within-between decomposition to separate the effects of between-subject differences and within-subject changes over time.
        
        This method uses random intercepts for each subject to account for repeated measurements.
        Requires 'zz' column in the dataframe for subject IDs.
        
        Parameters:
        -----------
        resage_df : DataFrame
            Contains residual age predictions
        df_KORA_newPV : DataFrame
            Additional data
        col_name : str
            Name of the target column (default: 'res_age')
        fontsize : int
            Font size for plot labels
        features : list
            Columns to include in analysis
        cutoff : float
            Minimum chronological age cutoff
            
        Returns:
        --------
        std_dev_dict : dict
            Standard deviations of continuous variables
        single_models : DataFrame
            Model statistics (parameters, errors, confidence intervals)
        """
        
        dataframe4forrest = self.create_dataframe4RFs(self.rest, resage_df, df_KORA_newPV)
        
        df_incharge = dataframe4forrest.copy()
        df_incharge = df_incharge[df_incharge['Chron. Age'] > cutoff]
        
        print(df_incharge.columns)
        
        if df_incharge[col_name].isna().sum() > 0:
            df_incharge = df_incharge.dropna(subset=[col_name])
        
        stats = ['error', 'params', 'conf_int', 'p_value']

        if features is None:
            raise ValueError("Please provide a list of features to analyze.")

        missing_features = [f for f in features if f not in df_incharge.columns]
        if missing_features:
            raise ValueError(f"Features not found in dataframe: {missing_features}")
        
        single_models = pd.DataFrame(index=stats, columns=features)
        within_models = pd.DataFrame(index=stats, columns=features)  
        between_models = pd.DataFrame(index=stats, columns=features) 
        std_dev_dict = {}
        decomposition_data = {}
        
        # Ensure 'zz' column exists for subject IDs
        if 'zz' not in df_incharge.columns:
            raise ValueError("'zz' column (subject ID) not found in dataframe. Required for LMM analysis.")
        
        for name in features:
            dfmodel = df_incharge.loc[:,[name, 'Chron. Age', 'zz', 'Timepoint', col_name]].copy()

            dfmodel = dfmodel.dropna(subset=[name, 'Chron. Age', 'zz', 'Timepoint', col_name, ])
            dfmodel = dfmodel.dropna()
            
            if len(dfmodel) == 0:
                print(f"Skipping {name}: no valid data after removing NaNs")
                continue
            
            unique_vals = dfmodel[name].dropna().unique()
            is_binary = len(unique_vals) == 2
            
            if not is_binary:
                # Z-standardize continuous variables
                standard_dev = dfmodel[name].std()
                std_dev_dict[name] = standard_dev
                dfmodel[name] = (dfmodel[name] - dfmodel[name].mean()) / dfmodel[name].std()
                print(f"Processing {name} (continuous)")
            else:
                print(f"Processing {name} (binary)")
            
            # Add quadratic age term
            dfmodel.loc[:, 'chron_Age_squared'] = dfmodel['Chron. Age'].pow(2)
            
            # WITHIN-BETWEEN DECOMPOSITION (Person-Mean Centering)
            
            try:
                # 1. Between-Subject: Calculate the mean of the feature for each subject
                dfmodel[f'{name}_mean'] = dfmodel.groupby('zz')[name].transform('mean')
                
                # 2. Within-Subject: Calculate the deviation from the subject's own mean
                dfmodel[f'{name}_within'] = dfmodel[name] - dfmodel[f'{name}_mean']


                dfmodel[f'{name}_n_visits'] = (
                     dfmodel.groupby('zz')[name].transform('count')
                    )

                decomposition_data[name] = dfmodel[
                [
                    'zz',
                    'Timepoint',
                    'Chron. Age',
                    col_name,
                    name,
                    f'{name}_mean',
                    f'{name}_within',
                    f'{name}_n_visits',
                    ]
                ].copy()

                
                # Fit the decomposed model
                formula_decomp = f"Q('{col_name}') ~ Q('{name}_mean') + Q('{name}_within') + Q('Chron. Age') + Q('chron_Age_squared')"
                
                model_decomp = smf.mixedlm(
                    formula_decomp,
                    data=dfmodel,
                    groups=dfmodel['zz']
                )
                results_decomp = model_decomp.fit()
                
                param_mean = f"Q('{name}_mean')"
                param_within = f"Q('{name}_within')"
                
                print(f"\n--- Detailed Longitudinal Analysis for: {name} ---")
                if param_mean in results_decomp.fe_params and param_within in results_decomp.fe_params:
                    b_mean = results_decomp.fe_params[param_mean]
                    p_mean = results_decomp.pvalues[param_mean]
                    b_within = results_decomp.fe_params[param_within]
                    p_within = results_decomp.pvalues[param_within]

                    # Store values for the BETWEEN plot
                    between_models.loc['params', name] = results_decomp.fe_params[param_mean]
                    between_models.loc['p_value', name] = results_decomp.pvalues[param_mean]
                    between_models.loc['error', name] = results_decomp.bse[param_mean]
                    ci_b = results_decomp.conf_int(alpha=0.05)
                    between_models.loc['conf_int', name] = np.abs(ci_b.loc[param_mean, 1] - (ci_b.loc[param_mean, 0] + ci_b.loc[param_mean, 1]) / 2)

                    # Store values for the WITHIN plot
                    within_models.loc['params', name] = results_decomp.fe_params[param_within]
                    within_models.loc['p_value', name] = results_decomp.pvalues[param_within]
                    within_models.loc['error', name] = results_decomp.bse[param_within]
                    ci_w = results_decomp.conf_int(alpha=0.05)
                    within_models.loc['conf_int', name] = np.abs(ci_w.loc[param_within, 1] - (ci_w.loc[param_within, 0] + ci_w.loc[param_within, 1]) / 2)
                    
                    print(f"  BETWEEN: Beta = {results_decomp.fe_params[param_mean]:>7.3f} | p = {results_decomp.pvalues[param_mean]:.3e} | t-score = {results_decomp.tvalues[param_mean]:.2f}")
                    print(f"  WITHIN : Beta = {results_decomp.fe_params[param_within]:>7.3f} | p = {results_decomp.pvalues[param_within]:.3e} | t-score = {results_decomp.tvalues[param_within]:.2f}")
                    
                print("------------------------------------------------------------\n")
            
            except Exception as e:
                # If the new model fails, just print a warning and continue
                print(f"Could not calculate Within-Between Decomposition for {name}: {str(e)}")

            # creation of two forrest plots: one for the overall effect (between) and one for the pure change (within)

            try:
                # Fit Linear Mixed Model with random intercept for subjects
                # Formula: col_name ~ name + Chron. Age + chron_Age_squared + (1|zz)
                # Use Q() function to escape column names with spaces or special characters
                formula = f"Q('{col_name}') ~ Q('{name}') + Q('Chron. Age') + Q('chron_Age_squared')"
                
                model = smf.mixedlm(
                    formula,
                    data=dfmodel,
                    groups=dfmodel['zz']
                )
                
                resultsx = model.fit()
                
                # Extract statistics for the feature of interest
                # When using Q() in formula, parameters are named Q('column_name')
                param_name = f"Q('{name}')"
                if param_name in resultsx.fe_params.index:
                    single_models.loc['params', name] = resultsx.fe_params[param_name]
                    single_models.loc['error', name] = resultsx.bse[param_name]
                    
                    # Extract p-value
                    if param_name in resultsx.pvalues.index:
                        single_models.loc['p_value', name] = resultsx.pvalues[param_name]
                    
                    # Compute confidence interval
                    conf_int_val = resultsx.conf_int(alpha=0.05)
                    if param_name in conf_int_val.index:
                        ci_lower = conf_int_val.loc[param_name, 0]
                        ci_upper = conf_int_val.loc[param_name, 1]
                        ci_half_width = np.abs(ci_upper - (ci_lower + ci_upper) / 2)
                        single_models.loc['conf_int', name] = ci_half_width
                    else:
                        single_models.loc['conf_int', name] = single_models.loc['error', name]
                else:
                    print(f"Warning: {param_name} not in model results. Available params: {list(resultsx.fe_params.index)}")
                    
            except Exception as e:
                print(f"Error fitting LMM for {name}: {str(e)}")
                continue
        
        # Sort alphabetically and plot
        order = sorted(single_models.columns, key=str.lower, reverse=True)
        single_models = single_models[order]
        
        print(f"Features analyzed: {list(order)}")

        upper_bounds = single_models.loc['params'] + single_models.loc['conf_int']
        x_limit = upper_bounds.max() * 1.15 # Add 15% padding to the maximum upper bound for better visualization
        """
        plt.figure(figsize=(12, max(8, len(order) * 0.3)))
        
        # Helper function for Nature-style p-value formatting
        def format_pvalue_nature(p):
            #Format p-values in Nature style: exact for p>0.001, scientific notation otherwise
            if pd.isna(p):
                return ""
            if p >= 0.001:
                return f"p = {p:.3f}"
            elif p >= 1e-4:
                return f"p = {p:.1e}"
            elif p >= 1e-10:
                return f"p = {p:.0e}"
            else:
                return f"p < 1e-10"
        
        i = 0
        for feature in single_models.columns:
            if pd.notna(single_models.loc['params', feature]):
                plt.errorbar(
                    single_models.loc['params', feature],
                    i,
                    # Nutze conf_int statt error!
                    xerr=single_models.loc['conf_int', feature], 
                    fmt='o',
                    color='black',       
                    ecolor='black',      
                    elinewidth=1.5,
                    capsize=0,           
                    markersize=7
                )
                p_val = single_models.loc['p_value', feature]
                pval_text = format_pvalue_nature(p_val)
                
                # Add significance asterisks based on p-value
                if pd.notna(p_val):
                    if p_val < 0.001:
                        sig = "***"
                    elif p_val < 0.01:
                        sig = "**"
                    elif p_val < 0.05:
                        sig = "*"
                    else:
                        sig = "ns"
                    pval_text = f"{pval_text}  {sig}"
                
                plt.text(x_limit, i, pval_text, va='center', fontsize=fontsize-1)
                i += 1
        
        plt.vlines(0, -1, i, colors='black', linestyles='--')
        plt.ylabel('Risk Factors', fontsize=fontsize)
        plt.xlabel('Betas - Effects of Risk Factors (LMM) [years]', fontsize=fontsize)
     #   plt.title('Forest Plot', fontsize=fontsize)
        """
        #namesx = [
         #   f"{feature}  n={(df_incharge[feature] != 0).sum()}"
          #  for feature in single_models.columns
           # if pd.notna(single_models.loc['params', feature])
        #]

        #btween and within plot
        
        # Sort alphabetically so both plots share the same Y-axis order
        order = sorted([f for f in features if pd.notna(within_models.loc['params', f])], key=str.lower, reverse=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, max(8, len(order) * 0.4)), sharey=True)
        
        y_pos = np.arange(len(order))
        #namesx = [f"{f}  n={(df_incharge[f] != 0).sum()}" for f in order]
        namesx = list(order)
        
        # Helper function to plot into a specific axis with Nature-style p-value formatting
        def plot_to_ax(ax, model_df, title):
            # Find the global maximum bound to set a clean x-axis limit later
            max_bound = (model_df.loc['params'] + model_df.loc['conf_int']).max()
            
            for i, feature in enumerate(order):
                if pd.notna(model_df.loc['params', feature]):
                    beta = model_df.loc['params', feature]
                    ci = model_df.loc['conf_int', feature]
                    pval = model_df.loc['p_value', feature]
                    
                    # Plot the point and error bar
                    ax.errorbar(beta, i, xerr=ci, fmt='o', color='black', ecolor='black', 
                                elinewidth=1.5, capsize=0, markersize=7)
                    
                    # Nature Style: Only use asterisks, no exact p-value strings
                    if pd.notna(pval):
                        if pval < 0.001:
                            sig = "***"
                        elif pval < 0.01:
                            sig = "**"
                        elif pval < 0.05:
                            sig = "*"
                        else:
                            sig = "" # Leave blank if not significant (saves space)
                            
                        # Place asterisk slightly to the right of the upper confidence interval
                        if sig != "":
                            # Beta + CI gives the right edge of the error bar, add a tiny padding
                            padding = max_bound * 0.05 
                            ax.text(beta + ci + padding, i, sig, va='center', fontsize=fontsize)
            
            ax.vlines(0, -1, len(order), colors='black', linestyles='--')
            ax.set_title(title, fontsize=fontsize+1)
            ax.set_xlabel('Beta (Effect in years)', fontsize=fontsize)
            
            # Dynamically adjust the x-axis limits to avoid cutting off the asterisks
            ax.set_xlim(left=ax.get_xlim()[0], right=max_bound * 1.2)

        
        # Draw the two panels
        plot_to_ax(ax1, between_models, 'BETWEEN-Subject Effect\n(Cross-sectional / Overall Level)')
        plot_to_ax(ax2, within_models, 'WITHIN-Subject Effect\n(Longitudinal / Pure Change over Time)')
        
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(namesx, fontsize=fontsize)
        ax1.set_ylabel('Risk Factors', fontsize=fontsize)
        
        plt.tight_layout()
        plt.savefig("outputs/forrest_within_between1709.pdf", dpi=600, bbox_inches="tight", transparent=True)
        plt.savefig("outputs/forrest_within_between1709.png", dpi=600, bbox_inches="tight", transparent=True)
        plt.show()
        """
        y_pos = np.arange(len(namesx))
        plt.yticks(y_pos, namesx, fontsize=fontsize)
        plt.tight_layout()
        plt.savefig("outputs/forrest_lmm.pdf", dpi=600, bbox_inches="tight", transparent=True)
        plt.show()
        """
        # Print p-values for all variables
        print("\n" + "="*80)
        print("P-VALUES FOR ALL VARIABLES (Linear Mixed Models)")
        print("="*80)
        pvalue_df = single_models.loc['p_value'].dropna().sort_values()
        for variable, pval in pvalue_df.items():
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
            print(f"{variable:40s}  p = {pval:.4e}  {sig}")
        print("="*80)
        print("Significance levels: *** p<0.001, ** p<0.01, * p<0.05, ns=not significant")
        print("="*80 + "\n")
        
        # print all summary statistics for the features (Bug fixed)
        print("Feature statistics:")
        for feature in single_models.columns:
            if pd.notna(single_models.loc['params', feature]):
                # Retrieve the p-value directly from the dataframe, NOT from the overwritten resultsx object
                p_value = single_models.loc['p_value', feature]
                beta = single_models.loc['params', feature]
                se = single_models.loc['error', feature]
                ci = single_models.loc['conf_int', feature]
                
                print(f"{feature:25s}: Beta={beta:6.3f}, SE={se:6.3f}, CI_half_width={ci:6.3f}, p-value={p_value:.3e}")

        return (
             std_dev_dict,
             single_models,
             between_models,
             within_models,
             decomposition_data,
                ) 

    
    def forrest_plot_lmm_lagged(
        self,
        resage_df,
        df_KORA_newPV,
        col_name='res_age',
        fontsize=12,
        features=None,
        cutoff=0
            ):
        """
        Forest plot for lagged effects using Linear Mixed Models.
        
        Evaluates if a risk factor at timepoint t-1 predicts the age acceleration (res_age) at timepoint t.
        Uses random intercepts for each subject.
        """
        
        # Load data
        dataframe4forrest = self.create_dataframe4RFs(self.rest, resage_df, df_KORA_newPV)
        df_incharge = dataframe4forrest.copy()
        
        # 1. IMPORTANT: Ensure chronological sorting!
        if 'zz' not in df_incharge.columns or 'Timepoint' not in df_incharge.columns:
            raise ValueError("'zz' (ID) or 'Timepoint' is missing in the DataFrame. Mandatory for lagged models.")
        
        df_incharge = df_incharge.sort_values(by=['zz', 'Timepoint'])
        
        df_incharge = df_incharge[df_incharge['Chron. Age'] > cutoff]
        
        if df_incharge[col_name].isna().sum() > 0:
            df_incharge = df_incharge.dropna(subset=[col_name])
            
        stats = ['error', 'params', 'conf_int', 'p_value']

        if features is None:
            raise ValueError("Please provide a list of features to analyze.")

        missing_features = [f for f in features if f not in df_incharge.columns]
        if missing_features:
            raise ValueError(f"Features not found in dataframe: {missing_features}")
        
        single_models = pd.DataFrame(index=stats, columns=features)
        std_dev_dict = {}
        
        for name in features:
            # Keep Timepoint here for potential debugging, even if not directly in the model
            dfmodel = df_incharge.loc[:, [name, 'Chron. Age', 'zz', col_name, 'Timepoint']].copy()
            
            # Drop missing values of the risk factor BEFORE shifting
            dfmodel = dfmodel.dropna(subset=[name])
            
            if len(dfmodel) == 0:
                print(f"Skipping {name}: no valid data after removing NaNs")
                continue
                
            unique_vals = dfmodel[name].dropna().unique()
            is_binary = len(unique_vals) == 2
            
            # Apply Z-standardization before shifting
            if not is_binary:
                standard_dev = dfmodel[name].std()
                std_dev_dict[name] = standard_dev
                dfmodel[name] = (dfmodel[name] - dfmodel[name].mean()) / dfmodel[name].std()
                print(f"Processing {name} (continuous, Lagged)")
            else:
                print(f"Processing {name} (binary, Lagged)")
                
            # 2. THE SHIFT (Lagging)
            # Shifts the risk factor within the patient (zz) by 1 row/timepoint down
            lagged_name = f"{name}_lagged"
            dfmodel[lagged_name] = dfmodel.groupby('zz')[name].shift(1)
            
            # dropna removes S4 (Timepoint 1) rows, since shift() produced NaN there (no prior timepoint)
            dfmodel = dfmodel.dropna(subset=[lagged_name, col_name, 'Chron. Age'])
            
            # Add quadratic age term (for the current timepoint t)
            dfmodel.loc[:, 'chron_Age_squared'] = dfmodel['Chron. Age'].pow(2)
            
            try:
                # 3. Fit the LMM with the lagged feature
                formula = f"Q('{col_name}') ~ Q('{lagged_name}') + Q('Chron. Age') + Q('chron_Age_squared')"
                
                model = smf.mixedlm(
                    formula,
                    data=dfmodel,
                    groups=dfmodel['zz']
                )
                
                resultsx = model.fit()
                
                param_name = f"Q('{lagged_name}')"
                t_single = resultsx.fe_params[param_name] / resultsx.bse[param_name]
                
                print(f"\n--- Lagged LMM Results for: {name} ---")
                print(f"  t-value: {t_single:.3f}")
                
                if param_name in resultsx.fe_params.index:
                    single_models.loc['params', name] = resultsx.fe_params[param_name]
                    single_models.loc['error', name] = resultsx.bse[param_name]
                    
                    if param_name in resultsx.pvalues.index:
                        single_models.loc['p_value', name] = resultsx.pvalues[param_name]
                        
                    conf_int_val = resultsx.conf_int(alpha=0.05)
                    if param_name in conf_int_val.index:
                        ci_lower = conf_int_val.loc[param_name, 0]
                        ci_upper = conf_int_val.loc[param_name, 1]
                        ci_half_width = np.abs(ci_upper - (ci_lower + ci_upper) / 2)
                        single_models.loc['conf_int', name] = ci_half_width
                    else:
                        single_models.loc['conf_int', name] = single_models.loc['error', name]
                else:
                    print(f"Warning: {param_name} not in model results.")
                    
            except Exception as e:
                print(f"Error fitting Lagged LMM for {name}: {str(e)}")
                continue
                
        # --- Plotting Section (Adapted for Lagged Plot) ---
        order = sorted(single_models.columns, key=str.lower, reverse=True)
        single_models = single_models[order]
        
        plt.figure(figsize=(10, max(6, len(order) * 0.4)))
        
        def format_pvalue_nature(p):
            if pd.isna(p): return ""
            if p >= 0.001: return f"p = {p:.3f}"
            elif p >= 1e-4: return f"p = {p:.1e}"
            elif p >= 1e-10: return f"p = {p:.0e}"
            else: return f"p < 1e-10"
            
        upper_bounds = single_models.loc['params'] + single_models.loc['conf_int']
        x_limit_max = upper_bounds.max() * 1.2
        
        i = 0
        namesx = []
        for feature in single_models.columns:
            if pd.notna(single_models.loc['params', feature]):
                # Count the n-values in the final model subset
                namesx.append(f"{feature}")
                beta = single_models.loc['params', feature]
                ci = single_models.loc['conf_int', feature]
                pval = single_models.loc['p_value', feature]
                
                plt.errorbar(beta, i, xerr=ci, fmt='o', color='black', ecolor='black', 
                             elinewidth=1.5, capsize=0, markersize=7)
                
                pval_text = format_pvalue_nature(pval)
                sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
                
                plt.text(x_limit_max, i, f"{pval_text}  {sig}", va='center', fontsize=fontsize-1)
                i += 1
                
        plt.vlines(0, -1, i, colors='black', linestyles='--')
        plt.ylabel('Lagged Risk Factors (t-1)', fontsize=fontsize)
        plt.xlabel('Beta - Predictive Effect on Age Acceleration (t) [years]', fontsize=fontsize)
        plt.title('Lagged Linear Mixed Models\nPredicting Future Age Acceleration', fontsize=fontsize+2)
        
        y_pos = np.arange(len(namesx))
        plt.yticks(y_pos, namesx, fontsize=fontsize)
        plt.tight_layout()
        plt.savefig("outputs/forrest_lagged_lmm1709.pdf", dpi=600, bbox_inches="tight", transparent=True)
        plt.savefig("outputs/forrest_lagged_lmm1709.png", dpi=600, bbox_inches="tight", transparent=True)
        plt.show()

        # Print Output
        print("\n" + "="*80)
        print("P-VALUES FOR LAGGED VARIABLES")
        print("="*80)
        pvalue_df = single_models.loc['p_value'].dropna().sort_values()
        for variable, pval in pvalue_df.items():
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
            print(f"{variable:40s}  p = {pval:.4e}  {sig}")
            
        return std_dev_dict, single_models

    def create_table_describing_cohort(self, resage_df, df_KORA_newPV, variables):
        
        dataframe4forrest = self.create_dataframe4RFs(self.rest, resage_df, df_KORA_newPV)

        mapping = {'1': 'S4', '2': 'F4', '3': 'FF4'}

        # create sub dataframes for S4, F4 and FF4
        df_S4 = dataframe4forrest[dataframe4forrest['Timepoint'] == 1]
        df_F4 = dataframe4forrest[dataframe4forrest['Timepoint'] == 2]
        df_FF4 = dataframe4forrest[dataframe4forrest['Timepoint'] == 3]

        print(df_S4.head())
        print(df_F4.head())
        print(df_FF4.head())

        print(f"df_S4 shape: {df_S4.shape}")
        print(f"df_F4 shape: {df_F4.shape}")
        print(f"df_FF4 shape: {df_FF4.shape}")

        # how persons (zz) are in all three timepoints?
        common_zz = set(df_S4['zz']).intersection(set(df_F4['zz'])).intersection(set(df_FF4['zz']))
        print(f"Number of persons in all three timepoints: {len(common_zz)}")


        description = pd.DataFrame(columns=['Overall', 'S4', 'F4', 'FF4'])
        
        # for each variable, calculate mean, std, median, range (max - min as string) (variables are sex, chron age, smoking, BMI, hypertension, LDL, diabetes) for continous only the number 
        
        for var in variables:
            if var in self.classes2labels:
                #column_name = self.classes2labels[var][1]
                unique_vals = dataframe4forrest[var].dropna().unique()
                is_binary = len(unique_vals) == 2
                column_name = var

                

                if is_binary:
                    # calculate number and percentage of ones
                    overall_count = dataframe4forrest[column_name].sum()
                    overall_percentage = (overall_count / len(dataframe4forrest)) * 100
                    s4_count = df_S4[column_name].sum()
                    s4_percentage = (s4_count / len(df_S4)) * 100
                    f4_count = df_F4[column_name].sum()
                    f4_percentage = (f4_count / len(df_F4)) * 100
                    ff4_count = df_FF4[column_name].sum()
                    ff4_percentage = (ff4_count / len(df_FF4)) * 100

                    description.loc[var, 'Overall'] = f"{overall_count} ({overall_percentage:.1f}%)"
                    description.loc[var, 'S4'] = f"{s4_count} ({s4_percentage:.1f}%)"
                    description.loc[var, 'F4'] = f"{f4_count} ({f4_percentage:.1f}%)"
                    description.loc[var, 'FF4'] = f"{ff4_count} ({ff4_percentage:.1f}%)"
                else:
                    # calculate mean, std, median, range
                    for df, label in zip([dataframe4forrest, df_S4, df_F4, df_FF4], ['Overall', 'S4', 'F4', 'FF4']):
                        mean = df[column_name].mean()
                        std = df[column_name].std()
                        median = df[column_name].median()
                        value_range = f"{df[column_name].min()} - {df[column_name].max()}"
                        description.loc[var, label] = f"Mean: {mean:.2f}, SD: {std:.2f}, Median: {median:.2f}, Range: {value_range}"
            
        return description

    def survival_analysis(self):

        # ============================================================
        # 1. PREPARE DATA
        # ============================================================

        df_mod = self.surv_surv[
            [
                'time_to_event',
                'event',
                'res_age',
                'Chron. Age',
                'eGFR',
                'zz',
                'LDL > 130'
            ]
        ].dropna().copy()

        # proteomic age
        df_mod['estimated age'] = (
            df_mod['res_age'] + df_mod['Chron. Age']
        )

        # centered age for quadratic age model
        df_mod['age centered'] = (
            df_mod['Chron. Age'] - df_mod['Chron. Age'].mean()
        )

        df_mod['age centered squared'] = (
            df_mod['age centered'] ** 2
        )


        # ============================================================
        # 2. COX MODEL: AGE ACCELERATION ONLY
        # ============================================================

        cph_zz = CoxPHFitter()

        cph_zz.fit(
            df_mod[['time_to_event', 'event', 'res_age']],
            duration_col='time_to_event',
            event_col='event'
        )

        c_index_zz = cph_zz.concordance_index_

        print(f"C-Index res age: {c_index_zz}")


        # ============================================================
        # 3. COX MODEL: CHRONOLOGICAL AGE ONLY
        # ============================================================

        cph_chron = CoxPHFitter()

        cph_chron.fit(
            df_mod[['time_to_event', 'event', 'Chron. Age', 'zz']],
            duration_col='time_to_event',
            event_col='event',
            cluster_col='zz'
        )

        c_index_chron = cph_chron.concordance_index_

        print(f"C-Index chron. Age: {c_index_chron}")
        print(
            "P-value for Chron. Age in Chron. Age only model: "
            f"{cph_chron.summary.loc['Chron. Age', 'p']}"
        )
        print(
            "HR for Chron. Age in Chron. Age only model: "
            f"{cph_chron.summary.loc['Chron. Age', 'exp(coef)']}"
        )


        # ============================================================
        # 4. COX MODEL: PROTEOMIC AGE ONLY
        # ============================================================

        cph_prot = CoxPHFitter()

        cph_prot.fit(
            df_mod[['time_to_event', 'event', 'estimated age', 'zz']],
            duration_col='time_to_event',
            event_col='event',
            cluster_col='zz'
        )

        print(
            f"C-Index proteomic age: "
            f"{cph_prot.concordance_index_}"
        )

        print(
            "P-value for proteomic age: "
            f"{cph_prot.summary.loc['estimated age', 'p']}"
        )

        print(
            "HR for proteomic age: "
            f"{cph_prot.summary.loc['estimated age', 'exp(coef)']}"
        )


        # ============================================================
        # 5. COX MODEL: AA + CHRONOLOGICAL AGE
        # ============================================================

        cph_both = CoxPHFitter()

        cph_both.fit(
            df_mod,
            duration_col='time_to_event',
            event_col='event',
            cluster_col='zz',
            formula="res_age + `Chron. Age`"
        )

        c_index_both = cph_both.concordance_index_

        print(f"C-Index combined model: {c_index_both}")

        print(
            "P-value for AA in combined model: "
            f"{cph_both.summary.loc['res_age', 'p']}, "
            "P-value for Chron. Age: "
            f"{cph_both.summary.loc['Chron. Age', 'p']}"
        )

        print(
            "HR for AA in combined model: "
            f"{cph_both.summary.loc['res_age', 'exp(coef)']}, "
            "HR for Chron. Age: "
            f"{cph_both.summary.loc['Chron. Age', 'exp(coef)']}"
        )

        # Keep these names because they may be used later
        hr_single = cph_chron.summary.loc[
            'Chron. Age', 'exp(coef)'
        ]

        hr_comb_chron = cph_both.summary.loc[
            'Chron. Age', 'exp(coef)'
        ]

        hr_comb_resid = cph_both.summary.loc[
            'res_age', 'exp(coef)'
        ]


        # ============================================================
        # 6. COX MODEL: eGFR + AGE + AA
        # ============================================================

        cph_egfr_age_AA = CoxPHFitter()

        cph_egfr_age_AA.fit(
            df_mod,
            duration_col='time_to_event',
            event_col='event',
            cluster_col='zz',
            formula="res_age + `Chron. Age` + eGFR"
        )

        print(
            "C-Index eGFR + Age + AA model: "
            f"{cph_egfr_age_AA.concordance_index_}"
        )

        # eGFR
        hr_egfr = cph_egfr_age_AA.summary.loc[
            'eGFR', 'exp(coef)'
        ]
        lower_egfr = cph_egfr_age_AA.summary.loc[
            'eGFR', 'exp(coef) lower 95%'
        ]
        upper_egfr = cph_egfr_age_AA.summary.loc[
            'eGFR', 'exp(coef) upper 95%'
        ]
        p_egfr = cph_egfr_age_AA.summary.loc[
            'eGFR', 'p'
        ]

        # AA
        hr_aa_egfr = cph_egfr_age_AA.summary.loc[
            'res_age', 'exp(coef)'
        ]
        lower_aa_egfr = cph_egfr_age_AA.summary.loc[
            'res_age', 'exp(coef) lower 95%'
        ]
        upper_aa_egfr = cph_egfr_age_AA.summary.loc[
            'res_age', 'exp(coef) upper 95%'
        ]
        p_aa_egfr = cph_egfr_age_AA.summary.loc[
            'res_age', 'p'
        ]

        # chronological age
        hr_age_egfr = cph_egfr_age_AA.summary.loc[
            'Chron. Age', 'exp(coef)'
        ]
        lower_age_egfr = cph_egfr_age_AA.summary.loc[
            'Chron. Age', 'exp(coef) lower 95%'
        ]
        upper_age_egfr = cph_egfr_age_AA.summary.loc[
            'Chron. Age', 'exp(coef) upper 95%'
        ]
        p_age_egfr = cph_egfr_age_AA.summary.loc[
            'Chron. Age', 'p'
        ]

        print(
            f"HR eGFR: {hr_egfr:.4f}, p = {p_egfr:.4e}"
        )
        print(
            f"HR AA: {hr_aa_egfr:.4f}, p = {p_aa_egfr:.4e}"
        )
        print(
            f"HR Chron. Age: {hr_age_egfr:.4f}, "
            f"p = {p_age_egfr:.4e}"
        )




        # ============================================================
        # 7. COX MODEL: LDL > 130 + CENTERED AGE + CENTERED AGE²
        # ============================================================

        cph_ldl_age_age2 = CoxPHFitter()

        cph_ldl_age_age2.fit(
            df_mod,
            duration_col='time_to_event',
            event_col='event',
            cluster_col='zz',
            formula=(
                "`age centered` + "
                "`age centered squared` + "
                "`LDL > 130`"
            )
        )

        print(
            "C-Index LDL + Age + Age² model: "
            f"{cph_ldl_age_age2.concordance_index_}"
        )

        # LDL
        hr_ldl = cph_ldl_age_age2.summary.loc[
            'LDL > 130', 'exp(coef)'
        ]
        lower_ldl = cph_ldl_age_age2.summary.loc[
            'LDL > 130', 'exp(coef) lower 95%'
        ]
        upper_ldl = cph_ldl_age_age2.summary.loc[
            'LDL > 130', 'exp(coef) upper 95%'
        ]
        p_ldl = cph_ldl_age_age2.summary.loc[
            'LDL > 130', 'p'
        ]

        # centered age
        hr_age = cph_ldl_age_age2.summary.loc[
            'age centered', 'exp(coef)'
        ]
        lower_age = cph_ldl_age_age2.summary.loc[
            'age centered', 'exp(coef) lower 95%'
        ]
        upper_age = cph_ldl_age_age2.summary.loc[
            'age centered', 'exp(coef) upper 95%'
        ]
        p_age = cph_ldl_age_age2.summary.loc[
            'age centered', 'p'
        ]

        # centered age squared
        hr_age2 = cph_ldl_age_age2.summary.loc[
            'age centered squared', 'exp(coef)'
        ]
        lower_age2 = cph_ldl_age_age2.summary.loc[
            'age centered squared', 'exp(coef) lower 95%'
        ]
        upper_age2 = cph_ldl_age_age2.summary.loc[
            'age centered squared', 'exp(coef) upper 95%'
        ]
        p_age2 = cph_ldl_age_age2.summary.loc[
            'age centered squared', 'p'
        ]

        print(
            f"HR LDL > 130: {hr_ldl:.4f}, "
            f"p = {p_ldl:.4e}"
        )
        print(
            f"HR centered age: {hr_age:.4f}, "
            f"p = {p_age:.4e}"
        )
        print(
            f"HR centered age²: {hr_age2:.4f}, "
            f"p = {p_age2:.4e}"
        )


        # ============================================================
        # 8. UNIVARIATE eGFR MODEL
        # ============================================================

        cph_egfr = CoxPHFitter()

        cph_egfr.fit(
            df_mod[['time_to_event', 'event', 'eGFR', 'zz']],
            duration_col='time_to_event',
            event_col='event',
            cluster_col='zz',
            formula="eGFR"
        )

        print(
            f"C-Index eGFR only: "
            f"{cph_egfr.concordance_index_}"
        )
        print(
            "HR eGFR only: "
            f"{cph_egfr.summary.loc['eGFR', 'exp(coef)']}"
        )
        print(
            "P-value eGFR only: "
            f"{cph_egfr.summary.loc['eGFR', 'p']}"
        )


        # ============================================================
        # 9. UNIVARIATE LDL > 130 MODEL
        # ============================================================

        cph_ldl = CoxPHFitter()

        cph_ldl.fit(
            df_mod[['time_to_event', 'event', 'LDL > 130', 'zz']],
            duration_col='time_to_event',
            event_col='event',
            cluster_col='zz',
            formula="`LDL > 130`"
        )

        hr_single_ldl = cph_ldl.summary.loc[
            'LDL > 130', 'exp(coef)'
        ]
        lower_single_ldl = cph_ldl.summary.loc[
            'LDL > 130', 'exp(coef) lower 95%'
        ]
        upper_single_ldl = cph_ldl.summary.loc[
            'LDL > 130', 'exp(coef) upper 95%'
        ]
        p_single_ldl = cph_ldl.summary.loc[
            'LDL > 130', 'p'
        ]

        print(
            f"C-Index LDL > 130 only: "
            f"{cph_ldl.concordance_index_}"
        )

        print(
            f"HR LDL > 130 only: {hr_single_ldl:.4f}, "
            f"95% CI [{lower_single_ldl:.4f}, "
            f"{upper_single_ldl:.4f}], "
            f"p = {p_single_ldl:.4e}"
        )


        # ============================================================
        # 10. FOREST PLOT: eGFR + AGE + AA
        # ============================================================

        hrs_egfr = [
            hr_egfr,
            hr_aa_egfr,
            hr_age_egfr
        ]

        lowes_egfr = [
            hr_egfr - lower_egfr,
            hr_aa_egfr - lower_aa_egfr,
            hr_age_egfr - lower_age_egfr
        ]

        uppes_egfr = [
            upper_egfr - hr_egfr,
            upper_aa_egfr - hr_aa_egfr,
            upper_age_egfr - hr_age_egfr
        ]

        labels_egfr = [
            'eGFR',
            'AA',
            'Chron. Age'
        ]

        _, ax = plt.subplots(figsize=(6, 2))

        y_pos = range(len(hrs_egfr))

        ax.errorbar(
            hrs_egfr,
            y_pos,
            xerr=[lowes_egfr, uppes_egfr],
            fmt='o',
            capsize=4
        )

        ax.axvline(
            1,
            color='gray',
            linestyle='--'
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_egfr)

        ax.set_xlabel('Hazard Ratio (exp(coef))')
        ax.set_title('eGFR + Age + AA')

        ax.set_ylim(-1, len(hrs_egfr))

        ax.figure.savefig("outputs/forest_egfr_age_aa.png", dpi=600, bbox_inches="tight")
        with plt.rc_context({"pdf.fonttype": 42}): ax.figure.savefig("outputs/forest_egfr_age_aa_181126.pdf", bbox_inches="tight")

        plt.tight_layout()
        plt.show()


        # ============================================================
        # 11. FOREST PLOT: LDL + AGE + AGE²
        # ============================================================

        hrs_ldl = [
            hr_ldl,
            hr_age2,
            hr_age
        ]

        lowes_ldl = [
            hr_ldl - lower_ldl,
            hr_age2 - lower_age2,
            hr_age - lower_age
        ]

        uppes_ldl = [
            upper_ldl - hr_ldl,
            upper_age2 - hr_age2,
            upper_age - hr_age
        ]

        labels_ldl = [
            'LDL > 130',
            'Age centered²',
            'Age centered'
        ]

        _, ax = plt.subplots(figsize=(6, 2))

        y_pos = range(len(hrs_ldl))

        ax.errorbar(
            hrs_ldl,
            y_pos,
            xerr=[lowes_ldl, uppes_ldl],
            fmt='o',
            capsize=4
        )

        ax.axvline(
            1,
            color='gray',
            linestyle='--'
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_ldl)

        ax.set_xlabel('Hazard Ratio (exp(coef))')
        ax.set_title('LDL + Age + Age²')

        ax.set_ylim(-1, len(hrs_ldl))

        plt.tight_layout()
        plt.show()


        # ============================================================
        # KAPLAN-MEIER STARTS HERE
        # ============================================================




        #kaplan meiner based on res age
        #iterate over 10 bins of chron age
        
        df_mod['decile_chron'] = pd.qcut(df_mod['Chron. Age'], q=10, labels=False)

        lowest_10_list = []
        highest_10_list = []



        for decile, group in df_mod.groupby('decile_chron'):
            print(f"Decile {int(decile) + 1}:")
            print(group, "\n")

            # kaplan-meier-plot upper and lower 10 percent
            # get lower and higher ten percent of age acceleration

            low_cutoff = group['res_age'].quantile(0.10)
            high_cutoff = group['res_age'].quantile(0.90)

            lowest_10 = group[group['res_age'] <= low_cutoff]
            highest_10 = group[group['res_age'] >= high_cutoff]

            lowest_10_list.append(lowest_10)
            highest_10_list.append(highest_10)

            # fit
            kmf_lowest = KaplanMeierFitter()
            kmf_highest = KaplanMeierFitter()

            # plot
            kmf_lowest.fit(lowest_10['time_to_event'], event_observed=lowest_10['event'], label=r'lowest 10% age acceleration')
            kmf_highest.fit(highest_10['time_to_event'], event_observed=highest_10['event'], label=r'highest 10% age acceleration')

            plt.figure(figsize=(6, 4))
            kmf_lowest.plot_survival_function(ci_show=True)
            kmf_highest.plot_survival_function(ci_show=True)

            plt.title('Kaplan–Meier Curves')
            plt.xlabel('Time to event [days]')
            plt.ylabel('Survival probability')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            #plt.show()
            plt.close()

        #make the plot for the combined top and bottom 10 percent
        kmf_lowest = KaplanMeierFitter()
        kmf_highest = KaplanMeierFitter()

        combined_lowest_10 = pd.concat(lowest_10_list)
        combined_highest_10 = pd.concat(highest_10_list)

        #"""
        # plot
        kmf_lowest.fit(combined_lowest_10['time_to_event'], event_observed=combined_lowest_10['event'], label=r'lowest 10% age acceleration')
        kmf_highest.fit(combined_highest_10['time_to_event'], event_observed=combined_highest_10['event'], label=r'highest 10% age acceleration')   
        plt.figure(figsize=(6, 4))
        kmf_lowest.plot_survival_function(ci_show=True, color='orange')
        kmf_highest.plot_survival_function(ci_show=True, color = 'blue')    
        plt.title('Kaplan–Meier Curves - combined deciles')
        plt.xlabel('Time to event [days]')
        plt.ylabel('Survival probability')
        
        # log rank test
        results = logrank_test(
          combined_lowest_10['time_to_event'], combined_highest_10['time_to_event'],
          event_observed_A=combined_lowest_10['event'], event_observed_B=combined_highest_10['event']
          )
        
        
        #write the p-value into the plot
        print(f"P-value (log-rank test): {results.p_value:.4e}")    
        plt.text(0, 0.8, f'Log-Rank Test: p= {results.p_value:.3e}', fontsize=10, bbox=dict(facecolor='white', alpha=0.5))
        


        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        #save combined decile plot
        plt.savefig("outputs/kaplanmeier_combined_deciles_181126.pdf", dpi=600, bbox_inches="tight", transparent=True)
        plt.savefig("outputs/kaplanmeier_combined_deciles_181126.png", dpi=600, bbox_inches="tight", transparent=True)
            
        plt.show()
        
      #  rint(f"Decile {int(decile) + 1}:")
      #  print(group, "\n")

        # upper and lower 10 percent
        # get lower and higher ten percent of age acceleration

        #group =  df_mod[(df_mod['Chron. Age'] >= 60) & (df_mod['Chron. Age'] <= 70)]

        #low_cutoff = group['res_age'].quantile(0.10)
        #high_cutoff = group['res_age'].quantile(0.90)

        #lowest_10 = group[group['res_age'] <= low_cutoff]
        #highest_10 = group[group['res_age'] >= high_cutoff]
        """
        # fit
        kmf_lowest = KaplanMeierFitter()
        kmf_highest = KaplanMeierFitter()

        # plot
        kmf_lowest.fit(lowest_10['time_to_event'], event_observed=lowest_10['event'], label=r'lowest 10% age acceleration')
        kmf_highest.fit(highest_10['time_to_event'], event_observed=highest_10['event'], label=r'highest 10% age acceleration')
        
        plt.figure(figsize=(6, 4))
        kmf_lowest.plot_survival_function(ci_show=True, color='orange')
        kmf_highest.plot_survival_function(ci_show=True, color = 'blue')
        
        results = logrank_test(
          lowest_10['time_to_event'], highest_10['time_to_event'],
          event_observed_A=lowest_10['event'], event_observed_B=highest_10['event']
          )

        print(f"P-value (log-rank test): {results.p_value:.4e}")

        plt.text(0, 0.5, f'Log-Rank Test: p= {results.p_value:.3e}', fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

        #plt.title('Kaplan–Meier Curves')
        plt.xlabel('Time to event [days]')
        plt.ylabel('Survival probability')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        #plt.savefig("outputs/kaplanmeier_3010.pdf", dpi=600, bbox_inches="tight", transparent=True)
        
        plt.show()
        """
        return hr_single, hr_comb_chron, hr_comb_resid, c_index_zz, c_index_chron, c_index_both
