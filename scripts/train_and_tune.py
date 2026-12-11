import yaml
import wandb
from  plots import scatter_plot_one_dataset, shap_beeswarm_plot, beta_bar_plot
from sklearn.model_selection import GroupKFold, train_test_split

import pickle

from sklearn.linear_model import ElasticNet
from model  import ModularNeuralNetwork


from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import pearsonr
import numpy as np
import math
from statistics import stdev
import pandas as pd

# imports for NN
import os
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import torch
import wandb
import yaml
from types import SimpleNamespace

import argparse
import random

import os
#os.environ["WANDB_MODE"] = "offline" # TODO: what effect does this have?
import numpy as np
import torch.nn as nn
import shap

import sys
from datamodule import ProteoDataModule, InnerFoldDataModule
from clock_paths import clock_output_root
import wandb

from datetime import datetime


# parse config
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()



class WrappedModel(nn.Module):
    def __init__(self, model):
        super(WrappedModel, self).__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if out.ndim == 1:
            out = out.unsqueeze(1)
        return out



def calc_ste(x):
    x_clean = x.dropna()
    n = len(x_clean)
    if n < 2:   # stdev benötigt mindestens 2 Werte
        return float('nan')
    return stdev(x_clean) / math.sqrt(n)


class ValidationScheme():
    def __init__(self, project_config):
        self.config = project_config
        

        # np and random 
        self.random_state = int(self.config.get("random_state", 42))
        np.random.seed(self.random_state)
        random.seed(self.random_state)

        # torch random state
        pl.seed_everything(self.random_state, workers=True)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

       


    def compute_average_for_metric_df(self, metric_name, df, groupby):
        #return df.groupby([groupby])[metric_name].transform(lambda x: np.mean(x)) # broadcasts to old number of rows
        return df.groupby(groupby)[metric_name].mean()
    
    def compute_ste_for_metric_df(self, metric_name, df, groupby):
        #return df.groupby([groupby])[metric_name].transform(calc_ste)
        return df.groupby([groupby])[metric_name].agg(calc_ste)

    def build_datamodule(self, fold):
        n_splits = self.config.get("n_splits", 5) # use one fold as test set and the rest as trian -> without the loop this leads to a simple train test split
        dm = ProteoDataModule(
            self.config, 
            n_splits=n_splits,
            fold=fold 
        )
        dm.prepare_data()

        if self.config.get("subset_to_cohorts"):
            dm.subset_datamodule_to_cohorts()


        dm.setup()
        return dm
    
    def build_fold_datamodule(self, proteodatamodule, inner_fold):
        train_patient_ID_outer = proteodatamodule.train_patient_ID # groups for the gkf
        train_dataset_outer = proteodatamodule.train_dataset # is already subset to the fold in the outer loop#
        batch_size = proteodatamodule.batch_size
        n_splits = proteodatamodule.n_splits
        fold = inner_fold # the only parameter that is not taken from the datamodule
        num_workers = proteodatamodule.num_workers

        # subset df to train idx
        train_set_df = proteodatamodule.df.iloc[proteodatamodule.train_idx]
        train_dataset_feature_cols = proteodatamodule.feature_cols

        dm = InnerFoldDataModule(train_dataset_outer, train_patient_ID_outer, batch_size, train_set_df,train_dataset_feature_cols, num_workers, n_splits, fold )
        dm.prepare_data()
        dm.setup()
        return dm
    
    def build_model(self,  run_config, datamodule):
        # run_config contains all hyperparameters
        if self.config["model"] == "ElasticNet":      
            return  ElasticNet(alpha=run_config["alpha"], l1_ratio=run_config["l1_ratio"], max_iter=run_config["max_epochs"], random_state=self.random_state) # .fit(X,y)
        elif self.config["model"] == "NN":
            age_in_days = self.config.get("target_column") == "age_in_days"
            return ModularNeuralNetwork(run_config, datamodule.input_dim, target_is_days=age_in_days)
        else:
            print(f'{self.config["model"]} not a valid model')
            return None
        
    def build_logger(self , fold_idx , validation_scheme):
        wandb_logger = WandbLogger(
                name=f"{self.config['experiment_name']}_{validation_scheme}", 
                project=self.config['wandb_project'],
                config=self.config
                )
        data_hyperparams = { 
            "fold": fold_idx,
            "age_cutoff": self.config.get("age_cutoff"),
            "dataset_name": self.config.get("dataset_name")
        }
        model_hyperparams = {}
        for param in self.get_hyperparmeter_list():
            model_hyperparams[param] = self.config.get(param)

        wandb_logger.log_hyperparams({**data_hyperparams, **model_hyperparams})
        return wandb_logger
        
    def get_hyperparmeter_list(self):
        if self.config["model"] == "ElasticNet":      
            return ["alpha" , "l1_ratio", "max_epochs"]
        elif self.config["model"] == "NN":
            return ["num_layers" , "first_hidden_dim", "layer_size_progression", "batch_size", "batch_normalization",  "max_epochs", "learning_rate", "learning_rate_scheduler",
                    "optimizer", "use_skip_connections", "activation", "loss" , "l1_lambda", "weight_decay", "dropout_rate" ]
        else:
            print(f'{self.config["model"]} not a valid model')
            return None
        
    def get_dataset_for_sklearn(self, dm, train):
        if train:
            dataset = dm.train_dataset
        else:
            dataset = dm.val_dataset
        
        features, target_col, indices = dataset.tensors

        features = features.cpu().numpy()
        target_col = target_col.cpu().numpy()
        indices = indices.cpu().numpy()

        # patient_id and cohort 
        cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
        dataset_meta = dm.df.iloc[indices][[patient_ID_id_column_name, cohort_column_name]]
        dataset_patient_id = dataset_meta[patient_ID_id_column_name].values
        dataset_cohort=dataset_meta[cohort_column_name].values

        return features, target_col, dataset_patient_id, dataset_cohort
    
    def compute_metrics(self, targets , preds):
        r2 = r2_score(targets, preds)
        pearson, _ = pearsonr(targets, preds)

        if self.config.get("target_column") == "age_in_days": # MAE always returned in years, no matter if target is days or years
            year_constant_array = np.full(1 , 365.25)
            targets = targets /year_constant_array
            preds = preds /year_constant_array
        mae = mean_absolute_error(targets, preds)
        return r2, pearson, mae

    def set_fold_df(self, fold_idx, patient_id, fold_cohort, fold_targets, fold_preds):
        return pd.DataFrame({
            "fold": fold_idx,
            "patient_id": patient_id,
            "fold_cohort": fold_cohort,
            "target": fold_targets,
            "prediction": fold_preds
        })
        
    def set_metrics_dict(self, fold_idx, r2_train, r2_val, pearson_train, pearson_val, mae_train, mae_val):
        return {
            "fold": fold_idx,
            "r2_train": r2_train,
            "r2_val": r2_val,
            "pearson_train": pearson_train,
            "pearson_val": pearson_val,
            "mae_train": mae_train,                                   
            "mae_val": mae_val
        }

    def get_cohort_and_patient_id (self):
        with open(self.config.get("datasets_config_file"), 'r') as file:
            both_datasets_config  = yaml.safe_load(file)

        dataset_name =  self.config.get("dataset_name")
        dataset_config =  both_datasets_config.get(dataset_name) # extract dictionary from datasets_config which corresponds to the given dataset name.

        patient_ID_id_column_name = dataset_config["patient_ID"]
        cohort_column_name = dataset_config["cohort_column"]
        return cohort_column_name, patient_ID_id_column_name
    
    def get_all_protein_names(self, dm):
        return dm.feature_cols

    def train_and_eval_fold_sklearn(self, model , dm, wandb_logger, fold_idx, compute_shap = True):
        '''
        one set of hyperparameters, one fold
        wandb run already initialized
        works for sweeps and regular training
        compute_shap in each fold. Beta values are obtained once after training 
        '''

        # train
        #X_train, X_train, indices_train = self.get_dataset_for_sklearn(dm, train =True)
        X_train, train_targets, train_patient_id, train_cohort =  self.get_dataset_for_sklearn(dm, train =True)
        model.fit(X_train, train_targets)

        # get predictions
        #fold_preds, fold_targets, fold_indices = [], [], []
        #X_val, fold_targets, fold_indices = self.get_dataset_for_sklearn(dm, train =False)
        X_val, fold_targets, val_patient_id, val_cohort = self.get_dataset_for_sklearn(dm, train =False)
        fold_preds = model.predict(X_val)

        r2_val, pearson_val, mae_val = self.compute_metrics(fold_targets , fold_preds) # validation performance
        train_preds = model.predict(X_train)
        r2_train, pearson_train, mae_train = self.compute_metrics(train_targets , train_preds)

        #fold_df = self.set_fold_df(fold_idx, fold_indices, fold_targets, fold_preds)
        fold_df = self.set_fold_df(fold_idx, val_patient_id, val_cohort, fold_targets, fold_preds)

        metrics_dict = self.set_metrics_dict(fold_idx, r2_train, r2_val, pearson_train, pearson_val, mae_train, mae_val)

        print(f"number of train samples {len(train_targets)}")
        print(f"first train sample {train_patient_id[0]} : {train_cohort[0]} ")
        print(f"number of validation samples {len(fold_targets)}")
        print(f"first val sample {val_patient_id[0]} : {val_cohort[0]} ")
        if wandb_logger:
            wandb.log(metrics_dict) 

        if compute_shap:
            # computed for validation dataset

            explainer = shap.LinearExplainer(model, X_val)
            shap_values = explainer(X_val)
            shap_values = shap_values.values
            # X_val is np.array
            print(f" after eplain \n {shap_values}")

            # if isinstance(shap_values, list):
            #     shap_values = shap_values[0]
            # print(f" after isinstance \n {shap_values}")
            # shap_values = np.asarray(shap_values)
            # print(f" after np as.array \n {shap_values}")
            # if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
            #     shap_values = shap_values[..., 0]
            # print(f" after ndim == 3 \n {shap_values}")

            protein_columns = dm.feature_cols
            #print(shap_values)
            # Save SHAP values with metadata
            shap_df = pd.DataFrame(shap_values, columns=protein_columns)
            
            #print(shap_df.head())
            
            # Attach metadata (order corresponds exactly to X_val_full)
            cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
            shap_df[patient_ID_id_column_name] = val_patient_id
            shap_df[cohort_column_name] = val_cohort
            shap_df["fold"] = fold_idx



            # betas_df = pd.DataFrame({
            #     "coefficients": model.coef_,
            #     "protein": self.get_all_protein_names(dm) 
            # })
        else:
            shap_df = pd.DataFrame()
        return metrics_dict, fold_df, shap_df, model


    def train_and_eval_fold_NN(self, model , dm, wandb_logger, fold_idx, compute_shap=True):
        '''
        one set of hyperparameters, one fold
        wandb run already initialized
        works for sweeps and regular training
        not_tune ->  SHAP values computed
        '''
        # TODO inlcude checkpint call back and early stopping as an option
        # Earky stopping and checkpoint callbocks
        early_stopping = self.config.get("use_early_stopping")
        if early_stopping:
            early_stop_callback = EarlyStopping(
                monitor='val_loss',
                patience=20, # TODO: make this tunable ??
                mode='min'
            )

            checkpoint_callback = ModelCheckpoint(
                dirpath=self.config['ckpt_path'],
                filename=f"{self.config['experiment_name']}_fold{fold_idx}" + "-{epoch}-{val_loss:.4f}",
                save_top_k=1,
                monitor='val_loss',
                mode='min'
            )
            trainer = pl.Trainer(
                max_epochs=self.config['max_epochs'],
                logger = wandb_logger,
                log_every_n_steps=1,
                callbacks=[early_stop_callback, checkpoint_callback],
                enable_checkpointing=True,
                num_sanity_val_steps=0,
                precision="32-true",
                deterministic=True,
                enable_progress_bar=False
            )
        else:
            trainer = pl.Trainer(
                max_epochs=self.config['max_epochs'], 
                logger = wandb_logger,
                log_every_n_steps=1,
                precision="32-true",
                deterministic=True,
                num_sanity_val_steps=0,
                enable_progress_bar=False, 
                ) 
        trainer.fit(model, datamodule=dm) # train

        if early_stopping:
            best_ckpt = checkpoint_callback.best_model_path
            print(f"Best checkpoint for fold {fold_idx}: {best_ckpt}")
            # Reload the best model

            age_in_days = self.config.get("target_column") == "age_in_days" 
            best_model = ModularNeuralNetwork.load_from_checkpoint(
                best_ckpt,
                model_config=self.current_run_config,
                input_dim=dm.input_dim,
                target_is_days=age_in_days
            )
        else:
            best_model = model


        

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Used device: {device}")

        best_model.to(device)
        best_model.eval()
        #predictions = []
        # get predictions+
        #fold_preds, fold_targets, fold_indices = [], [], []
        fold_preds, fold_targets = [], []
        fold_zz, fold_cohort = [], []  # Lists to store the actual IDs
        X_list = [] # For SHAP
        with torch.no_grad():
            for x, y, idx in dm.val_dataloader():
                x = x.to(device)
                preds = best_model(x)
                #preds = torch.argmax(preds, dim=1)

                # Store predictions/targets
                fold_preds.extend(preds.cpu().numpy().flatten())
                fold_targets.extend(y.cpu().numpy().flatten())
                #fold_indices.extend(idx.cpu().numpy())

                batch_indices = idx.cpu().numpy()
                cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
                batch_meta = dm.df.iloc[batch_indices][[patient_ID_id_column_name, cohort_column_name]]
                #batch_meta = dm.df.iloc[batch_indices][['zz_nr_DigiMed_Bayern', 'Cohort']]
                fold_zz.extend(batch_meta[patient_ID_id_column_name].values)
                #fold_zz.extend(batch_meta['zz_nr_DigiMed_Bayern'].values)
                fold_cohort.extend(batch_meta[cohort_column_name].values)
                #fold_cohort.extend(batch_meta['Cohort'].values)

                # FIX: Extract actual metadata using the current batch indices
                # idx contains indices for the sorted/filtered dm.df
                if compute_shap:
                    # Store SHAP inputs
                    X_list.append(x.cpu().numpy())

                # --- predictions ---
                # fold_preds.extend(preds.cpu().numpy())
                # fold_targets.extend(y.cpu().numpy())
                # fold_indices.extend(idx.cpu().numpy())
                #predictions.append(preds)
        if compute_shap: 
            # Combine validation inputs for SHAP
            X_val_full = np.vstack(X_list)
        # compute metrics
        #fold_preds = np.array(fold_preds).squeeze()
        #fold_targets = np.array(fold_targets).squeeze()

        # r2_val = r2_score(fold_targets, fold_preds)
        # pearson_val, _ = pearsonr(fold_targets, fold_preds)
        # mae_val = mean_absolute_error(fold_targets, fold_preds)

        # Calculate Metrics
        print(f"number of validation samples {len(fold_targets)}")
        r2_val, pearson_val, mae_val = self.compute_metrics(fold_targets , fold_preds)


        # collect training prediction
        train_preds, train_targets = [], []
        with torch.no_grad():
            for x, y, idx in dm.train_dataloader():
                x = x.to(device)
                p = best_model(x)
                train_preds.extend(p.cpu().numpy().flatten())
                train_targets.extend(y.cpu().numpy().flatten())

        # train_preds = np.array(train_preds).squeeze()
        # train_targets = np.array(train_targets).squeeze()

        # r2_train = r2_score(train_targets, train_preds)
        # pearson_train, _ = pearsonr(train_targets, train_preds)
        # mae_train = mean_absolute_error(train_targets, train_preds)
        print(f"number of training samples {len(train_targets)}")
        r2_train, pearson_train, mae_train = self.compute_metrics(train_targets , train_preds)

        # fold_df = pd.DataFrame({
        #     "fold": fold_idx,
        #     "index": fold_indices,
        #     "target": fold_targets,
        #     "prediction": fold_preds
        # })
        fold_df = self.set_fold_df(fold_idx, fold_zz, fold_cohort, fold_targets, fold_preds)
        
        # metrics_dict = {
        #     "fold": fold_idx,
        #     "r2_train": r2_train,
        #     "r2_val": r2_val,
        #     "pearson_train": pearson_train,
        #     "pearson_val": pearson_val,
        #     "mae_train": mae_train,                                   
        #     "mae_val": mae_val
        # }
        metrics_dict = self.set_metrics_dict(fold_idx, r2_train, r2_val, pearson_train, pearson_val, mae_train, mae_val)

        if wandb_logger:
            trainer.logger.experiment.log(metrics_dict)

        shap_df = pd.DataFrame()
        if compute_shap: # code from Raphael
            # --- SHAP Calculation ---
            X_tensor = torch.tensor(X_val_full, dtype=torch.float32).to(device)

            wrapped_model = WrappedModel(best_model)
            print(f"Model is wrapped: before explainer {X_tensor.shape}")

            if self.config["layer_size_progression"] != "same" and self.config["num_layers"] > 1 and self.config["use_skip_connections"]: # deep explainer fails, for custom arch with skip conenctions that have not the same size
                print("Using Gradient Explainer")
                explainer_nn = shap.GradientExplainer(wrapped_model, X_tensor)
                shap_values_nn = explainer_nn.shap_values(X_tensor)
            else:
                explainer_nn = shap.DeepExplainer(wrapped_model, X_tensor) # case for most models
                shap_values_nn = explainer_nn.shap_values(X_tensor, check_additivity=False)

            if isinstance(shap_values_nn, list):
                shap_values_nn = shap_values_nn[0]

            shap_values_nn = np.asarray(shap_values_nn)

            if shap_values_nn.ndim == 3 and shap_values_nn.shape[-1] == 1:
                shap_values_nn = shap_values_nn[..., 0]


            protein_columns = dm.feature_cols

            # Save SHAP values with metadata
            shap_df = pd.DataFrame(shap_values_nn, columns=protein_columns)
            
            # Attach metadata (order corresponds exactly to X_val_full)
            cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
            shap_df[patient_ID_id_column_name] = fold_zz
            #shap_df["zz_nr_DigiMed_Bayern"] = fold_zz
            shap_df[cohort_column_name] = fold_cohort
            #shap_df["Cohort"] = fold_cohort
            shap_df["fold"] = fold_idx

        return metrics_dict, fold_df, shap_df , best_model






class FixedHyperparametersScheme(ValidationScheme):

    def __init__(self, project_config):
        super().__init__(project_config)     
        self.current_run_config = project_config   

    def run(self, cross_validation = True): 
        n_splits = self.config.get("n_splits", 10)
        all_predictions = []   # collects results of all folds
        metrics_all_folds = []

        #collect all shap values in one dataframe subjects + proteins
        shap_df = pd.DataFrame()

        # output directory
        exp_name = self.config.get("experiment_name", "exp") + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_folder = os.path.join(clock_output_root(self.config), exp_name)
        os.makedirs(exp_folder, exist_ok=True) # creates output folder, if it does not yet exist

        if cross_validation:
            for fold_idx in range(n_splits):
                print(f"\nStarting fold {fold_idx + 1}/{n_splits} - Cross Validation") 
                metrics_all_folds, all_predictions, shap_df, dm = self.run_one_fold_no_tuning( fold_idx, all_predictions , metrics_all_folds ,shap_df ,"CrossValidation", exp_folder)

        else:
            fold_idx = 0 # this is the only difference to the CV class. no loop over the folds
            print(f"\nStarting Simple Datasplit")
            metrics_all_folds, all_predictions, shap_df, dm = self.run_one_fold_no_tuning(fold_idx, all_predictions , metrics_all_folds ,shap_df, "DataSplit", exp_folder)

        

        predictions_df = pd.concat(all_predictions, ignore_index=True)
        predictions_df.to_csv(f"{exp_folder}/predictions.csv", index=False)
        #performace measures
        pd.DataFrame(metrics_all_folds).to_csv(f"{exp_folder}/fold_metrics.csv",   index=False)

        

        # always save shap values
        #if self.config["model"] == "NN":
        # shap df is sorted in run
        # Save SHAP
        
        

        # if sklearn get betas for a model that was fitted on the entire dataset
        if  self.config["model"] != "NN": # some sklearn model
            # Save beta

            # TODO: what betas to save
            betas_df = self.obtain_betas_on_entire_dataset()
            beta_output_file = config.get("output_file", f"{exp_folder}/beta_values_all_folds.csv") 
            os.makedirs(os.path.dirname(beta_output_file), exist_ok=True)
            betas_df.to_csv(beta_output_file, index=False) # can be shap or beta
            print(f"Beta values for all folds saved to: {beta_output_file}")
            # beta plot
            beta_bar_plot(betas_df, exp_folder, dm)

            shap_title = f"""Top Proteins in {self.config["model"]}"""
        else:
            shap_title = "Top Proteins in Neural Network"

        shap_output_file = config.get("output_file", f"{exp_folder}/shap_values_all_folds.csv")
        os.makedirs(os.path.dirname(shap_output_file), exist_ok=True)
        shap_df.to_csv(shap_output_file, index=False) # can be shap or beta
        print(f"SHAP values for all folds saved to: {shap_output_file}")
        #beeswarm
        shap_beeswarm_plot(shap_df, dm, exp_folder, title=shap_title)

        # plot predictions
        y_true = predictions_df["target"].to_numpy()
        y_pred = predictions_df["prediction"].to_numpy()
        scatter_plot_one_dataset((y_true, y_pred), f"{self.config.get('dataset_name')} predictions" ,exp_folder, self.config.get("dataset_name"), age_in_days = (self.config.get("target_column") == "age_in_days"))

        # save project config to output folder
        with open(f"{exp_folder}/config.yaml", 'w') as file:
            yaml.dump(self.config, file, default_flow_style=False)


    def get_comeplte_dataset_for_sklearn(self, dm):
        dataset, _ = dm.complete_dm_dataloader_and_dataset()
        features, target_col, indices = dataset.tensors

        features = features.cpu().numpy()
        target_col = target_col.cpu().numpy()
        indices = indices.cpu().numpy()

        # patient_id and cohort 
        cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
        dataset_meta = dm.df.iloc[indices][[patient_ID_id_column_name, cohort_column_name]]
        dataset_patient_id = dataset_meta[patient_ID_id_column_name].values
        dataset_cohort=dataset_meta[cohort_column_name].values

        return features, target_col, dataset_patient_id, dataset_cohort
    
    def obtain_betas_on_entire_dataset(self):
        dm = self.build_datamodule(fold=1) #fold does not matter if 
        print(f"entire dataset {dm.features.shape}")
        model = self.build_model(self.config , dm)

        X_train, train_targets, train_patient_id, train_cohort =  self.get_comeplte_dataset_for_sklearn(dm)
        model.fit(X_train, train_targets) # fit one model on entire dataset -> extract betas

        betas_df = pd.DataFrame({
            "coefficients": model.coef_,
            "protein": self.get_all_protein_names(dm) 
        })

        return betas_df



    def run_one_fold_no_tuning(self, fold_idx, all_predictions , metrics_all_folds , shap_values_all_folds, validation_scheme, exp_folder): 
        '''
        train_and_validate if no tuning is done
        '''
        # all_predictions = []   # collects results of all folds
        # metrics_all_folds = []

        run_name = validation_scheme
        wandb.init(
            project=self.config['wandb_project'],  
            config=self.config,
            group = self.config['experiment_name'],
            job_type=run_name,
        )
        #print(f"\nstarting {validation_scheme}")
        dm = self.build_datamodule(fold=fold_idx) # not iterating over the folds creates a simple train test split

        #transformed_config = SimpleNamespace(**self.config) # to allow acces like config.column_name
        #model = self.build_model(self.config , dm) # config contains all necessary hyperparameters
        model = self.build_model(self.config , dm)
        wandb_logger = None
        if self.config.get("use_wandb", True):
            wandb_logger = self.build_logger(fold_idx, validation_scheme)

        if self.config["model"] == "NN":
            train_and_tune_function = self.train_and_eval_fold_NN 
        else:
            train_and_tune_function = self.train_and_eval_fold_sklearn         
        
        metrics_dict, fold_df, shap_df , best_model = train_and_tune_function(model, dm, wandb_logger, fold_idx, True)
        
        # save model
        with open(f"""{exp_folder}/{self.config["model"]}_fold{fold_idx+1}.pkl""", "wb") as f:
            pickle.dump(best_model, f)
        metrics_all_folds.append(metrics_dict) 
        all_predictions.append(fold_df)
        
        shap_values_all_folds = pd.concat([shap_values_all_folds, shap_df], ignore_index=True) # shap_values_all_folds is pd.df
        wandb.finish()

        # sort if is the last fold
        if (fold_idx + 1)  == self.config.get("n_splits", 10):
            cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
            #shap_sorted = kora_df[["Cohort" ,"zz_nr_DigiMed_Bayern" ]].merge(shap_df, on = ["Cohort" ,"zz_nr_DigiMed_Bayern" ], how= "left")
            # 
            #if self.config["model"] == "NN": #betas are sorted elsewhere
            # sort shap values (for NN and sklearn models)
            shap_values_all_folds = dm.df[[cohort_column_name ,patient_ID_id_column_name]].merge(shap_values_all_folds, on = [cohort_column_name ,patient_ID_id_column_name ], how= "left")

        return metrics_all_folds, all_predictions, shap_values_all_folds,  dm


   
class TuneScheme(ValidationScheme):
    # Returns best hyperparameter (per fold if nested cv)
    # returns best hyperparameters  NOT yet the performance
    # in order to obtain the performance of the best hyperparameters an instance of a FixedHyperparametersScheme must be called
    def __init__(self, project_config):
        super().__init__(project_config)    

        self.fold_metrics = {}# contains for all hyperparameter combinations a dictionary of all metrics over all folds
        #self.count= 1

        self.best_hyperparameters = None
        self.metrics_all_folds = []
        self.current_run_config = None

    def set_hyperparam_to_config_if_in_runconfig(self, run_config, hyperparameter_name):
        if hyperparameter_name in run_config.keys():
            self.config[hyperparameter_name]  =  run_config[hyperparameter_name]

    def tune(self, tune_scheme):
        ''' 
        :param tune_scheme: "split", "cv", "split_nested_cv" ( "nested_cv" NOT FULLY IMPLEMTENTED)
        '''
        use_fold_dataset = False
        match tune_scheme:
            case "split":
                n_split_outer = n_split_inner = 1
            case "cv":
                n_split_outer = 1
                n_split_inner = self.config.get("n_splits", 10)
                # the indices are set like for the split_nested_cv to ensure correct averaging of the performance BUT the entire dataset is used, since use_fold_dataset is False
            case "nested_cv":
                n_split_outer = n_split_inner = self.config.get("n_splits", 10)
                use_fold_dataset = True
            case "split_nested_cv":
                n_split_outer = 1
                n_split_inner = self.config.get("n_splits", 10)
                use_fold_dataset = True
            case _:
                n_split_outer = None
                n_split_inner = None
                print(f" '{tune_scheme}' is not a valid tune tune_scheme")
        
                
        sweep_config = self.config["sweep"]

        sweep_id = wandb.sweep(
            sweep_config,
            project=self.config["wandb_project"],
        )

    
        def wrap(config=None): # one hyperparameter set -> train all folds
            for idx_outer in range(n_split_outer): # for split, cv this is ignored
                # for one hyperparameter set all inner or normal cv folds folds
                with wandb.init(config=config, project=self.config['wandb_project'] , group=tune_scheme  ) as run: # config is set by Sweep Controller                run_config = run.config
                    run_config = run.config
                    # update config with current batch_size and max_epochs
                    self.set_hyperparam_to_config_if_in_runconfig(run_config, "max_epochs")
                    self.set_hyperparam_to_config_if_in_runconfig(run_config, "batch_size")
                    self.set_hyperparam_to_config_if_in_runconfig(run_config, "use_early_stopping")

                    self.current_run_config = run_config # for early stopping
                    # self.config["max_epochs"]  =  run_config.max_epochs
                    # self.config["batch_size"]  =  run_config.batch_size
                    # self.config["use_early_stopping"]  =  run_config.use_early_stopping
                    

                    # now setup datamodel and folds ect.
                    all_folds_metrics = pd.DataFrame() # this is averaged over in the end
                    
                    for idx_inner in range(n_split_inner):
                        print(f"\nStarting inner fold {idx_inner + 1}/{n_split_inner} in the outer fold {idx_outer+1}/{n_split_outer} - {tune_scheme}")
                        
                        if use_fold_dataset: # for nested tuning, no matter if outer loop is only a split or a k-loop
                            entire_dm = self.build_datamodule(fold=idx_outer) # the outer fold index to seperate the hold_out dataset
                            dm = self.build_fold_datamodule(proteodatamodule=entire_dm, inner_fold=idx_inner)
                        else:
                            print("-- using complete dataset --")
                            dm = self.build_datamodule(fold=idx_inner)
                        model = self.build_model(run_config , dm) # config contains all necessary hyperparameters

                        fold_string = f"I:{idx_inner + 1}/{n_split_inner} - O:{idx_outer+1}/{n_split_outer}"
                        metrics_dict = self.run_one_fold_with_tuning(model, dm,  fold_string , tune_scheme ) 
                        metrics_dict["idx_outer"] = idx_outer # metrics_dict contains scalars from one fold, one hyperparameter combo -> only one measurment
                        metrics_dict["idx_inner"] = idx_inner
                        if all_folds_metrics.empty:
                            all_folds_metrics = pd.DataFrame([metrics_dict])
                        else:
                            all_folds_metrics =  pd.concat([all_folds_metrics, pd.DataFrame([metrics_dict])], ignore_index=True)

                    self.log_average_and_ste_all_metrics(all_folds_metrics, group_by="idx_outer")
                   

        wandb.agent( # goes over all hyperparameter combinations
            sweep_id,
            function = wrap,
            count = self.config.get("c" , 10) if sweep_config.get("method") != "grid" else None
        )

        wandb.finish() # stop agent


        # save best hyperparameters for each outer fold (1 or k hyperparameter combinations)
        # TODO: make work for nested_cv -> right now only returns one best hyperparameter, not k vor nested cv
        api = wandb.Api()
        sweep = api.sweep(sweep_id)
        best_run = sweep.best_run()   # based on sweep metric + goal
        self.best_hyperparameters = best_run.config

        # save best hyperparameters to folder
        print(f"best-config: {self.best_hyperparameters}")

        exp_name = self.config.get("experiment_name", "exp") + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_folder = os.path.join(clock_output_root(self.config), exp_name)
        os.makedirs(exp_folder, exist_ok=True) # creates output folder, if it does not yet exist

        self.best_hyperparams_config = self.config
        del self.best_hyperparams_config["sweep"] # will be replaced with the best configurations
        for key, value in self.best_hyperparameters.items():
                self.best_hyperparams_config[key] = value

        #yaml_best_hyperparameters = yaml.dump(self.best_hyperparams_config, default_flow_style=False)
        with open(f"{exp_folder}/best_hyperparameter_config.yaml", 'w') as file:
            yaml.dump(self.best_hyperparams_config, file, default_flow_style=False)


    def log_average_and_ste_all_metrics(self, all_folds_metrics, group_by):
        out = pd.DataFrame()
        for m in ["r2_train" , "r2_val" , "pearson_train" , "pearson_val" , "mae_train" , "mae_val"]:
            out[f"average_{m}"] = self.compute_average_for_metric_df(m, all_folds_metrics, group_by) # returns df column
            out[f"ste_{m}"] =self.compute_ste_for_metric_df(m, all_folds_metrics, group_by) # returns df column
        
        print(f"out in log_average {out}")
        wandb.log(out.iloc[0].to_dict()) # dictionary without index, has only one line, average over inner loop of one outer fold
        # replace sweep key with the best hyperparameters
        



    def run_one_fold_with_tuning(self, model , dm, fold_idx,  validation_scheme): 
        '''
        train_and_validate if tuning is done
        '''

        wandb_logger = None
        if self.config.get("use_wandb", True):
            wandb_logger = self.build_logger(fold_idx, validation_scheme)

        if self.config["model"] == "NN":
            train_and_tune_function = self.train_and_eval_fold_NN 
        else:
            train_and_tune_function = self.train_and_eval_fold_sklearn         
        
        metrics_dict, fold_df, _ , best_model = train_and_tune_function(model, dm, wandb_logger, fold_idx, False) # False is for compute shap or compute betas
        
        return metrics_dict # one fold, one hyperparameter combo -> one line
        # compute average and log

       # TODO, what to with all those outputs
        #self.metrics_all_folds.append(metrics_dict) 
        # all_predictions.append(fold_df)
        # return metrics_all_folds, all_predictions, shap_df
        
if __name__ == "__main__":

    #tune_complete_KORA = '/home/icb/sophie.pusch/proteomic_ageing_clocks_teamwork/users/sophie/configs/KORA_complete_tune_config.yaml'
    #fixed_NN_path = '/home/icb/sophie.pusch/proteomic_ageing_clocks_teamwork/users/sophie/configs/fixed_NN_config.yaml'
    # tune_NN_file_path =   '/home/icb/sophie.pusch/proteomic_ageing_clocks_teamwork/users/sophie/configs/tune_NN_config.yaml'
    # fixed_Elastic_net_path = '/home/icb/sophie.pusch/proteomic_ageing_clocks_teamwork/users/sophie/configs/fixed_En_config.yaml'

    config_path = args.config
    with open(config_path, 'r')as file:
        config = yaml.safe_load(file)

    if config.get("tune_scheme"):
        print("TUNING\n----------------------")
        scheme = TuneScheme(config)
        scheme.tune(config.get("tune_scheme"))
    else:
        scheme = FixedHyperparametersScheme(config)
        if config["fixed_hyperparameters_with_crossvalidation"]:
            print("CROSS VALIDATION COMPLETE\n----------------------")
            scheme.run(cross_validation=True)
        else:
            print("DATA SPLIT COMPLETE\n----------------------")
            scheme.run(cross_validation=False)


    print("-------------------------------\n-------------------------------\n\n")
