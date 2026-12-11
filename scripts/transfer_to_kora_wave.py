"""Apply a trained KORA clock to a held-out examination wave."""

from datamodule import ProteoDataModule
from clock_paths import clock_output_root
import yaml
import pickle
from sklearn.metrics import r2_score, mean_absolute_error
from statistics import stdev
from scipy.stats import pearsonr
import pandas as pd
import torch
import numpy as np
import math
import random
import pytorch_lightning as pl
from model  import ModularNeuralNetwork
import torch.nn as nn
import shap
import os

from plots import shap_beeswarm_plot

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' # for determinism

def calc_ste(x):
    x_clean = x.dropna()
    n = len(x_clean)
    if n < 2:   # stdev benötigt mindestens 2 Werte
        return float('nan')
    return stdev(x_clean) / math.sqrt(n)


class WrappedModel(nn.Module):
    def __init__(self, model):
        super(WrappedModel, self).__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if out.ndim == 1:
            out = out.unsqueeze(1)
        return out


class KoraWaveTransfer:
    def __init__(self, config_for_model,  config_for_target_wave):

        self.target_config = config_for_target_wave
        print(f"target dataset {self.target_config['dataset_name']}")
        self.model_config = config_for_model
        print(f"source model dataset {self.model_config['dataset_name']}")

        # np and random 
        self.random_state = int(self.target_config.get("random_state", 42))
        np.random.seed(self.random_state)
        random.seed(self.random_state)

        # torch random state
        pl.seed_everything(self.random_state, workers=True)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


        

    def get_dataset_for_sklearn(self, dm):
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
    

    def build_datamodule(self,  fold):
        n_splits = self.target_config.get("n_splits", 5) # use one fold as test set and the rest as trian -> without the loop this leads to a simple train test split
        dm = ProteoDataModule(
            self.target_config,
            n_splits=n_splits,
            fold=fold 
        )
        dm.prepare_data()

        if self.target_config.get("subset_to_cohorts"):
            dm.subset_datamodule_to_cohorts()

        dm.setup()
        return dm
    
    def compute_metrics(self, targets , preds):
        r2 = r2_score(targets, preds)
        pearson, _ = pearsonr(targets, preds)

        if self.target_config.get("target_column") == "age_in_days": # MAE always returned in years, no matter if target is days or years
            year_constant_array = np.full(1 , 365.25)
            targets = targets /year_constant_array
            preds = preds /year_constant_array
        mae = mean_absolute_error(targets, preds)
        return r2, pearson, mae
    
    def bootstrap(self, targets, preds):
        # targets and preds need to be np arrays
        r2_boot, mae_boot, pearson_boot = [], [], []

        # 
        indices = range(len(targets))
        n = len(indices)

        n_bootrap = 10000 
        for i in range(n_bootrap): 
            # if (i+1) % 1000 == 0:
            #     print("Bootstrap: " + str(i+1))

            bootstrap_indices = np.random.choice(indices, size=n , replace=True) # seed is set

            y_true_sample = [targets[i] for i in bootstrap_indices]
            y_pred_sample = [preds[i] for i in bootstrap_indices]

            r2, pearson, mae = self.compute_metrics(y_true_sample, y_pred_sample)

            r2_boot.append(r2)
            mae_boot.append(mae)
            pearson_boot.append(pearson)

        # calculate error -  in bootstrap the SD is the sample STE
        # r2_ste = np.std(r2_boot)
        # mae_ste = np.std(mae_boot)
        # peason_ste = np.std(pearson_boot)

        bootstrap_names = [f"bootstrap {b+1}" for b in range(n_bootrap)] 
        return r2_boot, mae_boot, pearson_boot, bootstrap_names
            




    def set_performance_df(self, dataset_name, patient_id, fold_cohort, fold_targets, fold_preds):
        return pd.DataFrame({
            "dataset_name": dataset_name,
            "patient_id": patient_id,
            "fold_cohort": fold_cohort,
            "target": fold_targets,
            "prediction": fold_preds
        })
        
    def set_metrics_dict(self, r2, pearson, mae):
        return {
            "sample_name": ["Mean"],
            "r2": [r2],
            "pearson": [pearson],
            "mae": [mae]
        }
    
    def get_cohort_and_patient_id (self ):
        with open(self.target_config.get("datasets_config_file"), 'r') as file:
            both_datasets_config  = yaml.safe_load(file)

        dataset_name =  self.target_config.get("dataset_name")
        dataset_config =  both_datasets_config.get(dataset_name) # extract dictionary from datasets_config which corresponds to the given dataset name.

        patient_ID_id_column_name = dataset_config["patient_ID"]
        cohort_column_name = dataset_config["cohort_column"]
        return cohort_column_name, patient_ID_id_column_name


    

    def transfer(self, model_dir, best_fold, clock_name, target_name):
        # 
        #self.target_config["limit_rows"] = 100 # TODO remove!!!!!!!!!!!!!

        target_dm = self.build_datamodule( best_fold - 1) # best fold is in range 1:10 , but dm need range 0:9. Since I am not splitting the data the specified fold here makes no difference

        path_to_model = f"""{model_dir}/{self.model_config["model"]}_fold{best_fold}.pkl""" # best fold 1-10
        print(f" loading model {path_to_model}")
        

        # load model
        with open(path_to_model, "rb") as m: 
            model = pickle.load(m)
        if self.model_config["model"] == "NN":
            # load Modualar NN and compute SHAP values
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Used device: {device}")

            model.to(device)
            model.eval()

            target_predictions = []
            target_ages = []
            target_patient_ids, target_cohorts = [], []  # Lists to store the actual IDs

            X_list = [] # For SHAP

            with torch.no_grad():
                _, dataloader = target_dm.complete_dm_dataloader_and_dataset()
                for x, y, idx in dataloader:
                    x = x.to(device)
                    preds = model(x)

                    # Store predictions/targets
                    target_predictions.extend(preds.cpu().numpy().flatten())
                    target_ages.extend(y.cpu().numpy().flatten())

                    # Meta Data
                    batch_indices = idx.cpu().numpy()
                    cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
                    batch_meta = target_dm.df.iloc[batch_indices][[patient_ID_id_column_name, cohort_column_name]]
                    target_patient_ids.extend(batch_meta[patient_ID_id_column_name].values)
                    target_cohorts.extend(batch_meta[cohort_column_name].values)

                    X_list.append(x.cpu().numpy())


            X_val_full = np.vstack(X_list)
            target_r2, target_pearson, target_mae = self.compute_metrics(target_ages , target_predictions) # validation performance

            # print(f"length all targets {len(target_ages)}")
            # print(f"length all preds {len(target_predictions)}")

            #print("start compute shap values")

            # compute SHAP
            shap_df = pd.DataFrame()
            X_tensor = torch.tensor(X_val_full, dtype=torch.float32).to(device)

            wrapped_model = WrappedModel(model)
            explainer_nn = shap.DeepExplainer(wrapped_model, X_tensor)
            shap_values_nn = explainer_nn.shap_values(X_tensor, check_additivity=False)

            if isinstance(shap_values_nn, list):
                shap_values_nn = shap_values_nn[0]

            shap_values_nn = np.asarray(shap_values_nn)

            if shap_values_nn.ndim == 3 and shap_values_nn.shape[-1] == 1:
                shap_values_nn = shap_values_nn[..., 0]

           
            protein_columns = target_dm.feature_cols

            # Save SHAP values with metadata
            shap_df = pd.DataFrame(shap_values_nn, columns=protein_columns)
            
            # Attach metadata (order corresponds exactly to X_val_full)
            cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
            shap_df[patient_ID_id_column_name] = target_patient_ids
            #shap_df["zz_nr_DigiMed_Bayern"] = fold_zz
            shap_df[cohort_column_name] = target_cohorts
            #shap_df[cohort_column_name] = fold_cohort
            shap_df["dataset_name"] = target_name

        else:
            # it it sklearn
            # load sklearn Model and compute betas and sort them
            
            target_features, target_ages, target_patient_ids, target_cohorts = self.get_dataset_for_sklearn(target_dm)
            #features, target_col, dataset_patient_id, dataset_cohort = self.get_dataset_for_sklearn(target_dm)
            target_predictions = model.predict(target_features)

            #  no betas to compute here


        # Compute metrics
        target_r2, target_pearson, target_mae = self.compute_metrics(target_ages , target_predictions) # validation performance
        predictions_df = self.set_performance_df(target_name, target_patient_ids, target_cohorts, target_ages, target_predictions)
        metrics_dict = self.set_metrics_dict( target_r2, target_pearson, target_mae)
        # add bootraps to metrics
        r2_boot, mae_boot, pearson_boot, bootstrap_names = self.bootstrap(target_ages, target_predictions)
        
        metrics_dict["sample_name"].extend(bootstrap_names)
        metrics_dict["r2"].extend(r2_boot)
        metrics_dict["pearson"].extend(pearson_boot)
        metrics_dict["mae"].extend(mae_boot)

        
        # Preserve the archived output path used by the manuscript input manifest.

        exp_name = f"""transfer_{clock_name}_to_{target_name.strip("_clock")}"""
        exp_folder = os.path.join(clock_output_root(self.target_config), "transfer_to_external_dataset", exp_name)
        os.makedirs(exp_folder, exist_ok=True) # creates output folder, if it does not yet exist

        # save metrics and predictions
        predictions_df.to_csv(f"{exp_folder}/predictions.csv", index=False)
        # for k,v in metrics_dict.items():
        #     print(f"{k}: {len(v)}")
        pd.DataFrame(metrics_dict).to_csv(f"{exp_folder}/metrics_dict.csv",   index=False) 


        # save shap and generate beeswarm plot
        # ensure features and shap values are in the same order
        
        if self.model_config["model"] == "NN":
            cohort_column_name, patient_ID_id_column_name = self.get_cohort_and_patient_id()
            shap_values = target_dm.df[[cohort_column_name ,patient_ID_id_column_name]].merge(shap_df, on = [cohort_column_name ,patient_ID_id_column_name ], how= "left")

            shap_output_file =  f"{exp_folder}/shap_values_external_dataset.csv"
            os.makedirs(os.path.dirname(shap_output_file), exist_ok=True)
            shap_values.to_csv(shap_output_file, index=False) 
            print(f"SHAP values  saved to: {shap_output_file}")
            #beeswarm
            shap_beeswarm_plot(shap_values, target_dm, exp_folder)

        return exp_folder


if __name__ == "__main__":
    with open("users/sophie/output_files_mapping.yaml") as handle:
        clocks = yaml.safe_load(handle)["cohort_clocks"]
    clock_key = "S4_FF4_0_combi_clock"
    target_key = "F4_0_clock"
    source = clocks[clock_key]
    with open(os.path.join(source["clock_output_folder"], "config.yaml")) as handle:
        model_config = yaml.safe_load(handle)
    with open(os.path.join(clocks[target_key]["clock_output_folder"], "config.yaml")) as handle:
        target_config = yaml.safe_load(handle)
    transfer = KoraWaveTransfer(model_config, target_config)
    transfer.transfer(source["clock_output_folder"], source["best_fold"], clock_key, target_key)
