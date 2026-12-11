import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import re
import seaborn as sns

COLOUR_MAP ={ 
     "KORA": "tab:blue",
     "Male":sns.color_palette("Set2")[1],
     "Female": sns.color_palette("Set2")[0],
     "KORA subset":'darkgray' 
}

def scatter_plot_one_dataset(true_predictions_tuple, title, experiment_folder,dataset_name , age_in_days = False ,colour = None): # TODO: save all plots to experiment folder
    '''
        true_predictions_tuple: (true_age , predicted_age) a tuple of two lists
    :param title: Description
    :param colour: Description
    '''
    # prepare and load data
    if colour == None: 
        colour = COLOUR_MAP[dataset_name] if dataset_name in COLOUR_MAP else "tab:blue"

    plt.figure(figsize=(8, 6))
    plt.style.use('tableau-colorblind10')

    # Scatter plot for the first dataframe
    y_true, y_pred = true_predictions_tuple
    if age_in_days: # If is in days trasnform to years
         y_true = y_true / 365.25
         y_pred = y_pred / 365.25
         
    plt.scatter(y_true, y_pred, color=colour, alpha=0.8)
    

    # Plot a reference line on diagonal
    min_val = min(y_true.min(), y_pred.min(), 21)
    max_val = max(y_true.max(), y_pred.max(), 95)
    # All plots no matter which dataset have the same x and y 
    # min_val = 21
    # max_val = 95

    plt.plot([min_val, max_val], [min_val, max_val], color='gray', linestyle='--', linewidth=1)
    
    plt.xlabel('Actual Age')
    plt.ylabel('Predicted Age')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{experiment_folder}/scatter_{title.replace(" " , "_")}.png')  # !!!!!!!!
    plt.show()
    plt.close()

def scatter_plot_two_dataset(true_predictions_tuple_1, true_predictions_tuple_2, title, dataset_name1, dataset_name2 , experiment_folder,  colour1 = None, colour2 = None, legend_title = None):
    if colour1 == None: 
        colour1 = COLOUR_MAP[dataset_name1] if dataset_name1 in COLOUR_MAP else "tab:orange"
    if colour2 == None: 
        colour2 = COLOUR_MAP[dataset_name2] if dataset_name2 in COLOUR_MAP else "tab:blue"
    
    # prepare and load data
    y_true1, y_pred1 = true_predictions_tuple_1
    y_true2, y_pred2 = true_predictions_tuple_2

    plt.figure(figsize=(8, 6))
    plt.style.use('tableau-colorblind10')

    # Scatter plot for the first dataframe
    plt.scatter(y_true1, y_pred1, color=colour1, label=dataset_name1, alpha=0.8)
    plt.scatter(y_true2, y_pred2, color=colour2, label=dataset_name2, alpha=0.8)


    # Plot a reference line on diagonal
    min_val = min(y_true1.min(), y_true2.min(), y_pred1.min() ,y_pred2.min() )
    max_val = max(y_true1.max(), y_true2.max(), y_pred1.max() ,y_pred2.max() )


    plt.plot([min_val, max_val], [min_val, max_val], color='gray', linestyle='--', linewidth=1)
    
    plt.xlabel('Actual Age', fontsize = 14)
    plt.ylabel('Predicted Age', fontsize = 14)
    plt.title(title)
    plt.legend(title = legend_title)
    plt.grid(True)
    # TODO: savefig
    plt.savefig(f'{experiment_folder}/scatter_{title.replace(" " , "_")}.png')
    plt.show()
    plt.close()




def shap_beeswarm_plot_per_fold(shap_df, dm , experiment_folder, fold, title = 'Top Proteins in Neural Network', top_x=20):

    shap_df_features = shap_df.loc[:,dm.feature_cols]
    # subset features to validationset samples

    val_dataset = dm.val_dataset
    features, target_col, indices = val_dataset.tensors

    # print(f"shap df  dim {shap_df_features.shape}")
    # print(f"feature df  dim {features.shape}")
    # print(f"feature names {shap_df.columns}")

    feature_names_short = []
    if dm.dataset_name == "KORA":
        for n in shap_df_features.columns:
            x = re.split("_HUMAN", n, 1)
            x = x[0].split("_")[-1]
            #print(x)
            if len(x)< 1:
                print("too short")
                print(x)
            feature_names_short.append(x)
    else:
        feature_names_short = shap_df_features.columns

    explainer = shap.Explanation(
        values=shap_df_features.values,
        data=features,         
        feature_names=feature_names_short
    )

    shap.plots.beeswarm(explainer, max_display=top_x, group_remaining_features=False)
    plt.tight_layout() 
    plt.savefig(f'{experiment_folder}/beeswarm_{title.replace(" " , "_")}.png')
    plt.close()

def shap_beeswarm_plot(shap_df, dm , experiment_folder, title = 'Top Proteins in Neural Network', top_x=20):

    shap_df_features = shap_df.loc[:,dm.feature_cols]

    print(f"shap df  dim {shap_df.shape}")
    print(f"shap_df_features  dim {shap_df_features.shape}")
    print(f"feature df  dim {dm.features.shape}")
    #print(f"feature names {shap_df.columns}")
    #print(f"feature names from dm{dm.feature_cols}")

    #protein_names = dm.feature_cols # shap_df.columns
    #protein_names = shap_df_features.columns # 

    feature_names_short = []
    if dm.dataset_name == "KORA":
        try:
            name_mapping = pd.read_csv("links/kora_name_mapping.csv")
        except (FileNotFoundError, PermissionError):
            # The local copy matches the KORA mapping in the selected training archive.
            name_mapping = pd.read_csv("links/kora_name_mapping2.csv")
        # get shap in same order as name mapping
        print(shap_df_features.columns[23] , shap_df_features.columns[60] , shap_df_features.columns[100], sep=" ")
        name_mapping = name_mapping[np.isin(name_mapping["protein_kora"] , shap_df_features.columns )] # only proteins that are also in SHAP

        # shap_df_features = shap_df_features.loc[:,name_mapping["protein_kora"].values] # sort shap_df WRONG
        name_mapping = name_mapping.set_index("protein_kora").reindex(shap_df_features.columns).reset_index()
        print(shap_df_features.columns[23] , shap_df_features.columns[60] , shap_df_features.columns[100], sep=" ")
        feature_names_short = name_mapping["name"].values
        print(feature_names_short[23] , feature_names_short[60] , feature_names_short[100], sep=" ")
        
    else:
        feature_names_short = shap_df_features.columns

    print("......")
    print(f"feature_names_short {len(feature_names_short)}")
    print(f"shap_df_features {shap_df_features.shape}")
    print(f"shap_df {shap_df.shape}")
    print(f"dm.features {dm.features.shape}")
    print("......")
    print(f"shap_df\n {shap_df.columns}")
    print(f"shap_df_features\n {shap_df_features.columns}")

    explainer = shap.Explanation(
        values=shap_df_features.values,
        data=dm.features,         
        feature_names=feature_names_short
    )

    shap.plots.beeswarm(explainer, max_display=top_x, group_remaining_features=False)
    plt.tight_layout() 
    plt.savefig(f'{experiment_folder}/{title.replace(" " , "_")}.png')
    plt.close()


def beta_bar_plot(beta_df, experiment_folder, dm, title = 'Top Proteins in Elastic Net', top_x = 20):
    for_plot_df = beta_df.sort_values(by = ["coefficients"], ascending=True, ignore_index=True, key = abs) 

    for_plot_df = for_plot_df.iloc[-top_x:] # get the last x ones -> have the highest beta
    print(for_plot_df.head())
    if dm.dataset_name == "KORA":
        for idx, n in enumerate(for_plot_df["protein"]):
            x = re.split("_HUMAN", n, 1)
            x = x[0].split("_")[-1]
            #print(x)
            if len(x)< 1:
                print("too short")
                print(x)
            #feature_names_short.append(x)
            for_plot_df.iloc[idx, 1] = x
   
    print(for_plot_df.head())
    plt.figure(figsize=(10, 6))
    plt.barh(for_plot_df["protein"], for_plot_df["coefficients"], color=np.where(np.array(for_plot_df["coefficients"]) > 0, 'orange', 'orange')) # 'tab:blue', 'tab:red'
    plt.xlabel('Beta values')
    plt.title(title)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.show()
    plt.savefig(f'{experiment_folder}/beta_{title.replace(" " , "_")}.png')
    plt.close()


# ------------------------------ Performance PLots ---------------------
