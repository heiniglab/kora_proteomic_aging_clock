import torch
import torch.nn as nn
import pytorch_lightning as pl
import math
# Global variables
ACTIVATION_MAP = {
            "relu": nn.ReLU(),
            "elu": nn.ELU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
            "leakyrelu" : nn.LeakyReLU(),
            "sigmoid": nn.Sigmoid()
}

LOSS_MAP = {
            "MSE": nn.MSELoss(),
            "MAE": nn.L1Loss(), # L1 loss is MAE
            "Huber_Loss_days": nn.HuberLoss(delta= (5478)), # 15*365 standard deviation
            "Huber_Loss_years": nn.HuberLoss(delta=15) # standard deviation
}
OPTIMIZER_MAP = {
    "AdamW" : torch.optim.AdamW,
    "Adam": torch.optim.Adam,
    "SGD":torch.optim.SGD
}


LAYER_SIZE_PROGRESSION_FACTOR = { # return the d
    "same": 1 ,# all layers have the same size as the input size
    "half": 1/2, # layer size gets halved
    "root": 1/math.sqrt(2) # divided by the sqrt of 2, more shallow decrease of size
}

class ModularNeuralNetwork(pl.LightningModule):
    '''
    Modular to use if specified
    - use_skip # what is that
    - Learning Rate Schedule or not -> if not than uses a set learning rate (DONE)
    - Different actication functions (output is always linear) (DONE)
    - different batch size (In dm ) (DONE)
    - batch normalization or not (DONE)
    - L1, L2 and (L1 in training_step, L2 in optimizer) (DONE)
    - droput (DONE)
    - different Loss functions (DONE)
    - different numbers and sizes of layers (DONE)
    '''
    def __init__(self, model_config, input_dim, target_is_days = False):
        super(ModularNeuralNetwork, self).__init__()
        self.config = model_config # project config which also contains model hyperparameters
        self.input_dim = input_dim

        # number and size of layers
        self.first_hidden_dim = self.get("first_hidden_dim", int(self.input_dim/2))
        self.num_layers = self.get("num_layers",1)

        layer_size_progression_type = self.get("layer_size_progression" , "same")
        self.layer_size_progression_factor = LAYER_SIZE_PROGRESSION_FACTOR[layer_size_progression_type]

        # Input layer
        self.input_layer = nn.Linear(input_dim, self.first_hidden_dim)

        if self.get("batch_normalization" , False):
            self.input_bn = nn.BatchNorm1d(self.first_hidden_dim) # if not set than None # TODO in forward with if statment
        else:
            self.input_bn = None 
        # Hidden layers
        self.hidden_layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.projection_list = nn.ModuleList()

        input_hidden_dim = output_hidden_dim = self.first_hidden_dim # incase no more hidden layers are created
        # last_input_hidden_dim = input_dim
        print(f"input dimension {input_dim}")
        for i in range(self.num_layers - 1):
            print(f"{i+1}th hidden dimension {input_hidden_dim}")
            output_hidden_dim = int(input_hidden_dim  * self.layer_size_progression_factor)
            if output_hidden_dim < 1: # normally should not be the case
                print("output hidden dim <1")
                output_hidden_dim = 1
            # create layer
            self.hidden_layers.append(nn.Linear(input_hidden_dim, output_hidden_dim))
            if self.input_bn: # if input_bn None -> this is false
                self.bns.append(nn.BatchNorm1d(output_hidden_dim)) # dim of input
            else:
                self.bns.append(None) # TODO in forward add if to check if is None
            

            # projections:
            if layer_size_progression_type == "same":
                print("identity as projection")
                self.projection_list.append(nn.Identity())
            else:
                print(f"Linear Projection to account for dimension change, in: {input_hidden_dim} , out:{output_hidden_dim}")
                self.projection_list.append(nn.Linear(input_hidden_dim, output_hidden_dim))

            # last_input_hidden_dim = input_hidden_dim
            input_hidden_dim = output_hidden_dim # update dim for next layer

        print(f"{self.num_layers}th hidden dimension {input_hidden_dim}")

        # Output layer
        # output_hidden_dim is updated throughout the for loop
        self.output_layer = nn.Linear(output_hidden_dim, 1)

        # dropout        
        dropout_rate = self.get("dropout_rate", 0.0)
        self.dropout = nn.Dropout(dropout_rate) #can always be set and called because, default is no dropout -> nothing happens

        # L1 and L2 # TODO: where to call those in the forward
        


        # Activation function
        act_type = self.get("activation", "relu")
        self.activation = ACTIVATION_MAP[act_type]

        # Loss
        loss_type = self.get("loss" ,"MSE" )
        if loss_type == "Huber_Loss":
            if target_is_days:
                loss_type = f"{loss_type}_days"
            else: 
                loss_type = f"{loss_type}_years"
        self.criterion = LOSS_MAP[loss_type]

        # Configurable skip connections
        self.use_skip = self.config.get('use_skip_connections', False)

        
    def forward(self, x):
        # x 851
        out = self.input_layer(x)
        if self.input_bn: # if input bn is not None use it
            out = self.input_bn(out)
        out = self.activation(out)
        out = self.dropout(out) # dropout is set to zero, if not wanted

        # out 516
        for i, (layer, bn,lin_projection) in enumerate(zip(self.hidden_layers, self.bns, self.projection_list)): # iterate over all hidden layers
            # print("------------------------")
            # print("out shape:", out.shape)
            residual = lin_projection(out) # apply to last but one "out"
            # print("residual shape:", residual.shape)
            # print("------------------------")
            out = layer(out) # apply hidden layer
            if bn: 
                out = bn(out) # batch normalization
            out = self.activation(out)
            out = self.dropout(out)

            if self.use_skip:
                out = out + residual

        out = self.output_layer(out)
        return out.squeeze(-1)
    
    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y) # base loss

        # L1 regularization
        l1_lambda = self.get('l1_lambda', 0.0)
        if l1_lambda > 0:
            l1_norm = sum(p.abs().sum() for p in self.parameters()) # TODO: do I need to exclue batch normalization  if 'bias' not in name and p.requires_grad:
            loss = loss + l1_lambda * l1_norm

        self.log('train_loss', loss)
        return loss
       

    def validation_step(self, batch, batch_idx):
        x, y, _ = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        mae = nn.functional.l1_loss(y_hat, y)
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_mae', mae, prog_bar=True)
        return loss
       
    def configure_optimizers(self):
        learning_rate = self.get('learning_rate', 0.01)
        optimizer_type = self.get('optimizer', 'AdamW')
        optimizer = OPTIMIZER_MAP[optimizer_type]
        optimizer = optimizer(
            self.parameters(),
            lr = learning_rate,
            weight_decay=self.get('weight_decay', 0.0)
        )

        scheduler = None
        if self.get("learning_rate_scheduler", False):
            print("use learning rate scheduler")
            scheduler = {
                'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode='min',
                    factor=0.5,
                    patience=5
                ),
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1
            }
            return {'optimizer': optimizer, 'lr_scheduler': scheduler} # if scheduler is set
        
        return optimizer # if no scheduler
        
    def get(self, hyperparameter_name, default=None):
        '''
            gets the hyperparameter if it is specified in the config
        '''
        if hyperparameter_name in self.config and self.config[hyperparameter_name]: # true if is not an empty string
                return self.config[hyperparameter_name]
        return default # if not in config or is empty string


    
    def on_train_start(self):
        # Log skip connection flag as metric
        self.log('use_skip_connections', int(self.use_skip))
        





class ProteoModel(pl.LightningModule):
    def __init__(self, config, input_dim):
        super(ProteoModel, self).__init__()
        self.config = config
        self.input_dim = input_dim
        
        self.hidden_dim = 256
        self.num_layers = 5  # fixed architecture: 256,256,256,256,256
        
        dropout_rate = self.config.get('dropout_rate', 0.0)
        act_type = self.config.get("activation", "relu")
        self.prelu = nn.PReLU()
        activation_map = {
            "relu": nn.ReLU(),
            "elu": nn.ELU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
            "prelu": self.prelu
            #"sigmoid": nn.Sigmoid()
        }
        activation_fn = activation_map[act_type]

        # Configurable skip connections
        self.use_skip = self.config.get('use_skip_connections', False)

        # Input layer
        self.input_layer = nn.Linear(input_dim, self.hidden_dim)
        self.input_bn = nn.BatchNorm1d(self.hidden_dim)

        # Hidden layers
        self.hidden_layers = nn.ModuleList()
        self.bns = nn.ModuleList()

        for _ in range(self.num_layers - 1):
            self.hidden_layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            self.bns.append(nn.BatchNorm1d(self.hidden_dim))

        self.activation = activation_fn
        self.dropout = nn.Dropout(dropout_rate)

        # Output layer
        self.output_layer = nn.Linear(self.hidden_dim, 1)

        # Loss
        self.criterion = nn.MSELoss()
        
    def forward(self, x):
        out = self.input_layer(x)
        out = self.input_bn(out)
        out = self.activation(out)
        out = self.dropout(out)

        for i, (layer, bn) in enumerate(zip(self.hidden_layers, self.bns)):
            residual = out
            out = layer(out)
            out = bn(out)
            out = self.activation(out)
            out = self.dropout(out)

            if self.use_skip:
                out = out + residual

        out = self.output_layer(out)
        return out.squeeze(-1)

    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)

        # L1 regularization
        l1_lambda = self.config.get('l1_lambda', 0.0)
        if l1_lambda > 0:
            l1_norm = sum(p.abs().sum() for p in self.parameters())
            loss = loss + l1_lambda * l1_norm

        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, _ = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        mae = nn.functional.l1_loss(y_hat, y)
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_mae', mae, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config.get('weight_decay', 0.0)
        )

        scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=5
            ),
            'monitor': 'val_loss',
            'interval': 'epoch',
            'frequency': 1
        }

        return {'optimizer': optimizer, 'lr_scheduler': scheduler}

    def on_train_start(self):
        # Log skip connection flag as metric
        self.log('use_skip_connections', int(self.use_skip))
