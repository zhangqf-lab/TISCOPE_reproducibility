import torch
import numpy as np
import torch.nn as nn
from torch.nn import Sequential, Linear, ReLU, BatchNorm1d
from torch_geometric.nn import InnerProductDecoder
from torch_geometric import seed_everything
from torch_geometric.utils import negative_sampling, remove_self_loops, add_self_loops

from .layer import NN, GAT_Encoder


seed = 42
EPS = 1e-15

class SPACEX(nn.Module):
    def __init__(self, num_features, heads, dec):
        super().__init__()
        seed_everything(seed)

        self.encoder = GAT_Encoder(
            in_channels=num_features,
            num_heads={'first':heads,'second':heads,'mean':heads},
            hidden_dims=[128,128],
            dropout=[0.3,0.3],
            concat={'first': True, 'second': True})

        self.decoder = InnerProductDecoder()
        self.decoder_x = NN(self.encoder.latent_dim, dec) # dec=[['fc', out_channels, n_domain, 'relu']]

        self.params1 = list(self.encoder.parameters())
        self.params2 = list(self.decoder_x.parameters())


    def forward(self, x, edge_index, y):

        z, attn_w = self.encoder(x, edge_index)
        x = self.decoder_x(z,y)

        return z, attn_w, x


    def graph_loss(self, z, pos_edge_index, neg_edge_index=None):

        self.decoded = self.decoder(z, pos_edge_index, sigmoid=True)
        pos_loss = -torch.log(self.decoded + EPS).mean()

        # Do not include self-loops in negative samples
        pos_edge_index, _ = remove_self_loops(pos_edge_index)
        pos_edge_index, _ = add_self_loops(pos_edge_index)
        if neg_edge_index is None:
            neg_edge_index = negative_sampling(pos_edge_index, z.size(0))
        neg_loss = -torch.log(1 - self.decoder(z, neg_edge_index, sigmoid=True) + EPS).mean()

        return pos_loss + neg_loss


    def load_model(self, path):

        pretrained_dict = torch.load(path, map_location=lambda storage, loc: storage)
        model_dict = self.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)


class EarlyStopping:
    """
    Early stops the training if loss doesn't improve after a given patience.
    """
    def __init__(self, patience=10, verbose=False, checkpoint_file=''):
        """
        Parameters
        ----------
        patience
            How long to wait after last time loss improved. Default: 10
        verbose
            If True, prints a message for each loss improvement. Default: False
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.loss_min = np.inf
        self.checkpoint_file = checkpoint_file

    def __call__(self, loss, model):
        # loss=loss.cpu().detach().numpy()
        if np.isnan(loss):
            self.early_stop = True
        score = -loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(loss, model)
        elif score < self.best_score:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter > self.patience:
                self.early_stop = True
                model.load_model(self.checkpoint_file)
        else:
            self.best_score = score
            self.save_checkpoint(loss, model)
            self.counter = 0

    def save_checkpoint(self, loss, model):
        '''
        Saves model when loss decrease.
        '''
        if self.verbose:
            print(f'Loss decreased ({self.loss_min:.6f} --> {loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.checkpoint_file)
        self.loss_min = loss


class SPACE(nn.Module):
    def __init__(self, num_features, heads, dec):
        super().__init__()
        seed_everything(seed)

        self.encoder = GAT_Encoder(
            in_channels=num_features,
            num_heads={'first':heads,'second':heads,'mean':heads},
            hidden_dims=[128,128],
            dropout=[0.3,0.3],
            concat={'first': True, 'second': True})

        self.decoder = InnerProductDecoder()
        self.decoder_x = Sequential(Linear(in_features=self.encoder.latent_dim, out_features=dec[0][1]),
                                    BatchNorm1d(dec[0][1]),
                                    ReLU())

        self.params1 = list(self.encoder.parameters())
        self.params2 = list(self.decoder_x.parameters())


    def forward(self, x, edge_index, y):

        z, attn_w = self.encoder(x, edge_index)
        x = self.decoder_x(z)

        return z, attn_w, x


    def graph_loss(self, z, pos_edge_index, neg_edge_index=None):

        self.decoded = self.decoder(z, pos_edge_index, sigmoid=True)
        pos_loss = -torch.log(self.decoded + EPS).mean()

        # Do not include self-loops in negative samples
        pos_edge_index, _ = remove_self_loops(pos_edge_index)
        pos_edge_index, _ = add_self_loops(pos_edge_index)
        if neg_edge_index is None:
            neg_edge_index = negative_sampling(pos_edge_index, z.size(0))
        neg_loss = -torch.log(1 - self.decoder(z, neg_edge_index, sigmoid=True) + EPS).mean()

        return pos_loss + neg_loss


    def load_model(self, path):

        pretrained_dict = torch.load(path, map_location=lambda storage, loc: storage)
        model_dict = self.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)
