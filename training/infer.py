import torch, torch.nn as nn
from torch.utils.checkpoint import checkpoint



class LeanGNN(nn.Module):

    def __init__(self, embeddingDim, hiddenDimEnc, hiddenDimHead, messageDim, rndsMsgPass, layersMLP, layersHead, priorLogit = -5.0):
        super().__init__()
  
        # initial MLPs for dependency graph message passing
        self.encoder = build_mlp(embeddingDim, hiddenDimEnc, messageDim, layersMLP)

        # initialize head for scoring final embeddings and set initial weights to zero
        self.head = build_mlp(4 * embeddingDim, hiddenDimHead, 1, layersHead)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, priorLogit)

        # LSTM cell for updating declaration embeddings
        self.decoder = nn.LSTMCell(messageDim, embeddingDim)

        # dim of embedding vectors calculated by qwen and updated by the LSTM
        self.embeddingDim = embeddingDim

        # dim of messages calculated by the MLP
        self.messageDim = messageDim

        # number of rounds of message passing
        self.rndsMsgPass = rndsMsgPass


    def forward(self, A, E, candidate):

        # initialize cell and hidden states for LSTMCell
        H = E
        C = torch.zeros_like(E)

        # iterate over rounds of message passing
        for _ in range(self.rndsMsgPass):
            # call the LSTM
            # encoder transforms all current embeddings into messages
            # A times (...) aggregates and sums messages in each node into one vector
            H, C = self.decoder(A @ self.encoder(H), (H, C))

        V = candidate.expand_as(H)

        return self.head(torch.cat([H, V, (H - V).abs(), H * V], dim=1))
    
   
def build_mlp(in_dim, hidden_dim, out_dim, n_layers):
    args = []

    args.append(nn.Linear(in_dim, hidden_dim))
    args.append(nn.ReLU())

    for _ in range(n_layers - 1):
        args.append(nn.Linear(hidden_dim, hidden_dim))
        args.append(nn.ReLU())

    args.append(nn.Linear(hidden_dim, out_dim))

    mlp = nn.Sequential(*args)

    return mlp
